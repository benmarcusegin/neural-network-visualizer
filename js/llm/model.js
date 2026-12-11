// A Llama-architecture language model (SmolLM2) running in plain JavaScript,
// written so that every internal can be inspected: the residual stream after each
// layer, every attention head's weights, and the next-token probabilities.

import { MATVEC_BF16_WASM } from './kernels.js';

// ------------------------------------------------------------------ weights
/** Parse a .safetensors file (ArrayBuffer) into { name: {shape, dtype, raw} } without converting yet. */
export function parseSafetensors(buf) {
  const view = new DataView(buf);
  const headerLen = Number(view.getBigUint64(0, true));
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 8, headerLen)));
  const base = 8 + headerLen;
  const out = {};
  for (const [name, info] of Object.entries(header)) {
    if (name === '__metadata__') continue;
    const [s, e] = info.data_offsets;
    const size = { F32: 4, BF16: 2, F16: 2 }[info.dtype];
    if (!size) throw new Error(`Unsupported dtype ${info.dtype} for ${name}`);
    const n = (e - s) / size;
    const aligned = (base + s) % size === 0;
    const src = aligned ? buf : buf.slice(base + s, base + e);
    const off = aligned ? base + s : 0;
    out[name] = { shape: info.shape, dtype: info.dtype, raw: size === 4 ? new Float32Array(src, off, n) : new Uint16Array(src, off, n) };
  }
  return out;
}

/** Tensor -> Float32Array */
export function toF32(t) {
  if (t.dtype === 'F32') return Float32Array.from(t.raw);
  const f32 = new Float32Array(t.raw.length);
  if (t.dtype === 'BF16') {
    const u32 = new Uint32Array(f32.buffer);
    for (let i = 0; i < t.raw.length; i++) u32[i] = t.raw[i] << 16;   // bfloat16 is the top half of a float32
  } else for (let i = 0; i < t.raw.length; i++) f32[i] = half(t.raw[i]);
  return f32;
}

/** Tensor -> Uint16Array of bfloat16 bits (exact for BF16 sources, rounded otherwise) */
function toBF16(t, out) {
  if (t.dtype === 'BF16') { out.set(t.raw); return; }
  const f = t.dtype === 'F32' ? t.raw : toF32(t);
  const u = new Uint32Array(f.buffer, f.byteOffset, f.length);
  for (let i = 0; i < f.length; i++) out[i] = (u[i] + 0x7fff + ((u[i] >> 16) & 1)) >>> 16; // round to nearest even
}

function half(h) {
  const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 0x1f, f = h & 0x3ff;
  if (e === 0) return s * 2 ** -14 * (f / 1024);
  if (e === 31) return f ? NaN : s * Infinity;
  return s * 2 ** (e - 15) * (1 + f / 1024);
}

// ------------------------------------------------------------------ math kernels
/** out[r] = W[r,:] · x   (W row-major [rows][cols]) */
function matvec(W, x, out, rows, cols) {
  for (let r = 0; r < rows; r++) {
    const off = r * cols;
    let s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    let i = 0;
    for (; i + 3 < cols; i += 4) {
      s0 += W[off + i] * x[i];
      s1 += W[off + i + 1] * x[i + 1];
      s2 += W[off + i + 2] * x[i + 2];
      s3 += W[off + i + 3] * x[i + 3];
    }
    for (; i < cols; i++) s0 += W[off + i] * x[i];
    out[r] = s0 + s1 + s2 + s3;
  }
}

function rmsnorm(x, w, out, eps) {
  let ss = 0;
  for (let i = 0; i < x.length; i++) ss += x[i] * x[i];
  const k = 1 / Math.sqrt(ss / x.length + eps);
  for (let i = 0; i < x.length; i++) out[i] = x[i] * k * w[i];
}

export function softmaxInPlace(a, n = a.length) {
  let m = -Infinity;
  for (let i = 0; i < n; i++) if (a[i] > m) m = a[i];
  let s = 0;
  for (let i = 0; i < n; i++) s += (a[i] = Math.exp(a[i] - m));
  for (let i = 0; i < n; i++) a[i] /= s;
  return a;
}

// ------------------------------------------------------------------ model
export class LlamaModel {
  /**
   * @param {object} config  Hugging Face config.json
   * @param {object} tensors output of parseSafetensors
   * @param {number} maxCtx  longest sequence we will run
   * @param {{simd?: boolean}} opts  simd:false forces the plain-JavaScript path
   */
  constructor(config, tensors, maxCtx = 1024, { simd = true } = {}) {
    this.allowSimd = simd;
    const c = config;
    this.cfg = c;
    this.H = c.hidden_size;
    this.L = c.num_hidden_layers;
    this.nH = c.num_attention_heads;
    this.nKV = c.num_key_value_heads || c.num_attention_heads;
    this.hd = c.head_dim || this.H / this.nH;
    this.I = c.intermediate_size;
    this.V = c.vocab_size;
    this.eps = c.rms_norm_eps;
    this.maxCtx = maxCtx;
    const need = (n) => {
      if (!tensors[n]) throw new Error(`Missing weight ${n}`);
      return tensors[n];
    };
    const vec = (n) => toF32(need(n));
    // all big matrices, in the order they are stored
    const mats = { embed: need('model.embed_tokens.weight') };
    if (tensors['lm_head.weight']) mats.lmHead = tensors['lm_head.weight'];
    for (let l = 0; l < this.L; l++) {
      const p = `model.layers.${l}.`;
      for (const [k, n] of [['q', 'self_attn.q_proj'], ['k', 'self_attn.k_proj'], ['v', 'self_attn.v_proj'],
        ['o', 'self_attn.o_proj'], ['gate', 'mlp.gate_proj'], ['up', 'mlp.up_proj'], ['down', 'mlp.down_proj']]) {
        mats[`${l}.${k}`] = need(p + n + '.weight');
      }
    }
    const M = this.setupKernel(mats);
    this.embed = M.embed;
    this.lmHead = M.lmHead || M.embed; // tied embeddings
    this.finalNorm = vec('model.norm.weight');
    this.layers = [];
    for (let l = 0; l < this.L; l++) {
      const p = `model.layers.${l}.`;
      this.layers.push({
        ln1: vec(p + 'input_layernorm.weight'), ln2: vec(p + 'post_attention_layernorm.weight'),
        q: M[`${l}.q`], k: M[`${l}.k`], v: M[`${l}.v`], o: M[`${l}.o`],
        gate: M[`${l}.gate`], up: M[`${l}.up`], down: M[`${l}.down`],
        kCache: new Float32Array(maxCtx * this.nKV * this.hd),
        vCache: new Float32Array(maxCtx * this.nKV * this.hd),
      });
    }
    // rotary position embedding tables (HF "rotate_half" convention)
    const half = this.hd / 2, theta = c.rope_theta || 10000;
    this.ropeCos = new Float32Array(maxCtx * half);
    this.ropeSin = new Float32Array(maxCtx * half);
    for (let p = 0; p < maxCtx; p++)
      for (let i = 0; i < half; i++) {
        const f = p / Math.pow(theta, (2 * i) / this.hd);
        this.ropeCos[p * half + i] = Math.cos(f);
        this.ropeSin[p * half + i] = Math.sin(f);
      }
    // scratch buffers
    const H = this.H;
    this.x = new Float32Array(H);
    this.xn = new Float32Array(H);
    this.qv = new Float32Array(this.nH * this.hd);
    this.kv = new Float32Array(this.nKV * this.hd);
    this.vv = new Float32Array(this.nKV * this.hd);
    this.att = new Float32Array(this.nH * this.hd);
    this.tmp = new Float32Array(H);
    this.g = new Float32Array(this.I);
    this.u = new Float32Array(this.I);
    this.scores = new Float32Array(maxCtx);
    this.logits = new Float32Array(this.V);
    this.pos = 0;
  }

  /** Put every matrix into WebAssembly memory as bfloat16 (SIMD kernel), or keep float32 for the JS fallback. */
  setupKernel(mats) {
    const shapes = Object.values(mats).map((t) => t.shape);
    let bytes = null;
    try { bytes = Uint8Array.from(atob(MATVEC_BF16_WASM), (c) => c.charCodeAt(0)); } catch { /* no atob */ }
    this.simd = this.allowSimd && !!bytes && typeof WebAssembly === 'object' && WebAssembly.validate(bytes)
      && shapes.every(([, cols]) => cols % 16 === 0);
    const out = {};
    if (!this.simd) {
      for (const [k, t] of Object.entries(mats)) out[k] = { rows: t.shape[0], cols: t.shape[1], f32: toF32(t) };
      return out;
    }
    const maxRows = Math.max(...shapes.map((s) => s[0])), maxCols = Math.max(...shapes.map((s) => s[1]));
    let off = 0;
    const plan = {};
    for (const [k, t] of Object.entries(mats)) {
      plan[k] = off;
      off += Math.ceil((t.shape[0] * t.shape[1] * 2) / 16) * 16;
    }
    const xOff = off, outOff = xOff + maxCols * 4, total = outOff + maxRows * 4;
    const memory = new WebAssembly.Memory({ initial: Math.ceil(total / 65536) + 1, maximum: 65536 });
    const inst = new WebAssembly.Instance(new WebAssembly.Module(bytes), { env: { memory } });
    this.kernel = inst.exports.matvec_bf16;
    this.wx = new Float32Array(memory.buffer, xOff, maxCols);
    this.wout = new Float32Array(memory.buffer, outOff, maxRows);
    this.xOff = xOff; this.outOff = outOff;
    for (const [k, t] of Object.entries(mats)) {
      const [rows, cols] = t.shape;
      const u16 = new Uint16Array(memory.buffer, plan[k], rows * cols);
      toBF16(t, u16);
      out[k] = { rows, cols, off: plan[k], u16 };
    }
    return out;
  }

  /** out = M · x */
  mv(M, x, out) {
    if (!this.simd) return matvec(M.f32, x, out, M.rows, M.cols);
    this.wx.set(x.length === M.cols ? x : x.subarray(0, M.cols));
    this.kernel(M.off, this.xOff, this.outOff, M.rows, M.cols);
    out.set(this.wout.subarray(0, M.rows));
  }

  /** Copy one row of the embedding matrix into out (float32). */
  embedRow(token, out) {
    const H = this.H, E = this.embed;
    if (!this.simd) { out.set(E.f32.subarray(token * H, token * H + H)); return; }
    const u32 = new Uint32Array(out.buffer, out.byteOffset, H);
    for (let i = 0; i < H; i++) u32[i] = E.u16[token * H + i] << 16;
  }

  get parameterCount() {
    const n = (M) => M.rows * M.cols;
    const L = this.layers[0];
    const per = L.ln1.length + L.ln2.length + n(L.q) + n(L.k) + n(L.v) + n(L.o) + n(L.gate) + n(L.up) + n(L.down);
    return n(this.embed) + per * this.L + this.finalNorm.length + (this.lmHead === this.embed ? 0 : n(this.lmHead));
  }

  /** Forget everything after position n (used to rewind or branch). */
  truncate(n) { this.pos = Math.min(this.pos, n); }
  reset() { this.pos = 0; }

  rope(vec, nHeads, p) {
    const half = this.hd / 2;
    for (let h = 0; h < nHeads; h++) {
      const o = h * this.hd;
      for (let i = 0; i < half; i++) {
        const c = this.ropeCos[p * half + i], s = this.ropeSin[p * half + i];
        const a = vec[o + i], b = vec[o + i + half];
        vec[o + i] = a * c - b * s;
        vec[o + i + half] = b * c + a * s;
      }
    }
  }

  /**
   * Run one token through the whole network at the next position.
   * @param {number} token
   * @param {{capture?: boolean, logits?: boolean}} opts
   *   capture: also return the residual stream after every layer and all attention weights
   * @returns {{logits?: Float32Array, residual?: Float32Array, attention?: Float32Array, pos: number}}
   */
  step(token, { capture = false, logits = true } = {}) {
    const { H, L, nH, nKV, hd, I, eps } = this;
    const p = this.pos;
    if (p >= this.maxCtx) throw new Error('Context is full');
    const x = this.x;
    this.embedRow(token, x);
    const residual = capture ? new Float32Array((L + 1) * H) : null;
    const attention = capture ? new Float32Array(L * nH * (p + 1)) : null;
    if (capture) residual.set(x, 0);
    const group = nH / nKV, scale = 1 / Math.sqrt(hd);

    for (let l = 0; l < L; l++) {
      const ly = this.layers[l];
      // --- self-attention block
      rmsnorm(x, ly.ln1, this.xn, eps);
      this.mv(ly.q, this.xn, this.qv);
      this.mv(ly.k, this.xn, this.kv);
      this.mv(ly.v, this.xn, this.vv);
      this.rope(this.qv, nH, p);
      this.rope(this.kv, nKV, p);
      ly.kCache.set(this.kv, p * nKV * hd);
      ly.vCache.set(this.vv, p * nKV * hd);
      for (let h = 0; h < nH; h++) {
        const kvh = Math.floor(h / group), qo = h * hd;
        const sc = this.scores;
        for (let t = 0; t <= p; t++) {
          const ko = (t * nKV + kvh) * hd;
          let s = 0;
          for (let i = 0; i < hd; i++) s += this.qv[qo + i] * ly.kCache[ko + i];
          sc[t] = s * scale;
        }
        softmaxInPlace(sc, p + 1);
        if (capture) attention.set(sc.subarray(0, p + 1), (l * nH + h) * (p + 1));
        const out = this.att;
        for (let i = 0; i < hd; i++) out[qo + i] = 0;
        for (let t = 0; t <= p; t++) {
          const vo = (t * nKV + kvh) * hd, a = sc[t];
          for (let i = 0; i < hd; i++) out[qo + i] += a * ly.vCache[vo + i];
        }
      }
      this.mv(ly.o, this.att, this.tmp);
      for (let i = 0; i < H; i++) x[i] += this.tmp[i];
      // --- feed-forward (SwiGLU) block
      rmsnorm(x, ly.ln2, this.xn, eps);
      this.mv(ly.gate, this.xn, this.g);
      this.mv(ly.up, this.xn, this.u);
      for (let i = 0; i < I; i++) {
        const gi = this.g[i];
        this.g[i] = (gi / (1 + Math.exp(-gi))) * this.u[i];   // silu(gate) * up
      }
      this.mv(ly.down, this.g, this.tmp);
      for (let i = 0; i < H; i++) x[i] += this.tmp[i];
      if (capture) residual.set(x, (l + 1) * H);
    }
    this.pos = p + 1;
    const res = { pos: p, residual, attention };
    if (logits) res.logits = this.project(x);
    return res;
  }

  /** Final norm + output head: hidden vector -> vocabulary scores. */
  project(vec, out = new Float32Array(this.V)) {
    rmsnorm(vec, this.finalNorm, this.xn, this.eps);
    this.mv(this.lmHead, this.xn, out);
    return out;
  }

  /**
   * "Logit lens": what would the model predict if it stopped after layer l?
   * @param {Float32Array} residual from step(..., {capture:true})
   * @param {number[]} layers which layers to inspect (0 = embeddings, L = final)
   * @param {number} chosen token whose probability we track
   */
  logitLens(residual, layers, chosen, k = 5) {
    const H = this.H, buf = new Float32Array(this.V);
    return layers.map((l) => {
      this.project(residual.subarray(l * H, (l + 1) * H), buf);
      const probs = softmaxInPlace(buf);
      return { layer: l, top: topK(probs, k), chosenProb: probs[chosen], chosenRank: rankOf(probs, chosen) };
    });
  }
}

export function topK(arr, k) {
  const idx = [];
  for (let i = 0; i < arr.length; i++) {
    if (idx.length < k) { idx.push(i); idx.sort((a, b) => arr[b] - arr[a]); }
    else if (arr[i] > arr[idx[k - 1]]) { idx[k - 1] = i; idx.sort((a, b) => arr[b] - arr[a]); }
  }
  return idx.map((i) => ({ id: i, p: arr[i] }));
}

function rankOf(arr, id) {
  const v = arr[id];
  let r = 0;
  for (let i = 0; i < arr.length; i++) if (arr[i] > v) r++;
  return r;
}
