// Runs the language model off the main thread so the page stays smooth.
// The page asks for one step at a time; each step returns everything needed to
// visualise how that token was chosen.
import { Tokenizer } from './tokenizer.js';
import { LlamaModel, parseSafetensors, softmaxInPlace, topK } from './model.js';

const CACHE = 'nnv-llm-v1';
let model = null, tok = null;
let fed = [];          // token ids already in the KV cache, in order
let residuals = [];    // residual stream captured for each answer step (for re-doing the lens when forcing)
let lensLayers = [];
let rng = mulberry32(1);
let epoch = 0;         // echoed back so the page can ignore results from an abandoned branch

const post = (type, data = {}, transfer = []) => self.postMessage({ type, epoch, ...data }, transfer);

self.onmessage = async (e) => {
  const m = e.data;
  if (m.epoch !== undefined) epoch = m.epoch;
  try {
    if (m.type === 'load') await load(m);
    else if (m.type === 'start') start(m);
    else if (m.type === 'next') next(m);
    else if (m.type === 'force') force(m);
  } catch (err) {
    post('error', { message: err.message || String(err) });
  }
};

// ------------------------------------------------------------------ loading
async function fetchCached(url, label, onBytes) {
  let cache = null;
  try { cache = await caches.open(CACHE); } catch { /* Cache API unavailable (e.g. file://) */ }
  if (cache) {
    const hit = await cache.match(url);
    if (hit) { post('progress', { label, cached: true, frac: 1 }); return hit; }
  }
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Download failed (${res.status}) for ${url}`);
  const total = Number(res.headers.get('content-length')) || 0;
  const reader = res.body.getReader();
  const chunks = [];
  let got = 0, lastPost = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    got += value.length;
    if (onBytes && performance.now() - lastPost > 120) {
      lastPost = performance.now();
      onBytes(got, total);
    }
  }
  const blob = new Blob(chunks);
  if (cache) { try { await cache.put(url, new Response(blob)); } catch { /* quota: just skip caching */ } }
  return new Response(blob);
}

async function load({ base, maxCtx = 1024 }) {
  post('progress', { label: 'config', frac: 0 });
  const cfg = await (await fetchCached(base + 'config.json', 'config')).json();
  const tj = await (await fetchCached(base + 'tokenizer.json', 'tokenizer')).json();
  tok = new Tokenizer(tj);
  const res = await fetchCached(base + 'model.safetensors', 'weights',
    (got, total) => post('progress', { label: 'weights', got, total, frac: total ? got / total : 0 }));
  post('progress', { label: 'unpacking', frac: 1 });
  const buf = await res.arrayBuffer();
  model = new LlamaModel(cfg, parseSafetensors(buf), maxCtx);
  lensLayers = [];
  for (let l = 0; l <= model.L; l += 2) lensLayers.push(l);
  if (lensLayers[lensLayers.length - 1] !== model.L) lensLayers.push(model.L);
  fed = [];
  post('ready', {
    config: { layers: model.L, hidden: model.H, heads: model.nH, kvHeads: model.nKV, vocab: model.V, params: model.parameterCount },
    tokenizer: tj, lensLayers,
  });
}

// ------------------------------------------------------------------ generation
/** Make the KV cache hold exactly `ids`, reusing whatever prefix is already there. */
function sync(ids) {
  let same = 0;
  while (same < fed.length && same < ids.length && fed[same] === ids[same]) same++;
  model.truncate(same);
  fed = fed.slice(0, same);
}

/** Feed tokens up to (not including) the last one quickly, without capturing internals. */
function feedAllButLast(ids) {
  const t0 = performance.now();
  for (let i = fed.length; i < ids.length - 1; i++) {
    model.step(ids[i], { logits: false });
    fed.push(ids[i]);
    if (i % 4 === 0) post('progress', { label: 'reading', frac: i / (ids.length - 1) });
  }
  return performance.now() - t0;
}

function start({ ids, settings }) {
  rng = mulberry32(settings.seed || 1);
  residuals = [];
  sync(ids);
  if (fed.length === ids.length) { // everything cached: re-run the last token to get its internals
    model.truncate(ids.length - 1);
    fed = fed.slice(0, -1);
  }
  const ms = feedAllButLast(ids);
  post('prefilled', { ms, tokens: ids.length });
  computeStep(ids[ids.length - 1], 0, settings, null);
}

/** Feed the previously chosen token and produce the next step. */
function next({ token, step, settings }) {
  computeStep(token, step, settings, null);
}

/** The user picked a different token for step k: rewind the cache and redo that step's bookkeeping. */
function force({ step, ids, token, settings }) {
  // ids = prompt + answer tokens before step k; the step-k distribution came from feeding ids[last]
  sync(ids);
  residuals.length = step + 1;
  if (fed.length !== ids.length || residuals[step] === undefined) {
    // cache no longer has it: recompute the step from scratch
    sync(ids.slice(0, -1));
    feedAllButLast(ids);
    computeStep(ids[ids.length - 1], step, settings, token);
    return;
  }
  const lens = settings.lens ? model.logitLens(residuals[step], lensLayers, token, 3) : null;
  post('step', { step, forced: true, chosen: token, lens, partial: true });
}

function computeStep(inputToken, step, settings, forcedToken) {
  const t0 = performance.now();
  const r = model.step(inputToken, { capture: true });
  fed.push(inputToken);
  const tForward = performance.now() - t0;
  const raw = r.logits;

  // probabilities the model assigns (temperature 1) and the ones actually used for sampling
  const probs = softmaxInPlace(Float32Array.from(raw));
  const T = settings.temperature;
  let pick;
  let adjusted;
  if (T <= 0.01) {
    adjusted = probs;
    pick = argmax(probs);
  } else {
    adjusted = new Float32Array(raw.length);
    for (let i = 0; i < raw.length; i++) adjusted[i] = raw[i] / T;
    softmaxInPlace(adjusted);
    const pool = topK(adjusted, Math.max(1, settings.topK || 40));
    const sum = pool.reduce((s, c) => s + c.p, 0);
    let u = rng() * sum;
    pick = pool[pool.length - 1].id;
    for (const c of pool) { u -= c.p; if (u <= 0) { pick = c.id; break; } }
  }
  const chosen = forcedToken ?? pick;
  const cands = topK(adjusted, 10).map((c) => ({ id: c.id, p: c.p, raw: probs[c.id] }));
  if (!cands.some((c) => c.id === chosen)) cands.push({ id: chosen, p: adjusted[chosen], raw: probs[chosen] });

  // attention: average over heads, per layer, from this position to every earlier one
  const L = model.L, nH = model.nH, n = r.pos + 1;
  const attn = new Float32Array(L * n);
  for (let l = 0; l < L; l++)
    for (let h = 0; h < nH; h++)
      for (let t = 0; t < n; t++) attn[l * n + t] += r.attention[(l * nH + h) * n + t] / nH;

  residuals[step] = r.residual;
  const t1 = performance.now();
  const lens = settings.lens ? model.logitLens(r.residual, lensLayers, chosen, 3) : null;
  const tLens = performance.now() - t1;

  post('step', {
    step, chosen, sampled: pick, forced: forcedToken !== null && forcedToken !== undefined,
    candidates: cands, entropy: entropy(probs), lens, attn, positions: n,
    timing: { forward: tForward, lens: tLens },
  }, [attn.buffer]);
}

// ------------------------------------------------------------------ helpers
function argmax(a) {
  let b = 0;
  for (let i = 1; i < a.length; i++) if (a[i] > a[b]) b = i;
  return b;
}

function entropy(p) {
  let h = 0;
  for (const v of p) if (v > 1e-12) h -= v * Math.log2(v);
  return h;
}

function mulberry32(a) {
  return function () {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
