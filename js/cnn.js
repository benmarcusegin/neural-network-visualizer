// Small LeNet-style CNN, forward pass in plain JavaScript.
// conv5x5(8) -> maxpool -> conv5x5(16) -> maxpool -> dense 64 -> dense 10
// Tensors are stored HWC (index = (y * W + x) * C + c).
import { softmax } from './network.js';

function decodeFloat32(b64) {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new Float32Array(bytes.buffer);
}

export class ConvNetwork {
  static async load(url) {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`Could not load ${url} (${res.status})`);
    return new ConvNetwork(await res.json());
  }

  constructor(json) {
    this.testAccuracy = json.testAccuracy;
    this.K = json.kernel;
    this.layers = json.layers.map((l) => ({
      ...l,
      W: l.weights ? decodeFloat32(l.weights) : null,
      b: l.bias ? decodeFloat32(l.bias) : null,
    }));
    // shapes of every activation tensor, input first
    this.shapes = [{ h: 28, w: 28, c: 1 }];
    let s = this.shapes[0];
    for (const l of this.layers) {
      if (l.type === 'conv') s = { h: s.h - this.K + 1, w: s.w - this.K + 1, c: l.filters };
      else if (l.type === 'maxpool') s = { h: s.h / 2, w: s.w / 2, c: s.c };
      else s = { h: 1, w: l.outputs, c: 1 };
      this.shapes.push(s);
    }
    this.names = ['input', ...this.layers.map((l) => l.name)];
    this.parameterCount = this.layers.reduce((n, l) => n + (l.W ? l.W.length + l.b.length : 0), 0);
  }

  /**
   * @param {Float32Array} input 784 values in [0,1]
   * @returns {{activations: Float32Array[], logits: Float32Array, probs: Float32Array, argmaxSource: Int32Array[]}}
   *   activations[k] matches shapes[k]; the last one holds softmax probabilities.
   *   argmaxSource[k] (for pool layers) holds the index in the previous tensor each output came from.
   */
  forward(input) {
    const acts = [input];
    const poolSrc = [null];
    let x = input, logits = null;
    this.layers.forEach((l, k) => {
      const inS = this.shapes[k], outS = this.shapes[k + 1];
      let y, src = null;
      if (l.type === 'conv') y = this.conv(x, inS, outS, l);
      else if (l.type === 'maxpool') [y, src] = maxpool(x, inS, outS);
      else {
        y = dense(x, l);
        if (l.activation === 'linear') { logits = y; y = softmax(y); }
      }
      acts.push(y);
      poolSrc.push(src);
      x = y;
    });
    return { activations: acts, logits, probs: acts[acts.length - 1], argmaxSource: poolSrc };
  }

  conv(x, inS, outS, l) {
    const K = this.K, C = inS.c, F = outS.c, W = l.W, b = l.b;
    const y = new Float32Array(outS.h * outS.w * F);
    for (let oy = 0; oy < outS.h; oy++) {
      for (let ox = 0; ox < outS.w; ox++) {
        const o = (oy * outS.w + ox) * F;
        for (let f = 0; f < F; f++) y[o + f] = b[f];
        for (let dy = 0; dy < K; dy++) {
          for (let dx = 0; dx < K; dx++) {
            const xi = ((oy + dy) * inS.w + (ox + dx)) * C;
            const wk = (dy * K + dx) * C;
            for (let c = 0; c < C; c++) {
              const v = x[xi + c];
              if (v === 0) continue;
              const wr = (wk + c) * F;
              for (let f = 0; f < F; f++) y[o + f] += v * W[wr + f];
            }
          }
        }
        for (let f = 0; f < F; f++) if (y[o + f] < 0) y[o + f] = 0;
      }
    }
    return y;
  }
}

function maxpool(x, inS, outS) {
  const C = inS.c;
  const y = new Float32Array(outS.h * outS.w * C);
  const src = new Int32Array(y.length);
  for (let oy = 0; oy < outS.h; oy++) {
    for (let ox = 0; ox < outS.w; ox++) {
      for (let c = 0; c < C; c++) {
        let best = -Infinity, bi = 0;
        for (let dy = 0; dy < 2; dy++) {
          for (let dx = 0; dx < 2; dx++) {
            const i = ((oy * 2 + dy) * inS.w + (ox * 2 + dx)) * C + c;
            if (x[i] > best) { best = x[i]; bi = i; }
          }
        }
        const o = (oy * outS.w + ox) * C + c;
        y[o] = best;
        src[o] = bi;
      }
    }
  }
  return [y, src];
}

function dense(x, l) {
  const { W, b, inputs, outputs } = l;
  const z = new Float32Array(outputs);
  z.set(b);
  for (let i = 0; i < inputs; i++) {
    const xi = x[i];
    if (xi === 0) continue;
    const row = i * outputs;
    for (let j = 0; j < outputs; j++) z[j] += xi * W[row + j];
  }
  if (l.activation === 'relu') for (let j = 0; j < outputs; j++) if (z[j] < 0) z[j] = 0;
  return z;
}
