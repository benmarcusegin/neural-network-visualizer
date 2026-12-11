// Loads the trained weights and runs the forward pass in plain JavaScript.
// Architecture: 784 -> 128 (ReLU) -> 64 (ReLU) -> 10 (softmax)

function decodeFloat32(b64) {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new Float32Array(bytes.buffer);
}

export class Network {
  static async load(url) {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`Could not load ${url} (${res.status})`);
    const json = await res.json();
    return new Network(json);
  }

  constructor(json) {
    this.sizes = json.architecture;
    this.testAccuracy = json.testAccuracy;
    this.layers = json.layers.map((l) => ({
      name: l.name,
      activation: l.activation,
      inputs: l.inputs,
      outputs: l.outputs,
      W: decodeFloat32(l.weights), // row-major [inputs][outputs]
      b: decodeFloat32(l.bias),
    }));
    this.parameterCount = this.layers.reduce((n, l) => n + l.W.length + l.b.length, 0);
  }

  /**
   * @param {Float32Array} input 784 values in [0, 1]
   * @returns {{activations: Float32Array[], logits: Float32Array, probs: Float32Array}}
   *          activations[0] = input, [1] = hidden 1, [2] = hidden 2, [3] = softmax output
   */
  forward(input) {
    const activations = [input];
    let x = input;
    let logits = null;
    for (const layer of this.layers) {
      const { W, b, inputs, outputs } = layer;
      const z = new Float32Array(outputs);
      z.set(b);
      for (let i = 0; i < inputs; i++) {
        const xi = x[i];
        if (xi === 0) continue; // inputs are sparse, skip empty pixels
        const row = i * outputs;
        for (let j = 0; j < outputs; j++) z[j] += xi * W[row + j];
      }
      if (layer.activation === 'relu') {
        for (let j = 0; j < outputs; j++) if (z[j] < 0) z[j] = 0;
        activations.push(z);
        x = z;
      } else {
        logits = z;
      }
    }
    const probs = softmax(logits);
    activations.push(probs);
    return { activations, logits, probs };
  }
}

export function softmax(z) {
  let max = -Infinity;
  for (const v of z) if (v > max) max = v;
  const out = new Float32Array(z.length);
  let sum = 0;
  for (let i = 0; i < z.length; i++) sum += (out[i] = Math.exp(z[i] - max));
  for (let i = 0; i < z.length; i++) out[i] /= sum;
  return out;
}
