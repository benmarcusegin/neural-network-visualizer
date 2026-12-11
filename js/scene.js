// 3D view of the fully connected network (784 -> 128 -> 64 -> 10).
// Layers sit along the X axis; each layer is a grid in the Y/Z plane.
import * as THREE from 'three';
import {
  BaseScene, clamp, ease, argmax, textSprite, sizeSprite, makeLineBuffer, writeLines,
} from './base-scene.js';

const OFF_NEURON = new THREE.Color(0x1c2547);
const ON_NEURON = new THREE.Color(0xdffcff);
const OFF_PIXEL = new THREE.Color(0x0d1330);
const ON_PIXEL = new THREE.Color(0xffffff);
const ACCENT = new THREE.Color(0x3ee6d0);

const LAYER_X = [-10, -1.5, 6, 12.5];
const LINE_SPLIT = [0.55, 0.3, 0.15]; // share of the connection budget per weight matrix
const STAGE_DELAY = 110; // ms between layers when a new digit "fires" through the network
const STAGE_TIME = 260;

export class NetworkScene extends BaseScene {
  constructor(container, network) {
    super(container, {
      target: new THREE.Vector3(-0.6, -0.3, 0),
      homeOffset: new THREE.Vector3(-23, 10, 31),
      fit: 1.15,
    });
    this.net = network;
    this.sizes = network.sizes; // [784, 128, 64, 10]
    this.connectionBudget = 1500;

    this.positions = this.sizes.map((n, k) => layout(k, n));
    this.buildInputLayer();
    this.buildNeuronLayers();
    this.lines = [0, 1, 2].map(() => {
      const l = makeLineBuffer(4000);
      this.scene.add(l);
      return l;
    });
    this.buildLabels();

    // displayed (animated) vs. target activations, normalised to 0..1 per layer
    this.shown = this.sizes.map((n) => new Float32Array(n));
    this.from = this.sizes.map((n) => new Float32Array(n));
    this.target = this.sizes.map((n) => new Float32Array(n));
    this.raw = this.sizes.map((n) => new Float32Array(n));
    this.stageStart = -Infinity;
    this.animateStages = false;
    this.dim = [1, 1, 1, 1];      // animated per-layer brightness (walkthrough focus)
    this.lineDim = [1, 1, 1];

    this.resetView();
    this.setIdle();
  }

  // ---------------------------------------------------------------- building
  buildInputLayer() {
    const n = this.sizes[0];
    this.inputMesh = new THREE.InstancedMesh(
      new THREE.BoxGeometry(0.06, 0.29, 0.29),
      new THREE.MeshStandardMaterial({ roughness: 0.6, metalness: 0.1 }),
      n
    );
    const m = new THREE.Matrix4(), p = this.positions[0];
    for (let i = 0; i < n; i++) {
      m.makeTranslation(p[i * 3], p[i * 3 + 1], p[i * 3 + 2]);
      this.inputMesh.setMatrixAt(i, m);
      this.inputMesh.setColorAt(i, OFF_PIXEL);
    }
    this.inputMesh.userData.layer = 0;
    this.scene.add(this.inputMesh);

    const size = 28 * 0.32 + 0.5;
    const board = new THREE.Mesh(
      new THREE.BoxGeometry(0.12, size, size),
      new THREE.MeshStandardMaterial({ color: 0x080c1e, roughness: 0.9 })
    );
    board.position.set(LAYER_X[0] + 0.1, 0, 0); // behind the pixels as seen from the camera
    this.scene.add(board);
  }

  buildNeuronLayers() {
    this.neuronMeshes = [null];
    this.haloMeshes = [null];
    const m = new THREE.Matrix4();
    for (let k = 1; k < this.sizes.length; k++) {
      const n = this.sizes[k], r = k === 3 ? 0.3 : 0.2;
      const mesh = new THREE.InstancedMesh(
        new THREE.SphereGeometry(r, 20, 14),
        new THREE.MeshStandardMaterial({ roughness: 0.35, metalness: 0.15 }),
        n
      );
      const halo = new THREE.InstancedMesh(
        new THREE.SphereGeometry(r * 2.3, 16, 12),
        new THREE.MeshBasicMaterial({
          color: ACCENT, transparent: true, opacity: 0.16,
          blending: THREE.AdditiveBlending, depthWrite: false,
        }),
        n
      );
      const p = this.positions[k];
      for (let i = 0; i < n; i++) {
        m.makeTranslation(p[i * 3], p[i * 3 + 1], p[i * 3 + 2]);
        mesh.setMatrixAt(i, m);
        mesh.setColorAt(i, OFF_NEURON);
        halo.setMatrixAt(i, new THREE.Matrix4().makeScale(0, 0, 0));
      }
      mesh.userData.layer = k;
      this.scene.add(mesh, halo);
      this.neuronMeshes.push(mesh);
      this.haloMeshes.push(halo);
    }
  }

  buildLabels() {
    this.outputLabels = [];
    const p = this.positions[3];
    for (let d = 0; d < 10; d++) {
      const s = textSprite(String(d), { size: 64, color: '#8d9ac4', weight: 700 });
      s.position.set(p[d * 3] + 0.2, p[d * 3 + 1], p[d * 3 + 2] + 0.95);
      sizeSprite(s, 0.62);
      this.scene.add(s);
      this.outputLabels.push(s);
    }
    const titles = ['Input · 784', 'Hidden · 128', 'Hidden · 64', 'Output · 10'];
    const bottoms = [-5.2, -3.3, -3.3, -5.3];
    this.layerTitles = titles.map((t, k) => {
      const s = textSprite(t, { size: 40, color: '#8d9ac4', weight: 600 });
      s.position.set(LAYER_X[k] - (k === 0 ? 0.6 : 0), bottoms[k], 0);
      sizeSprite(s, 0.75);
      this.scene.add(s);
      return s;
    });
  }

  // ---------------------------------------------------------------- state
  /** Show the network's strongest weights when nothing is drawn. */
  setIdle() {
    this.idle = true;
    for (let k = 0; k < 4; k++) { this.target[k].fill(0); this.raw[k].fill(0); }
    this.prediction = -1;
    this.startTransition(false);
    this.updateConnections(null);
    this.updateLabels();
  }

  /**
   * @param {Float32Array[]} activations from Network.forward
   * @param {{animate?: boolean}} opts animate = fire layer-by-layer (used for samples)
   */
  setActivations(activations, { animate = false } = {}) {
    this.idle = false;
    for (let k = 0; k < 4; k++) {
      const a = activations[k];
      this.raw[k].set(a);
      let max = 0;
      for (const v of a) if (v > max) max = v;
      const scale = k === 0 || k === 3 ? 1 : max > 0 ? 1 / max : 0;
      for (let i = 0; i < a.length; i++) this.target[k][i] = a[i] * scale;
    }
    this.prediction = argmax(activations[3]);
    this.startTransition(animate);
    this.updateConnections(activations);
    this.updateLabels();
  }

  startTransition(animate) {
    for (let k = 0; k < 4; k++) this.from[k].set(this.shown[k]);
    this.stageStart = performance.now();
    this.animateStages = animate;
  }

  setConnectionBudget(n) {
    this.connectionBudget = n;
    this.updateConnections(this.idle ? null : this.raw);
  }

  setLabelsVisible(v) {
    [...this.outputLabels, ...this.layerTitles].forEach((s) => (s.visible = v));
  }

  // ---------------------------------------------------------------- connections
  /**
   * Draw the strongest connections. With activations, "strength" is the actual
   * signal a_i * w_ij flowing through each weight; without, it is |w_ij|.
   */
  updateConnections(acts) {
    for (let k = 0; k < 3; k++) {
      const { W, inputs, outputs } = this.net.layers[k];
      const want = Math.min(4000, Math.round(this.connectionBudget * LINE_SPLIT[k]), inputs * outputs);
      const a = acts ? acts[k] : null;
      const cand = [];
      for (let i = 0; i < inputs; i++) {
        const ai = a ? a[i] : 1;
        if (ai === 0) continue;
        const row = i * outputs;
        for (let j = 0; j < outputs; j++) cand.push(ai * W[row + j], i, j);
      }
      const ps = this.positions[k], pt = this.positions[k + 1];
      const dim = (acts ? 1 : 0.4) * (k === 0 ? 0.6 : 1); // input lines overlap a lot, keep them softer
      writeLines(this.lines[k], topSegments(cand, want, ps, pt, dim));
    }
  }

  updateLabels() {
    this.outputLabels.forEach((s, d) => {
      const top = d === this.prediction && !this.idle;
      s.material.color.set(top ? 0x3ee6d0 : 0xffffff);
      s.material.opacity = top ? 1 : 0.55 + 0.45 * this.target[3][d];
      sizeSprite(s, top ? 0.95 : 0.62);
    });
  }

  // ---------------------------------------------------------------- per frame
  tick(now) {
    const c = new THREE.Color();
    const m = new THREE.Matrix4();
    const f = this.focusK;
    for (let k = 0; k < 4; k++) this.dim[k] += (this.dimFor(k) - this.dim[k]) * 0.12;
    for (let k = 0; k < 3; k++) this.lineDim[k] += ((f === null || f === k + 1 ? 1 : 0.08) - this.lineDim[k]) * 0.12;
    this.layerTitles.forEach((t, k) => (t.material.opacity = 0.25 + 0.75 * this.dim[k]));
    for (let k = 0; k < 4; k++) {
      const dim = this.dim[k];
      const delay = this.animateStages ? k * STAGE_DELAY : 0;
      const dur = this.animateStages ? STAGE_TIME : 120;
      const p = ease(clamp((now - this.stageStart - delay) / dur, 0, 1));
      const shown = this.shown[k], from = this.from[k], target = this.target[k];
      for (let i = 0; i < shown.length; i++) shown[i] = from[i] + (target[i] - from[i]) * p;

      if (k < 3) {
        this.lines[k].material.opacity = this.lineDim[k] * (this.animateStages
          ? ease(clamp((now - this.stageStart - delay - 60) / dur, 0, 1)) : 1);
      }
      if (k === 0) {
        for (let i = 0; i < shown.length; i++) this.inputMesh.setColorAt(i, c.copy(OFF_PIXEL).lerp(ON_PIXEL, shown[i]).multiplyScalar(dim));
        this.inputMesh.instanceColor.needsUpdate = true;
      } else {
        const mesh = this.neuronMeshes[k], halo = this.haloMeshes[k], pos = this.positions[k];
        for (let i = 0; i < shown.length; i++) {
          const v = shown[i];
          const on = k === 3 && i === this.prediction && !this.idle ? ACCENT : ON_NEURON;
          mesh.setColorAt(i, c.copy(OFF_NEURON).lerp(on, Math.pow(v, 0.8)).multiplyScalar(dim));
          const s = v < 0.05 ? 0 : (0.4 + v) * dim;
          m.makeScale(s, s, s).setPosition(pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2]);
          halo.setMatrixAt(i, m);
        }
        mesh.instanceColor.needsUpdate = true;
        halo.instanceMatrix.needsUpdate = true;
      }
    }
  }

  /** Camera target for each walkthrough step: the layer plus the wires coming into it. */
  focusInfo(k) {
    const xs = [LAYER_X[0] + 1.5, (LAYER_X[0] + LAYER_X[1]) / 2 + 1, (LAYER_X[1] + LAYER_X[2]) / 2 + 1, (LAYER_X[2] + LAYER_X[3]) / 2 + 1];
    const r = [5.8, 7, 5.5, 5.5];
    return { center: new THREE.Vector3(xs[k], -0.3, 0), radius: r[k] };
  }

  pick(raycaster) {
    const hit = raycaster.intersectObjects([this.inputMesh, ...this.neuronMeshes.slice(1)], false)[0];
    if (!hit) return null;
    const k = hit.object.userData.layer, i = hit.instanceId, v = this.raw[k][i];
    let html;
    if (k === 0) html = `<b>Input pixel</b> row ${Math.floor(i / 28)}, col ${i % 28}<br>value ${v.toFixed(2)}`;
    else if (k === 3) html = `<b>Output · digit ${i}</b><br>probability ${(v * 100).toFixed(1)}%`;
    else html = `<b>Hidden layer ${k} · neuron ${i}</b><br>ReLU activation ${v.toFixed(3)}`;
    return { key: `${k}:${i}`, html };
  }
}

// ---------------------------------------------------------------- helpers
/** Sort candidate (value, i, j) triples by |value| and turn the top ones into line segments. */
export function topSegments(cand, want, ps, pt, dim = 1) {
  const count = cand.length / 3;
  const order = new Uint32Array(count);
  for (let c = 0; c < count; c++) order[c] = c;
  order.sort((x, y) => Math.abs(cand[y * 3]) - Math.abs(cand[x * 3]));
  const take = Math.min(want, count);
  const maxAbs = take ? Math.abs(cand[order[0] * 3]) || 1 : 1;
  const segs = new Array(take);
  for (let c = 0; c < take; c++) {
    const o = order[c] * 3;
    const v = cand[o], i = cand[o + 1], j = cand[o + 2];
    segs[c] = [ps[i * 3], ps[i * 3 + 1], ps[i * 3 + 2], pt[j * 3], pt[j * 3 + 1], pt[j * 3 + 2],
      v, Math.pow(Math.abs(v) / maxAbs, 0.65) * dim];
  }
  return segs;
}

function layout(k, n) {
  const p = new Float32Array(n * 3);
  if (k === 0) {
    const s = 0.32;
    for (let i = 0; i < n; i++) {
      const r = Math.floor(i / 28), c = i % 28;
      p.set([LAYER_X[0], (13.5 - r) * s, (c - 13.5) * s], i * 3);
    }
  } else if (k === 3) {
    for (let i = 0; i < n; i++) p.set([LAYER_X[3], (4.5 - i) * 0.95, 0], i * 3);
  } else {
    const cols = k === 1 ? 16 : 8, rows = n / cols, s = 0.62;
    for (let i = 0; i < n; i++) {
      const r = Math.floor(i / cols), c = i % cols;
      p.set([LAYER_X[k], ((rows - 1) / 2 - r) * s, (c - (cols - 1) / 2) * s], i * 3);
    }
  }
  return p;
}
