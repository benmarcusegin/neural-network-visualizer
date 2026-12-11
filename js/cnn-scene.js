// 3D view of the convolutional network, in the style of the classic
// "node-link" CNN exhibits: each conv/pool layer is a block of stacked feature
// maps that shrinks as it goes deeper, followed by a dense row and the 10 outputs.
// Hover any cell to see exactly which cells in the previous layer feed it.
import * as THREE from 'three';
import {
  BaseScene, clamp, ease, argmax, textSprite, sizeSprite, makeLineBuffer, writeLines,
} from './base-scene.js';
import { topSegments } from './scene.js';

const OFF = new THREE.Color(0x1d2650);
const ON = new THREE.Color(0xeefcff);
const ACCENT = new THREE.Color(0x3ee6d0);
const OUTLINE = 0x6b7cc4;

// visual spec per activation tensor (index matches ConvNetwork.shapes)
const SPEC = [
  { kind: 'map', pitch: 0.3, spacing: 0, title: 'Input · 28×28' },
  { kind: 'map', pitch: 0.3, spacing: 0.45, title: 'Conv 5×5 · 8 maps' },
  { kind: 'map', pitch: 0.5, spacing: 0.45, title: 'Max pool · 12×12×8' },
  { kind: 'map', pitch: 0.62, spacing: 0.32, title: 'Conv 5×5 · 16 maps' },
  { kind: 'map', pitch: 0.9, spacing: 0.32, title: 'Max pool · 4×4×16' },
  { kind: 'row', pitch: 0.34, title: 'Dense · 64' },
  { kind: 'out', pitch: 1.25, title: '' },
];
const GAP = 2.1;
const STAGE_DELAY = 95;
const STAGE_TIME = 260;
const FLOW_SPLIT = [0.7, 0.3]; // budget share: pool2 -> dense, dense -> output

export class ConvScene extends BaseScene {
  constructor(container, cnn) {
    super(container, {
      target: new THREE.Vector3(0.5, -0.8, 0),
      homeOffset: new THREE.Vector3(-56, 19, 40), // far away + narrow lens = little perspective distortion
      fov: 20,
      fit: 1.3,
      // walkthrough close-ups look from the side so earlier blocks don't hide the focused one
      focusDir: new THREE.Vector3(-0.5, 0.33, 0.8),
    });
    this.net = cnn;
    this.shapes = cnn.shapes;
    this.sizes = this.shapes.map((s) => s.h * s.w * s.c);
    this.spread = 1;
    this.connectionBudget = 1500;
    this.hovered = null;

    this.shown = this.sizes.map((n) => new Float32Array(n));
    this.from = this.sizes.map((n) => new Float32Array(n));
    this.target = this.sizes.map((n) => new Float32Array(n));
    this.raw = this.sizes.map((n) => new Float32Array(n));
    this.poolSrc = [];
    this.stageStart = -Infinity;
    this.animateStages = false;
    this.dim = SPEC.map(() => 1);  // animated per-layer brightness (walkthrough focus)
    this.lineDim = [1, 1];
    this.tourHighlight = null;     // cell whose wiring a walkthrough step is talking about

    this.buildMeshes();
    this.flowLines = [makeLineBuffer(3000), makeLineBuffer(640)];
    this.rfLines = makeLineBuffer(600);
    this.scene.add(...this.flowLines, this.rfLines);
    this.buildLabels();
    this.applyLayout();
    this.resetView();
    this.setIdle();
  }

  // ---------------------------------------------------------------- layout
  computeLayout() {
    this.chX = []; // x position of each channel plane, per layer
    let x = 0;
    SPEC.forEach((sp, k) => {
      const s = this.shapes[k];
      if (sp.kind === 'map') {
        const step = sp.spacing * this.spread;
        this.chX[k] = Array.from({ length: s.c }, (_, c) => x + c * step);
        x += (s.c - 1) * step + GAP;
      } else if (sp.kind === 'row') {
        x += 0.8;
        this.chX[k] = [x];
        x += 4.2;
      } else {
        this.chX[k] = [x];
      }
    });
    this.length = x;
    this.baseLength ??= x;
    const shift = -x / 2; // centre the whole network on the origin
    this.chX = this.chX.map((xs) => xs.map((v) => v + shift));

    this.positions = this.sizes.map((n, k) => {
      const p = new Float32Array(n * 3), sp = SPEC[k], s = this.shapes[k];
      if (sp.kind === 'map') {
        for (let y = 0; y < s.h; y++)
          for (let xx = 0; xx < s.w; xx++)
            for (let c = 0; c < s.c; c++) {
              const i = (y * s.w + xx) * s.c + c;
              p[i * 3] = this.chX[k][c];
              p[i * 3 + 1] = ((s.h - 1) / 2 - y) * sp.pitch;
              p[i * 3 + 2] = (xx - (s.w - 1) / 2) * sp.pitch;
            }
      } else {
        for (let i = 0; i < n; i++) {
          p[i * 3] = this.chX[k][0];
          p[i * 3 + 1] = 0;
          p[i * 3 + 2] = (i - (n - 1) / 2) * sp.pitch;
        }
      }
      return p;
    });
  }

  applyLayout() {
    this.computeLayout();
    // outlines around every feature map, plus the dense row
    const segs = [];
    SPEC.forEach((sp, k) => {
      const s = this.shapes[k];
      if (sp.kind === 'map') {
        const hy = (s.h * sp.pitch) / 2, hz = (s.w * sp.pitch) / 2;
        for (const cx of this.chX[k]) segs.push(...rect(cx, hy, hz));
      } else if (sp.kind === 'row') {
        segs.push(...rect(this.chX[k][0], 0.32, (s.w * sp.pitch) / 2));
      }
    });
    const pos = new Float32Array(segs.flat());
    this.outlines.geometry.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    this.outlines.geometry.computeBoundingSphere();

    // invisible pick planes, one per feature map
    this.pickPlanes.forEach((pl) => (pl.position.x = this.chX[pl.userData.k][pl.userData.ch]));
    this.rowPick.position.x = this.chX[5][0];
    const op = this.positions[6];
    this.outMeshes.forEach((m, d) => m.position.set(op[d * 3], op[d * 3 + 1], op[d * 3 + 2]));
    this.outLabels.forEach((s, d) => s.position.set(op[d * 3], 1.05, op[d * 3 + 2]));
    this.layerTitles.forEach((s, k) => {
      const sp = SPEC[k], sh = this.shapes[k];
      const xs = this.chX[k];
      const bottom = sp.kind === 'map' ? -(sh.h * sp.pitch) / 2 - 0.75 : -1.1;
      s.position.set((xs[0] + xs[xs.length - 1]) / 2, bottom, 0);
    });
    this.dirty = true;
    this.refreshLines();
  }

  setSpread(v) {
    this.spread = v;
    this.applyLayout();
    // a longer network needs the camera further back (unless the user has moved it)
    this.extraScale = 0.25 + 0.75 * (this.length / this.baseLength);
    this.scene.fog.near = 70 * this.extraScale;
    this.scene.fog.far = 220 * this.extraScale;
    if (this.lastInteraction === -Infinity) this.resetView();
  }

  // ---------------------------------------------------------------- building
  buildMeshes() {
    this.cellMeshes = SPEC.map((sp, k) => {
      if (sp.kind === 'out') return null;
      const geo = sp.kind === 'row' ? new THREE.BoxGeometry(0.26, 1, 0.26) : new THREE.BoxGeometry(1, 1, 1);
      const mesh = new THREE.InstancedMesh(
        geo, new THREE.MeshStandardMaterial({ roughness: 0.55, metalness: 0.1 }), this.sizes[k]
      );
      for (let i = 0; i < this.sizes[k]; i++) mesh.setColorAt(i, OFF);
      mesh.frustumCulled = false;
      this.scene.add(mesh);
      return mesh;
    });

    this.outlines = new THREE.LineSegments(
      new THREE.BufferGeometry(),
      new THREE.LineBasicMaterial({ color: OUTLINE, transparent: true, opacity: 0.35, depthWrite: false })
    );
    this.scene.add(this.outlines);

    // pick planes (not rendered, only for hover hit-testing)
    const pickMat = new THREE.MeshBasicMaterial({ visible: false, side: THREE.DoubleSide });
    this.pickPlanes = [];
    SPEC.forEach((sp, k) => {
      if (sp.kind !== 'map') return;
      const s = this.shapes[k];
      for (let ch = 0; ch < s.c; ch++) {
        const pl = new THREE.Mesh(new THREE.PlaneGeometry(s.w * sp.pitch, s.h * sp.pitch), pickMat);
        pl.rotation.y = -Math.PI / 2; // plane local x -> world z (columns), local y -> world y (rows)
        pl.userData = { k, ch };
        this.scene.add(pl);
        this.pickPlanes.push(pl);
      }
    });
    this.rowPick = new THREE.Mesh(new THREE.BoxGeometry(0.4, 1.6, this.sizes[5] * SPEC[5].pitch), pickMat);
    this.rowPick.userData = { k: 5 };
    this.scene.add(this.rowPick);

    // output hexagons
    const hex = new THREE.CylinderGeometry(0.46, 0.46, 0.2, 6);
    hex.rotateZ(Math.PI / 2); // flat faces point along x, towards the dense row
    const edges = new THREE.EdgesGeometry(hex);
    this.outMeshes = [];
    for (let d = 0; d < 10; d++) {
      const m = new THREE.Mesh(hex, new THREE.MeshStandardMaterial({ color: OFF.clone(), roughness: 0.4 }));
      m.add(new THREE.LineSegments(edges, new THREE.LineBasicMaterial({ color: 0x9fb2ff, transparent: true, opacity: 0.6 })));
      m.userData = { k: 6, d };
      this.scene.add(m);
      this.outMeshes.push(m);
    }
  }

  buildLabels() {
    this.outLabels = [];
    for (let d = 0; d < 10; d++) {
      const s = textSprite(String(d), { size: 64, color: '#ffffff', weight: 700 });
      sizeSprite(s, 0.62);
      this.scene.add(s);
      this.outLabels.push(s);
    }
    this.layerTitles = SPEC.map((sp) => {
      const s = textSprite(sp.title || ' ', { size: 40, color: '#8d9ac4', weight: 600 });
      sizeSprite(s, 0.7);
      this.scene.add(s);
      return s;
    });
  }

  // ---------------------------------------------------------------- state
  setIdle() {
    this.idle = true;
    this.target.forEach((t) => t.fill(0));
    this.raw.forEach((t) => t.fill(0));
    this.prediction = -1;
    this.startTransition(false);
    this.refreshLines();
    this.updateLabels();
  }

  /** @param {{activations: Float32Array[], argmaxSource: Int32Array[]}} result from ConvNetwork.forward */
  setActivations(result, { animate = false } = {}) {
    this.idle = false;
    const acts = result.activations;
    this.poolSrc = result.argmaxSource;
    acts.forEach((a, k) => {
      this.raw[k].set(a);
      let max = 0;
      for (const v of a) if (v > max) max = v;
      const scale = k === 0 || k === acts.length - 1 ? 1 : max > 0 ? 1 / max : 0;
      for (let i = 0; i < a.length; i++) this.target[k][i] = a[i] * scale;
    });
    this.prediction = argmax(acts[acts.length - 1]);
    this.startTransition(animate);
    this.refreshLines();
    this.updateLabels();
  }

  startTransition(animate) {
    this.shown.forEach((s, k) => this.from[k].set(s));
    this.stageStart = performance.now();
    this.animateStages = animate;
    this.dirty = true;
  }

  setConnectionBudget(n) {
    this.connectionBudget = n;
    this.refreshLines();
  }

  setLabelsVisible(v) {
    [...this.outLabels, ...this.layerTitles].forEach((s) => (s.visible = v));
  }

  updateLabels() {
    this.outLabels.forEach((s, d) => {
      const top = d === this.prediction && !this.idle;
      s.material.color.set(top ? 0x3ee6d0 : 0xb8c2e6);
      sizeSprite(s, top ? 0.9 : 0.6);
    });
  }

  // ---------------------------------------------------------------- lines
  refreshLines() {
    this.updateFlowLines();
    this.updateReceptiveField();
  }

  /** Strongest signals through the dense part (pool2 -> dense -> output). */
  updateFlowLines() {
    if (!this.positions) return;
    const dense = this.net.layers.filter((l) => l.type === 'dense');
    [4, 5].forEach((k, n) => {
      const l = dense[n];
      const a = this.idle ? null : this.raw[k];
      const cand = [];
      for (let i = 0; i < l.inputs; i++) {
        const ai = a ? a[i] : 1;
        if (ai === 0) continue;
        for (let j = 0; j < l.outputs; j++) cand.push(ai * l.W[i * l.outputs + j], i, j);
      }
      const want = Math.min(this.flowLines[n].userData.max, Math.round(this.connectionBudget * FLOW_SPLIT[n]));
      writeLines(this.flowLines[n], topSegments(cand, want, this.positions[k], this.positions[k + 1], this.idle ? 0.35 : 0.9));
    });
  }

  /** Lines from the hovered cell back to every cell that feeds it. */
  updateReceptiveField() {
    const h = this.hovered || this.tourHighlight;
    if (!h || h.k === 0 || !this.positions) { writeLines(this.rfLines, []); return; }
    const { k, i } = h;
    const segs = [];
    const pt = this.positions[k], ps = this.positions[k - 1];
    const tx = pt[i * 3], ty = pt[i * 3 + 1], tz = pt[i * 3 + 2];
    const src = this.raw[k - 1];
    const push = (j, v, s) => segs.push([ps[j * 3], ps[j * 3 + 1], ps[j * 3 + 2], tx, ty, tz, v, s]);
    const layer = this.net.layers[k - 1];

    if (layer.type === 'conv') {
      const K = this.net.K, inS = this.shapes[k - 1], outS = this.shapes[k], C = inS.c, F = outS.c;
      const f = i % F, ox = Math.floor(i / F) % outS.w, oy = Math.floor(i / F / outS.w);
      const items = [];
      for (let dy = 0; dy < K; dy++)
        for (let dx = 0; dx < K; dx++)
          for (let c = 0; c < C; c++) {
            const j = ((oy + dy) * inS.w + ox + dx) * C + c;
            const w = layer.W[((dy * K + dx) * C + c) * F + f];
            items.push([j, src[j] * w, w]);
          }
      const max = Math.max(1e-6, ...items.map((t) => Math.abs(t[1])));
      for (const [j, contrib, w] of items) {
        // inactive inputs still show the filter's weight sign, faintly
        if (contrib === 0) push(j, w, 0.07);
        else push(j, contrib, 0.15 + 0.85 * Math.pow(Math.abs(contrib) / max, 0.6));
      }
    } else if (layer.type === 'maxpool') {
      const inS = this.shapes[k - 1], outS = this.shapes[k], C = inS.c;
      const c = i % C, ox = Math.floor(i / C) % outS.w, oy = Math.floor(i / C / outS.w);
      const winner = this.poolSrc[k] ? this.poolSrc[k][i] : -1;
      for (let dy = 0; dy < 2; dy++)
        for (let dx = 0; dx < 2; dx++) {
          const j = ((oy * 2 + dy) * inS.w + ox * 2 + dx) * C + c;
          push(j, 1, j === winner && src[j] > 0 ? 1 : 0.12);
        }
    } else {
      const items = [];
      for (let j = 0; j < layer.inputs; j++) {
        const contrib = src[j] * layer.W[j * layer.outputs + i];
        if (contrib !== 0) items.push([j, contrib]);
      }
      items.sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]));
      const top = items.slice(0, 120);
      const max = top.length ? Math.abs(top[0][1]) : 1;
      for (const [j, contrib] of top) push(j, contrib, 0.15 + 0.85 * Math.pow(Math.abs(contrib) / max, 0.6));
    }
    writeLines(this.rfLines, segs);
  }

  // ---------------------------------------------------------------- per frame
  tick(now) {
    // walkthrough dimming
    let dimMoving = false;
    const f = this.focusK;
    SPEC.forEach((_, k) => {
      const d = this.dimFor(k) - this.dim[k];
      if (Math.abs(d) > 0.004) { this.dim[k] += d * 0.12; dimMoving = true; } else this.dim[k] += d;
    });
    for (let n = 0; n < 2; n++) this.lineDim[n] += ((f === null || f === n + 5 ? 1 : 0.08) - this.lineDim[n]) * 0.12;
    this.layerTitles.forEach((t, k) => (t.material.opacity = 0.25 + 0.75 * this.dim[k]));
    this.outlines.material.opacity = f === null ? 0.35 : 0.2;

    const last = SPEC.length - 1;
    const endTime = this.stageStart + (this.animateStages ? last * STAGE_DELAY + STAGE_TIME : 140) + 30;
    for (let n = 0; n < 2; n++) {
      const lp = this.animateStages ? ease(clamp((now - this.stageStart - (n + 5) * STAGE_DELAY) / STAGE_TIME, 0, 1)) : 1;
      this.flowLines[n].material.opacity = lp * this.lineDim[n];
    }
    if (!this.dirty && !dimMoving && now > endTime) return; // nothing is moving
    this.dirty = now <= endTime;

    const c = new THREE.Color(), m = new THREE.Matrix4();
    for (let k = 0; k < SPEC.length; k++) {
      const delay = this.animateStages ? k * STAGE_DELAY : 0;
      const dur = this.animateStages ? STAGE_TIME : 120;
      const p = ease(clamp((now - this.stageStart - delay) / dur, 0, 1));
      const shown = this.shown[k], from = this.from[k], target = this.target[k];
      for (let i = 0; i < shown.length; i++) shown[i] = from[i] + (target[i] - from[i]) * p;
      const sp = SPEC[k], pos = this.positions[k], dim = this.dim[k];
      if (sp.kind === 'out') {
        this.outMeshes.forEach((mesh, d) => {
          const v = shown[d];
          const top = d === this.prediction && !this.idle;
          mesh.material.color.copy(OFF).lerp(top ? ACCENT : ON, Math.pow(v, 0.6)).multiplyScalar(dim);
          mesh.scale.setScalar(0.75 + 0.45 * v);
        });
        continue;
      }
      const mesh = this.cellMeshes[k];
      for (let i = 0; i < shown.length; i++) {
        const v = shown[i], g = Math.pow(v, 0.7);
        mesh.setColorAt(i, c.copy(OFF).lerp(ON, g).multiplyScalar(dim));
        if (sp.kind === 'map') {
          const s = sp.pitch * 0.86 * (0.2 + 0.8 * g);
          m.makeScale(0.07 + 0.1 * g, s, s);
        } else {
          m.makeScale(1, 0.3 + 1.3 * g, 1);
        }
        m.setPosition(pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2]);
        mesh.setMatrixAt(i, m);
      }
      mesh.instanceColor.needsUpdate = true;
      mesh.instanceMatrix.needsUpdate = true;
    }
  }

  // ---------------------------------------------------------------- walkthrough
  setFocusLayer(k, highlight) {
    this.tourHighlight = k !== null && highlight !== null && highlight !== undefined ? { k, i: highlight } : null;
    this.dirty = true;
    this.updateReceptiveField();
  }

  /** Camera target for each walkthrough step: the layer plus the wires coming into it. */
  focusInfo(k) {
    const xs = this.chX[k], sp = SPEC[k], s = this.shapes[k];
    const mid = (xs[0] + xs[xs.length - 1]) / 2;
    if (sp.kind === 'map') {
      const prev = k > 0 ? this.chX[k - 1][this.chX[k - 1].length - 1] : mid;
      const half = (s.h * sp.pitch) / 2;
      const depth = xs[xs.length - 1] - xs[0];
      return { center: new THREE.Vector3((mid + prev) / 2 + (k === 0 ? 1 : 0), 0, 0), radius: Math.max(half + 1.5, (depth + (mid - prev)) / 2 + 2) };
    }
    if (sp.kind === 'row') return { center: new THREE.Vector3(mid - 1.5, 0, 0), radius: 8 };
    return { center: new THREE.Vector3(mid - 2, 0.3, 0), radius: 7 };
  }

  // ---------------------------------------------------------------- hover
  pick(raycaster) {
    const hit = raycaster.intersectObjects([...this.pickPlanes, this.rowPick, ...this.outMeshes], false)[0];
    if (!hit) return null;
    const u = hit.object.userData;
    if (u.k === 6) {
      return { key: `6:${u.d}`, k: 6, i: u.d,
        html: `<b>Output · digit ${u.d}</b><br>probability ${(this.raw[6][u.d] * 100).toFixed(1)}%<br><i>lines: dense neurons feeding it</i>` };
    }
    if (u.k === 5) {
      const local = hit.object.worldToLocal(hit.point.clone());
      const n = this.sizes[5];
      const i = clamp(Math.round(local.z / SPEC[5].pitch + (n - 1) / 2), 0, n - 1);
      return { key: `5:${i}`, k: 5, i,
        html: `<b>Dense · neuron ${i}</b><br>ReLU activation ${this.raw[5][i].toFixed(3)}<br><i>lines: strongest inputs from the last pool layer</i>` };
    }
    const { k, ch } = u, s = this.shapes[k], sp = SPEC[k];
    const local = hit.object.worldToLocal(hit.point.clone());
    const col = Math.floor((local.x + (s.w * sp.pitch) / 2) / sp.pitch);
    const row = Math.floor(((s.h * sp.pitch) / 2 - local.y) / sp.pitch);
    if (col < 0 || row < 0 || col >= s.w || row >= s.h) return null;
    const i = (row * s.w + col) * s.c + ch;
    const v = this.raw[k][i];
    const names = ['Input pixel', 'Conv 1', 'Pool 1', 'Conv 2', 'Pool 2'];
    const what = k === 0 ? '' : ` · map ${ch + 1}`;
    const note = k === 0 ? '' : k % 2 === 1
      ? `<br><i>lines: its 5×5${k === 3 ? '×8' : ''} receptive field</i>`
      : '<br><i>lines: the 2×2 window it takes the max of</i>';
    return { key: `${k}:${i}`, k, i,
      html: `<b>${names[k]}${what}</b><br>row ${row}, col ${col} · value ${v.toFixed(3)}${note}` };
  }

  onHoverChange(info) {
    this.hovered = info ? { k: info.k, i: info.i } : null;
    this.updateReceptiveField();
  }
}

function rect(x, hy, hz) {
  const a = [x, hy, -hz], b = [x, hy, hz], c = [x, -hy, hz], d = [x, -hy, -hz];
  return [[...a, ...b], [...b, ...c], [...c, ...d], [...d, ...a]];
}
