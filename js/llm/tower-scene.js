// 3D view of one generation step: a tower of layers the signal climbs through.
// Each level shows what the model would answer if it stopped there (logit lens);
// beams at the base show which earlier tokens it is paying attention to.
import * as THREE from 'three';
import { BaseScene, clamp, ease } from '../base-scene.js';

const DIM = new THREE.Color(0x1a2246);
const ON = new THREE.Color(0x3ee6d0);
const SOFT = new THREE.Color(0x5b8cff);
const SPACING = 0.82;
const MAX_TILES = 10;

/** A text sprite whose text can change. */
class Label {
  constructor(scene, { size = 44, height = 0.5, weight = 600, align = 'center' } = {}) {
    this.canvas = document.createElement('canvas');
    this.canvas.width = 768; this.canvas.height = Math.round(size * 1.5);
    this.size = size; this.weight = weight; this.align = align; this.height = height;
    this.tex = new THREE.CanvasTexture(this.canvas);
    this.tex.colorSpace = THREE.SRGBColorSpace;
    this.sprite = new THREE.Sprite(new THREE.SpriteMaterial({ map: this.tex, transparent: true, depthWrite: false }));
    this.sprite.center.set(align === 'left' ? 0 : align === 'right' ? 1 : 0.5, 0.5);
    scene.add(this.sprite);
    this.text = null;
  }

  set(text, color = '#e6ecff') {
    const key = text + color;
    if (key === this.text) return;
    this.text = key;
    const g = this.canvas.getContext('2d');
    g.clearRect(0, 0, this.canvas.width, this.canvas.height);
    g.font = `${this.weight} ${this.size}px ui-sans-serif, -apple-system, Segoe UI, sans-serif`;
    g.fillStyle = color;
    g.textBaseline = 'middle';
    g.textAlign = this.align;
    const x = this.align === 'left' ? 4 : this.align === 'right' ? this.canvas.width - 4 : this.canvas.width / 2;
    g.fillText(text, x, this.canvas.height / 2, this.canvas.width - 8);
    this.tex.needsUpdate = true;
    const aspect = this.canvas.width / this.canvas.height;
    this.sprite.scale.set(this.height * aspect, this.height, 1);
  }

  set visible(v) { this.sprite.visible = v; }
}

export class TowerScene extends BaseScene {
  constructor(container, { lensLayers, layers }) {
    super(container, {
      target: new THREE.Vector3(0, -0.9, 0),
      homeOffset: new THREE.Vector3(9, 5, 24),
      fit: 0.9,
      sway: 0.3,
    });
    this.lensLayers = lensLayers;
    this.L = layers;
    this.n = lensLayers.length;
    this.bottom = -((this.n - 1) * SPACING) / 2;
    this.build();
    this.resetView();
    this.anim = null;
    this.attnLevel = null; // index of the plate the attention beams come from (null = base)
  }

  y(i) { return this.bottom + i * SPACING; }

  /** Fit the whole tower (plus labels and attention tiles) into the free area between the panels. */
  resetView() {
    const dir = this.view.homeOffset.clone().normalize();
    const radius = ((this.n - 1) * SPACING) / 2 + 2.3;
    this.camera.position.copy(this.view.target).add(dir.multiplyScalar(this.distanceFor ? this.distanceFor(radius) : 30));
    this.controls.target.copy(this.view.target);
    this.controls.update();
    this.lastInteraction = -Infinity;
    this.swayCenter = this.homeAzimuth;
  }

  build() {
    const plateGeo = new THREE.BoxGeometry(6, 0.12, 2.4);
    const barGeo = new THREE.BoxGeometry(1, 0.05, 0.5);
    this.plates = [];
    this.bars = [];
    this.leftLabels = [];
    this.rightLabels = [];
    for (let i = 0; i < this.n; i++) {
      const plate = new THREE.Mesh(plateGeo, new THREE.MeshStandardMaterial({
        color: DIM.clone(), transparent: true, opacity: 0.85, roughness: 0.4, metalness: 0.1,
      }));
      plate.position.y = this.y(i);
      this.scene.add(plate);
      this.plates.push(plate);
      const bar = new THREE.Mesh(barGeo, new THREE.MeshBasicMaterial({ color: ON }));
      bar.position.set(-3, this.y(i) + 0.1, 0.6);
      bar.scale.x = 0.0001;
      this.scene.add(bar);
      this.bars.push(bar);
      const ll = new Label(this.scene, { size: 34, height: 0.52, align: 'right', weight: 500 });
      ll.sprite.position.set(-3.4, this.y(i), 0);
      const l = this.lensLayers[i];
      ll.set(l === 0 ? 'Embedding' : l === this.L ? `Layer ${l} (final)` : `Layer ${l}`, '#8d9ac4');
      this.leftLabels.push(ll);
      const rl = new Label(this.scene, { size: 40, height: 0.62, align: 'left' });
      rl.sprite.position.set(3.4, this.y(i), 0);
      this.rightLabels.push(rl);
    }
    // pulse that climbs the tower
    this.pulse = new THREE.Mesh(new THREE.SphereGeometry(0.28, 20, 14),
      new THREE.MeshBasicMaterial({ color: ON, transparent: true, opacity: 0.9 }));
    this.halo = new THREE.Mesh(new THREE.SphereGeometry(0.7, 20, 14),
      new THREE.MeshBasicMaterial({ color: ON, transparent: true, opacity: 0.18, blending: THREE.AdditiveBlending, depthWrite: false }));
    this.pulse.add(this.halo);
    this.pulse.visible = false;
    this.scene.add(this.pulse);
    // spine
    const spine = new THREE.Mesh(new THREE.CylinderGeometry(0.05, 0.05, (this.n - 1) * SPACING + 2, 8),
      new THREE.MeshBasicMaterial({ color: 0x33407a }));
    this.scene.add(spine);

    this.inputLabel = new Label(this.scene, { size: 40, height: 0.62, align: 'right' });
    this.inputLabel.sprite.position.set(-0.6, this.bottom - 0.55, -1.4);
    this.outputLabel = new Label(this.scene, { size: 64, height: 1.15, weight: 700 });
    this.outputLabel.sprite.position.set(0, this.y(this.n - 1) + 1.2, 0);
    this.titleLabel = new Label(this.scene, { size: 30, height: 0.45, weight: 500 });
    this.titleLabel.sprite.position.set(0, this.y(this.n - 1) + 2.2, 0);

    // attention: tiles for the most-attended tokens + beams to them
    this.tiles = [];
    for (let i = 0; i < MAX_TILES; i++) {
      const tile = new THREE.Mesh(new THREE.BoxGeometry(1, 0.3, 0.6),
        new THREE.MeshStandardMaterial({ color: SOFT.clone(), roughness: 0.5 }));
      const label = new Label(this.scene, { size: 36, height: 0.55 });
      const beam = new THREE.Mesh(new THREE.CylinderGeometry(1, 1, 1, 8, 1, true),
        new THREE.MeshBasicMaterial({ color: ON, transparent: true, opacity: 0.5, blending: THREE.AdditiveBlending, depthWrite: false }));
      this.scene.add(tile, beam);
      this.tiles.push({ tile, label, beam });
    }
    this.setAttention(null);
  }

  // ---------------------------------------------------------------- data in
  /**
   * Show a step. lens: [{layer, top:[{id,p}], chosenProb, chosenRank}] or null.
   * @param {{input:string, output:string, lens:Array|null, show:(id)=>string, chosen:number}} d
   * @param {number} duration ms for the climb animation (0 = instant)
   */
  showStep(d, duration) {
    this.data = d;
    this.anim = { t0: performance.now(), dur: Math.max(1, duration) };
    this.revealed = -1;
    this.inputLabel.set(`input: “${d.input}”`, '#b8c2e6');
    this.titleLabel.set(d.title || '', '#8d9ac4');
    this.outputLabel.set('', '#ffffff');
    for (let i = 0; i < this.n; i++) {
      this.rightLabels[i].set(d.lens ? '·' : '', '#33407a');
      this.plates[i].material.color.copy(DIM);
      this.bars[i].scale.x = 0.0001;
    }
    this.pulse.visible = duration > 1;
    if (duration <= 1) this.revealTo(this.n - 1, true);
  }

  revealTo(idx, final) {
    const d = this.data;
    for (let i = this.revealed + 1; i <= idx; i++) {
      if (d.lens) {
        const l = d.lens[i];
        const t = l.top[0];
        const isFinal = t.id === d.chosen;
        this.rightLabels[i].set(`“${d.show(t.id)}” ${(t.p * 100).toFixed(t.p < 0.1 ? 1 : 0)}%`, isFinal ? '#3ee6d0' : '#b8c2e6');
        const c = Math.min(1, Math.pow(l.chosenProb, 0.5));
        this.plates[i].material.color.copy(DIM).lerp(ON, c);
        this.bars[i].scale.x = Math.max(0.0001, 6 * l.chosenProb);
        this.bars[i].position.x = -3 + (6 * l.chosenProb) / 2;
      } else {
        this.plates[i].material.color.copy(DIM).lerp(SOFT, 0.35);
      }
    }
    this.revealed = idx;
    if (final) this.outputLabel.set(`“${d.output}”`, '#3ee6d0');
  }

  /**
   * @param {{items: {pos:number, text:string, w:number}[], level: number|null}|null} a
   *   items: the most-attended earlier tokens; level: plate index the beams start from (null = tower base)
   */
  setAttention(a) {
    const items = a ? a.items.slice(0, MAX_TILES) : [];
    const max = items.reduce((m, it) => Math.max(m, it.w), 1e-6);
    const from = new THREE.Vector3(0, a && a.level !== null ? this.y(a.level) : this.bottom - 0.4, 0);
    const width = 1.75, startX = -((items.length - 1) * width) / 2;
    this.tiles.forEach((t, i) => {
      const it = items[i];
      const vis = !!it;
      t.tile.visible = t.beam.visible = vis;
      t.label.visible = vis;
      if (!vis) return;
      const rel = it.w / max;
      const pos = new THREE.Vector3(startX + i * width, this.bottom - 2.6, 3.2);
      t.tile.position.copy(pos);
      t.tile.scale.set(1.4, 0.4 + 1.6 * rel, 1);
      t.tile.material.color.copy(DIM).lerp(ON, 0.25 + 0.75 * rel);
      t.label.set(it.text.length > 9 ? it.text.slice(0, 8) + '…' : it.text, rel > 0.5 ? '#ffffff' : '#b8c2e6');
      t.label.sprite.position.copy(pos).add(new THREE.Vector3(0, -0.55, 0.4));
      // beam from the tower to the tile
      const dir = pos.clone().sub(from), len = dir.length();
      t.beam.position.copy(from).add(dir.clone().multiplyScalar(0.5));
      t.beam.scale.set(0.015 + 0.09 * rel, len, 0.015 + 0.09 * rel);
      t.beam.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir.normalize());
      t.beam.material.opacity = 0.12 + 0.6 * rel;
    });
  }

  // ---------------------------------------------------------------- per frame
  tick(now) {
    if (!this.anim || !this.data) return;
    const p = clamp((now - this.anim.t0) / this.anim.dur, 0, 1);
    const climb = ease(p);
    const idx = Math.min(this.n - 1, Math.floor(climb * this.n));
    if (idx > this.revealed) this.revealTo(idx, false);
    this.pulse.position.y = this.bottom + climb * (this.n - 1) * SPACING;
    const s = 1 + 0.25 * Math.sin(now / 90);
    this.halo.scale.setScalar(s);
    if (p >= 1) {
      this.revealTo(this.n - 1, true);
      this.pulse.visible = false;
      this.anim = null;
    }
  }

  pick(raycaster) {
    const hit = raycaster.intersectObjects(this.plates, false)[0];
    if (!hit || !this.data || !this.data.lens) return null;
    const i = this.plates.indexOf(hit.object);
    if (i > this.revealed) return null;
    const l = this.data.lens[i];
    const name = l.layer === 0 ? 'Embedding (before any layer)' : `Layer ${l.layer}`;
    const tops = l.top.map((t) => `“${this.data.show(t.id)}” ${(t.p * 100).toFixed(1)}%`).join('<br>');
    return {
      key: `p${i}`,
      html: `<b>${name}</b>: if the model stopped here<br>${tops}<br><i>final token “${this.data.output}”: ${(l.chosenProb * 100).toFixed(1)}% (rank ${l.chosenRank + 1})</i>`,
    };
  }
}
