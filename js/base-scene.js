// Shared plumbing for both 3D views: renderer, camera, orbit controls, lighting,
// gentle auto-sway, hover tooltips and fitting the view between the side panels.
import * as THREE from 'three';
import { OrbitControls } from '../lib/OrbitControls.js';

export class BaseScene {
  /**
   * @param {HTMLElement} container
   * @param {{target: THREE.Vector3, homeOffset: THREE.Vector3, fov?: number, fit?: number, sway?: number}} view
   */
  constructor(container, view) {
    this.container = container;
    this.view = { fov: 32, fit: 1.15, sway: 0.38, ...view };
    this.homeAzimuth = Math.atan2(this.view.homeOffset.x, this.view.homeOffset.z);
    this.autoRotate = true;
    this.lastInteraction = -Infinity;
    this.rotateDir = 1;
    this.active = false;
    this.bottomInset = 0; // px covered by the walkthrough card
    this.focusK = null;

    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.domElement.style.display = 'none';
    container.appendChild(this.renderer.domElement);

    this.scene = new THREE.Scene();
    this.scene.fog = new THREE.Fog(0x0b1230, 70, 220);
    this.camera = new THREE.PerspectiveCamera(this.view.fov, 1, 0.1, 300);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.minDistance = 6;
    this.controls.maxDistance = 200;
    this.controls.addEventListener('start', () => {
      this.lastInteraction = Infinity;
      this.tween = null; // the user grabbed the camera: stop any fly-to
    });
    this.controls.addEventListener('end', () => (this.lastInteraction = performance.now()));

    this.scene.add(new THREE.AmbientLight(0xffffff, 0.55));
    const key = new THREE.DirectionalLight(0xffffff, 1.6);
    key.position.set(-10, 14, 12);
    const rim = new THREE.DirectionalLight(0x6f8cff, 0.8);
    rim.position.set(15, -5, -10);
    this.scene.add(key, rim);

    this.raycaster = new THREE.Raycaster();
    this.pointer = new THREE.Vector2(2, 2);
    this.pointerClient = { x: 0, y: 0 };
    this.tooltip = document.getElementById('tooltip');
    const el = this.renderer.domElement;
    el.addEventListener('pointermove', (e) => {
      const r = el.getBoundingClientRect();
      this.pointer.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
      this.pointerClient = { x: e.clientX, y: e.clientY };
    });
    el.addEventListener('pointerleave', () => this.pointer.set(2, 2));
    window.addEventListener('resize', () => this.active && this.resize());
  }

  /** Show/hide this view and start/stop its render loop. */
  setActive(on) {
    this.active = on;
    this.renderer.domElement.style.display = on ? 'block' : 'none';
    this.renderer.setAnimationLoop(on ? () => this.frame() : null);
    if (on) this.resize();
    else this.tooltip.hidden = true;
  }

  frame() {
    const now = performance.now();
    this.tick(now);

    if (this.tween) { // smooth camera fly-to (walkthrough)
      const t = this.tween, p = ease(clamp((now - t.t0) / t.dur, 0, 1));
      this.controls.target.lerpVectors(t.fromT, t.toT, p);
      this.camera.position.lerpVectors(t.fromP, t.toP, p);
      this.lastInteraction = now;
      if (p >= 1) {
        this.tween = null;
        this.swayCenter = this.controls.getAzimuthalAngle(); // sway around wherever we landed
      }
    }

    // gentle back-and-forth sway after a few idle seconds
    if (this.autoRotate && now - this.lastInteraction > 2500) {
      const az = this.controls.getAzimuthalAngle();
      // OrbitControls: positive autoRotateSpeed decreases the azimuth
      const centre = this.swayCenter ?? this.homeAzimuth;
      if (az > centre + this.view.sway) this.rotateDir = 1;
      if (az < centre - this.view.sway) this.rotateDir = -1;
      this.controls.autoRotate = true;
      this.controls.autoRotateSpeed = 0.35 * this.rotateDir;
    } else {
      this.controls.autoRotate = false;
    }
    this.controls.update();
    this.updateHover();
    this.renderer.render(this.scene, this.camera);
  }

  updateHover() {
    const tip = this.tooltip;
    let info = null;
    if (this.pointer.x < 1.5) {
      this.raycaster.setFromCamera(this.pointer, this.camera);
      info = this.pick(this.raycaster);
    }
    const key = info ? info.key : null;
    if (key !== this.hoverKey) {
      this.hoverKey = key;
      this.onHoverChange(info);
    }
    if (!info) {
      tip.hidden = true;
      this.renderer.domElement.style.cursor = '';
      return;
    }
    tip.innerHTML = info.html;
    tip.hidden = false;
    tip.style.left = this.pointerClient.x + 14 + 'px';
    tip.style.top = this.pointerClient.y + 14 + 'px';
    this.renderer.domElement.style.cursor = 'pointer';
  }

  // ---------------------------------------------------------------- walkthrough focus
  /** Focus a walkthrough step (null = whole network). move=false only refreshes highlights. */
  focus(step, move = true) {
    const k = step && step.focus !== undefined ? step.focus : null;
    this.focusK = k;
    this.setFocusLayer(k, step ? step.highlight : null);
    if (!move) return;
    if (k === null) this.flyHome();
    else {
      const { center, radius } = this.focusInfo(k);
      const dir = (this.view.focusDir || this.view.homeOffset).clone().normalize();
      this.flyTo(center, center.clone().add(dir.multiplyScalar(this.distanceFor(radius))));
    }
  }

  /** Camera distance at which a sphere of this radius fills the free area between the panels. */
  distanceFor(radius) {
    const t = Math.tan(THREE.MathUtils.degToRad(this.camera.fov / 2));
    const h = this.container.clientHeight || 1, w = this.container.clientWidth || 1;
    const vert = (radius * 1.15) / (t * (this.visibleFrac || 1));
    const horiz = (radius * 1.15) / (t * ((w * (this.visibleWFrac || 1)) / h));
    return Math.max(vert, horiz);
  }

  flyHome() {
    const squeeze = this.bottomInset && this.homeFrac ? Math.min(1.6, this.homeFrac / this.visibleFrac) : 1;
    const off = this.view.homeOffset.clone().multiplyScalar((this.fitScale || 1) * (this.extraScale || 1) * squeeze);
    this.flyTo(this.view.target.clone(), this.view.target.clone().add(off));
  }

  flyTo(target, position) {
    this.tween = {
      t0: performance.now(), dur: 1100,
      fromT: this.controls.target.clone(), fromP: this.camera.position.clone(),
      toT: target, toP: position,
    };
  }

  setBottomInset(px) {
    this.bottomInset = px;
    if (this.active) this.resize();
  }

  /** Per-layer brightness for the walkthrough: focused layer full, its input half, rest dim. */
  dimFor(k) {
    const f = this.focusK;
    if (f === null) return 1;
    return k === f ? 1 : k === f - 1 ? 0.5 : 0.14;
  }

  resetView() {
    const off = this.view.homeOffset.clone().multiplyScalar((this.fitScale || 1) * (this.extraScale || 1));
    this.camera.position.copy(this.view.target).add(off);
    this.controls.target.copy(this.view.target);
    this.controls.update();
    this.lastInteraction = -Infinity;
    this.swayCenter = this.homeAzimuth;
  }

  resize() {
    const w = this.container.clientWidth, h = this.container.clientHeight;
    if (!w || !h) return;
    this.renderer.setSize(w, h);
    this.camera.aspect = w / h;
    // centre the network in the gap between the floating side panels
    const left = document.querySelector('.left-col'), right = document.querySelector('.side');
    const overlay = getComputedStyle(left).position === 'fixed';
    const lr = left.getBoundingClientRect().right, rl = w - right.getBoundingClientRect().left;
    const shiftX = overlay ? (lr - rl) / 2 : 0;
    // free area between the top bar and the bottom dock (controls / walkthrough card)
    const top = overlay ? document.querySelector('.topbar').getBoundingClientRect().bottom : 0;
    const bottom = overlay ? h - document.querySelector('.bottom-dock').getBoundingClientRect().top : 0;
    this.camera.setViewOffset(w, h, -shiftX, (bottom - top) / 2 + (this.bottomInset ? 0 : 20), w, h);
    this.camera.updateProjectionMatrix();
    const visW = overlay ? w - lr - rl : w;
    const visibleAspect = visW / h;
    this.visibleFrac = Math.max(0.2, (h - top - bottom) / h);
    this.visibleWFrac = visW / w;
    if (!this.bottomInset) this.homeFrac = this.visibleFrac;
    // pull the camera back on narrow screens so the whole network fits
    const scale = clamp(this.view.fit / visibleAspect, 1, 2.8);
    if (scale !== this.fitScale) {
      this.fitScale = scale;
      if (this.lastInteraction === -Infinity) this.resetView();
    }
  }

  // ---- to be implemented by subclasses ----
  tick() {}
  pick() { return null; }
  onHoverChange() {}
  setFocusLayer() {}
  focusInfo() { return { center: this.view.target.clone(), radius: 10 }; }
}

// ---------------------------------------------------------------- helpers
export const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
export const ease = (x) => 1 - Math.pow(1 - x, 3);

export function argmax(a) {
  let best = 0;
  for (let i = 1; i < a.length; i++) if (a[i] > a[best]) best = i;
  return best;
}

export function textSprite(text, { size = 48, color = '#fff', weight = 600 } = {}) {
  const canvas = document.createElement('canvas');
  const g = canvas.getContext('2d');
  const font = `${weight} ${size}px ui-sans-serif, -apple-system, Segoe UI, sans-serif`;
  g.font = font;
  const w = Math.ceil(g.measureText(text).width) + 16;
  canvas.width = w;
  canvas.height = size * 1.4;
  g.font = font;
  g.fillStyle = color;
  g.textAlign = 'center';
  g.textBaseline = 'middle';
  g.fillText(text, w / 2, canvas.height / 2);
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 4;
  const sprite = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, transparent: true, depthWrite: false }));
  sprite.userData.aspect = w / canvas.height;
  sizeSprite(sprite, 1);
  return sprite;
}

export function sizeSprite(sprite, h) {
  sprite.scale.set(h * sprite.userData.aspect, h, 1);
}

/** A LineSegments object with preallocated buffers, drawn additively. */
export function makeLineBuffer(maxSegments) {
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(maxSegments * 6), 3));
  geo.setAttribute('color', new THREE.BufferAttribute(new Float32Array(maxSegments * 6), 3));
  geo.setDrawRange(0, 0);
  const lines = new THREE.LineSegments(
    geo,
    new THREE.LineBasicMaterial({
      vertexColors: true, transparent: true, opacity: 1,
      blending: THREE.AdditiveBlending, depthWrite: false,
    })
  );
  lines.frustumCulled = false;
  lines.userData.max = maxSegments;
  return lines;
}

export const POS = new THREE.Color(0x3ddc84);
export const NEG = new THREE.Color(0xff5a6a);

/**
 * Fill a line buffer with segments. Each entry: [x1,y1,z1,x2,y2,z2, value, strength 0..1].
 * Positive values are green, negative red; the source end is drawn dimmer.
 */
export function writeLines(lines, segs) {
  const pos = lines.geometry.attributes.position.array;
  const col = lines.geometry.attributes.color.array;
  const n = Math.min(segs.length, lines.userData.max);
  for (let s = 0; s < n; s++) {
    const [x1, y1, z1, x2, y2, z2, v, k] = segs[s];
    const c = v >= 0 ? POS : NEG;
    const q = s * 6;
    pos[q] = x1; pos[q + 1] = y1; pos[q + 2] = z1;
    pos[q + 3] = x2; pos[q + 4] = y2; pos[q + 5] = z2;
    col[q] = c.r * k * 0.45; col[q + 1] = c.g * k * 0.45; col[q + 2] = c.b * k * 0.45;
    col[q + 3] = c.r * k; col[q + 4] = c.g * k; col[q + 5] = c.b * k;
  }
  lines.geometry.setDrawRange(0, n * 2);
  lines.geometry.attributes.position.needsUpdate = true;
  lines.geometry.attributes.color.needsUpdate = true;
}
