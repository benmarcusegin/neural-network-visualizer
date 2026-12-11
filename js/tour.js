// The step-by-step walkthrough card: renders steps from explain.js, draws the
// little charts, and tells the 3D scene what to focus on.
import { buildSteps } from './explain.js';

const $ = (id) => document.getElementById(id);
const AUTOPLAY_MS = 9000;

export class Tour {
  /**
   * @param {{getContext: () => object, onFocus: (step|null) => void, onOpenChange: (open:boolean) => void, onLoadSample: () => void}} hooks
   */
  constructor(hooks) {
    this.hooks = hooks;
    this.open = false;
    this.index = 0;
    this.steps = [];
    this.timer = null;
    this.el = $('tour');

    $('tourNext').addEventListener('click', () => this.go(this.index + 1, true));
    $('tourPrev').addEventListener('click', () => this.go(this.index - 1, true));
    $('tourClose').addEventListener('click', () => this.close());
    $('tourPlay').addEventListener('click', () => this.toggleAutoplay());
    window.addEventListener('keydown', (e) => {
      if (!this.open || e.target.tagName === 'INPUT') return;
      if (e.key === 'ArrowRight') { this.go(this.index + 1, true); e.preventDefault(); }
      if (e.key === 'ArrowLeft') { this.go(this.index - 1, true); e.preventDefault(); }
    });
  }

  start(index = 0) {
    this.open = true;
    this.el.hidden = false;
    this.hooks.onOpenChange(true);
    this.rebuild();
    this.go(index === 'last' ? this.steps.length - 2 : index, true);
  }

  close() {
    this.stopAutoplay();
    this.open = false;
    this.el.hidden = true;
    this.lastFocusKey = undefined;
    this.hooks.onOpenChange(false); // un-squeeze the view first, then fly home
    this.hooks.onFocus(null);
  }

  /** Recompute all steps from the current input (called after every network run). */
  refresh() {
    if (!this.open) return;
    if (this.pending) return;
    this.pending = true;
    requestAnimationFrame(() => {
      this.pending = false;
      const wasEmpty = this.steps.length === 1 && this.steps[0].empty;
      this.rebuild();
      if (wasEmpty && this.steps.length > 1) this.index = 0;
      this.go(this.index, false);
    });
  }

  rebuild() {
    this.steps = buildSteps(this.hooks.getContext());
    const dots = $('tourDots');
    if (dots.children.length !== this.steps.length) {
      dots.innerHTML = '';
      this.steps.forEach((_, i) => {
        const b = document.createElement('button');
        b.setAttribute('aria-label', `Step ${i + 1}`);
        b.addEventListener('click', () => this.go(i, true));
        dots.appendChild(b);
      });
    }
  }

  /** Show step i. `user` = navigation by the user (stops auto-play when they click). */
  go(i, user) {
    if (user && this.timer && i !== this.index + 1) this.stopAutoplay();
    this.index = Math.max(0, Math.min(this.steps.length - 1, i));
    const s = this.steps[this.index];
    $('tourStep').textContent = s.empty ? 'Walkthrough' : `Step ${this.index + 1} of ${this.steps.length}`;
    $('tourTitle').textContent = s.title;
    $('tourText').innerHTML = s.html + (s.empty ? '<button class="btn btn-small btn-accent" id="tourSample">Load a random sample</button>' : '');
    if (s.empty) $('tourSample').addEventListener('click', () => this.hooks.onLoadSample());
    [...$('tourDots').children].forEach((d, k) => d.classList.toggle('on', k === this.index));
    $('tourPrev').disabled = this.index === 0;
    $('tourNext').disabled = this.index === this.steps.length - 1;
    $('tourNext').textContent = this.index === this.steps.length - 2 ? 'Verdict →' : 'Next →';
    this.renderVisuals(s.visuals);

    // only move the camera when the focus actually changes, not on every redraw
    const key = `${s.focus}`;
    if (key !== this.lastFocusKey) {
      this.lastFocusKey = key;
      this.hooks.onFocus(s, true);
    } else {
      this.hooks.onFocus(s, false);
    }
  }

  toggleAutoplay() {
    if (this.timer) return this.stopAutoplay();
    $('tourPlay').textContent = 'Pause';
    $('tourPlay').classList.add('playing');
    if (this.index >= this.steps.length - 1) this.go(0, false);
    this.timer = setInterval(() => {
      if (this.index >= this.steps.length - 1) return this.stopAutoplay();
      this.go(this.index + 1, false);
    }, AUTOPLAY_MS);
  }

  stopAutoplay() {
    clearInterval(this.timer);
    this.timer = null;
    $('tourPlay').textContent = 'Auto-play';
    $('tourPlay').classList.remove('playing');
  }

  // ------------------------------------------------------------------ mini charts
  renderVisuals(visuals) {
    const box = $('tourVisual');
    box.innerHTML = '';
    box.hidden = !visuals.length;
    for (const v of visuals) {
      if (v.type === 'arrow') {
        const a = document.createElement('span');
        a.className = 'tour-arrow';
        a.textContent = '→';
        box.appendChild(a);
        continue;
      }
      const fig = document.createElement('figure');
      const cv = document.createElement('canvas');
      if (v.type === 'img') drawImage(cv, v);
      else drawBars(cv, v);
      fig.appendChild(cv);
      if (v.caption) {
        const cap = document.createElement('figcaption');
        cap.textContent = v.caption;
        fig.appendChild(cap);
      }
      fig.className = v.type === 'bars' ? 'wide' : '';
      box.appendChild(fig);
    }
  }
}

const BG = [9, 13, 32];
const GREEN = [61, 220, 132], RED = [255, 90, 106], CYAN = [62, 230, 208];

/** Draw a small grid (28×28 input, a kernel, a feature map…) scaled up with crisp pixels. */
function drawImage(cv, { w, h, data, diverging, overlay, rect }) {
  const S = 112;
  cv.width = cv.height = S;
  const small = document.createElement('canvas');
  small.width = w; small.height = h;
  const g = small.getContext('2d');
  const img = g.createImageData(w, h);
  let max = 0;
  for (const v of data) max = Math.max(max, Math.abs(v));
  max = max || 1;
  for (let p = 0; p < w * h; p++) {
    const v = data[p];
    let c;
    if (diverging) {
      const a = Math.min(1, Math.abs(v) / max);
      const base = v >= 0 ? GREEN : RED;
      c = BG.map((b, k) => b + (base[k] - b) * a);
      if (overlay) { // the user's ink as a white wash on top
        const o = overlay[p] * 0.6;
        c = c.map((x) => x + (255 - x) * o);
      }
    } else if (v < 0) {
      c = [18, 24, 50]; // gap (used in the pooled-maps mosaic)
    } else {
      const a = Math.pow(v / max, 0.8);
      c = BG.map((b, k) => b + (255 - b) * a);
    }
    img.data.set([c[0], c[1], c[2], 255], p * 4);
  }
  g.putImageData(img, 0, 0);
  const ctx = cv.getContext('2d');
  ctx.imageSmoothingEnabled = false;
  const scale = S / Math.max(w, h);
  ctx.drawImage(small, (S - w * scale) / 2, (S - h * scale) / 2, w * scale, h * scale);
  if (rect) {
    ctx.strokeStyle = `rgb(${CYAN})`;
    ctx.lineWidth = 2;
    ctx.shadowColor = `rgba(${CYAN},0.8)`;
    ctx.shadowBlur = 6;
    ctx.strokeRect(rect[0] * scale + 1, rect[1] * scale + 1, rect[2] * scale - 2, rect[3] * scale - 2);
  }
}

/** Bar chart of a layer's values; highlighted bars in cyan, the runner-up in blue. */
function drawBars(cv, { values, highlight = [], second = [], labels, signed, max }) {
  const W = 260, H = 112, n = values.length;
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  cv.width = W * dpr; cv.height = H * dpr;
  cv.style.width = W + 'px';
  cv.style.height = H + 'px';
  const g = cv.getContext('2d');
  g.scale(dpr, dpr);
  const top = 6, bottom = labels ? H - 16 : H - 4;
  let lo = 0, hi = max || 0;
  for (const v of values) { hi = Math.max(hi, v); lo = Math.min(lo, v); }
  if (!signed) lo = 0;
  hi = hi || 1;
  const y = (v) => bottom - ((v - lo) / (hi - lo)) * (bottom - top);
  const bw = W / n;
  g.fillStyle = 'rgba(255,255,255,0.06)';
  g.fillRect(0, top, W, bottom - top);
  for (let i = 0; i < n; i++) {
    const v = values[i];
    const col = highlight.includes(i) ? `rgb(${CYAN})` : second.includes(i) ? 'rgb(91,140,255)'
      : signed && v < 0 ? 'rgba(255,90,106,0.75)' : 'rgba(180,195,240,0.55)';
    g.fillStyle = col;
    const y0 = y(Math.max(0, lo)), y1 = y(v);
    const gap = n > 40 ? 0.5 : Math.max(1, bw * 0.18);
    g.fillRect(i * bw + gap / 2, Math.min(y0, y1), Math.max(1, bw - gap), Math.max(1, Math.abs(y1 - y0)));
    if (labels) {
      g.fillStyle = highlight.includes(i) ? `rgb(${CYAN})` : '#8d9ac4';
      g.font = '600 10px ui-monospace, Menlo, monospace';
      g.textAlign = 'center';
      g.fillText(String(i), i * bw + bw / 2, H - 4);
    }
  }
  if (signed && lo < 0) {
    g.fillStyle = 'rgba(255,255,255,0.35)';
    g.fillRect(0, y(0), W, 1);
  }
}
