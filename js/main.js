import { Network } from './network.js';
import { ConvNetwork } from './cnn.js';
import { NetworkScene } from './scene.js';
import { ConvScene } from './cnn-scene.js';
import { canvasToInput, drawInputPreview, lastPreprocess } from './preprocess.js';
import { Tour } from './tour.js';

const $ = (id) => document.getElementById(id);

const pad = $('pad');
const ctx = pad.getContext('2d', { willReadFrequently: true });
const preview = $('preview');
const BRUSH = 19; // px on the 280px pad (≈ MNIST stroke width after scaling)

const models = {}; // mode -> { net, viz }
let mode = location.hash === '#cnn' ? 'cnn' : 'mlp';
let samples = [];
let currentInput = null;
let currentMeta = null;   // how the input was produced (drawing + preprocessing, or an MNIST sample)
let lastResult = null;    // forward pass of the active network on currentInput
let tour;
let featureCanvases = {}, featureShapes = [];

init().catch((err) => {
  console.error(err);
  $('loading').innerHTML =
    `Couldn't load the model.<br><small>${err.message}</small><br><br>` +
    `<small>Open this page through a local server (e.g. VS Code Live Server), not as a file:// URL.</small>`;
});

async function init() {
  const [mlp, cnn, smp] = await Promise.all([
    Network.load('model/model.json'),
    ConvNetwork.load('model/cnn.json'),
    fetch('model/samples.json').then((r) => r.json()),
  ]);
  samples = smp;
  models.mlp = { net: mlp, viz: new NetworkScene($('scene'), mlp) };
  models.cnn = { net: cnn, viz: new ConvScene($('scene'), cnn) };
  window.models = models; // handy for poking around in the browser console

  buildProbabilityBars();
  buildSampleButtons();
  buildFeatureMapCanvases(cnn);
  setupPad();
  setupControls();
  setupModeSwitch();
  setupTour();
  setMode(mode);
  drawInputPreview(preview, null);
  $('loading').classList.add('done');
}

// ------------------------------------------------------------------ modes
function setupModeSwitch() {
  document.querySelectorAll('.mode-switch button').forEach((b) =>
    b.addEventListener('click', () => setMode(b.dataset.mode))
  );
  window.addEventListener('hashchange', () => setMode(location.hash === '#cnn' ? 'cnn' : 'mlp'));
}

function setMode(m) {
  const prev = models[mode] && mode !== m ? models[mode].viz : null;
  if (prev) { prev.focus(null, false); prev.resetView(); }
  mode = m;
  history.replaceState(null, '', m === 'cnn' ? '#cnn' : location.pathname + location.search);
  document.querySelectorAll('.mode-switch button').forEach((b) => b.classList.toggle('active', b.dataset.mode === m));
  for (const [k, { viz }] of Object.entries(models)) viz.setActive(k === m);
  $('mapsPanel').hidden = m !== 'cnn';
  document.body.classList.toggle('mode-cnn', m === 'cnn');
  $('spreadCtl').hidden = m !== 'cnn';
  buildOverview();
  // keep the view controls in sync with the newly visible scene
  const viz = models[m].viz;
  viz.autoRotate = $('rotateChk').checked;
  viz.setLabelsVisible($('labelsChk').checked);
  viz.setConnectionBudget(Number($('connSlider').value));
  runNetwork(currentInput, { animate: !!currentInput });
  if (tour && tour.open) {
    viz.setBottomInset(prev ? prev.bottomInset : 0);
    tour.start(0);
  }
}

// ------------------------------------------------------------------ walkthrough
function setupTour() {
  tour = new Tour({
    getContext: () => {
      const other = mode === 'cnn' ? 'mlp' : 'cnn';
      return {
        mode,
        net: models[mode].net,
        input: currentInput,
        meta: currentMeta,
        result: lastResult,
        other: currentInput
          ? { name: other === 'cnn' ? 'convolutional network' : 'dense network', result: models[other].net.forward(currentInput) }
          : null,
      };
    },
    onFocus: (step, move) => models[mode].viz.focus(step, move),
    onOpenChange: (open) => {
      document.body.classList.toggle('tour-open', open);
      models[mode].viz.setBottomInset(open ? $('tour').offsetHeight + 12 : 0);
    },
    onLoadSample: () => loadSample(),
  });
  $('tourBtn').addEventListener('click', () => (tour.open ? tour.close() : tour.start(0)));
  $('whyBtn').addEventListener('click', () => tour.start('last'));
}

// ------------------------------------------------------------------ inference
let pending = false;
function scheduleUpdate(opts) {
  if (pending) return;
  pending = true;
  requestAnimationFrame(() => {
    pending = false;
    const input = canvasToInput(pad);
    currentMeta = lastPreprocess;
    runNetwork(input, opts);
  });
}

function runNetwork(input, opts = {}) {
  currentInput = input;
  drawInputPreview(preview, input);
  const { net, viz } = models[mode];
  $('whyBtn').hidden = !input;
  if (!input) {
    lastResult = null;
    viz.setIdle();
    showProbabilities(null);
    drawFeatureMaps(null);
    if (tour) tour.refresh();
    return;
  }
  const out = net.forward(input);
  lastResult = out;
  if (tour) tour.refresh();
  if (mode === 'cnn') {
    viz.setActivations(out, opts);
    drawFeatureMaps(out.activations);
  } else {
    viz.setActivations(out.activations, opts);
  }
  showProbabilities(out.probs);
}

// ------------------------------------------------------------------ drawing pad
function setupPad() {
  let drawing = false, erasing = false, last = null;

  const point = (e) => {
    const r = pad.getBoundingClientRect();
    return { x: ((e.clientX - r.left) / r.width) * pad.width, y: ((e.clientY - r.top) / r.height) * pad.height };
  };

  const stroke = (from, to) => {
    ctx.globalCompositeOperation = erasing ? 'destination-out' : 'source-over';
    ctx.strokeStyle = ctx.fillStyle = '#ffffff';
    ctx.lineWidth = erasing ? BRUSH * 1.8 : BRUSH;
    ctx.lineCap = ctx.lineJoin = 'round';
    ctx.shadowColor = 'rgba(255,255,255,0.9)';
    ctx.shadowBlur = erasing ? 0 : 4;
    ctx.beginPath();
    ctx.moveTo(from.x, from.y);
    ctx.lineTo(to.x, to.y);
    ctx.stroke();
    ctx.globalCompositeOperation = 'source-over';
    ctx.shadowBlur = 0;
  };

  pad.addEventListener('contextmenu', (e) => e.preventDefault());
  pad.addEventListener('pointerdown', (e) => {
    e.preventDefault();
    pad.setPointerCapture(e.pointerId);
    drawing = true;
    erasing = e.button === 2 || e.buttons === 2;
    last = point(e);
    stroke(last, last);
    markInk(true);
    scheduleUpdate();
  });
  pad.addEventListener('pointermove', (e) => {
    if (!drawing) return;
    const p = point(e);
    stroke(last, p);
    last = p;
    scheduleUpdate();
  });
  const end = () => {
    if (!drawing) return;
    drawing = false;
    scheduleUpdate();
  };
  pad.addEventListener('pointerup', end);
  pad.addEventListener('pointercancel', end);

  $('clearBtn').addEventListener('click', clearPad);
  $('randomBtn').addEventListener('click', () => loadSample());
  window.addEventListener('keydown', (e) => {
    if (e.target.tagName === 'INPUT') return;
    if (e.key === 'Escape' && tour.open) return tour.close();
    if (e.key === 'c' || e.key === 'Escape') clearPad();
    if (e.key === 'r') loadSample();
    if (e.key === 'm') setMode(mode === 'mlp' ? 'cnn' : 'mlp');
    if (/^[0-9]$/.test(e.key)) loadSample(Number(e.key));
  });
}

function clearPad() {
  ctx.clearRect(0, 0, pad.width, pad.height);
  markInk(false);
  currentMeta = null;
  runNetwork(null);
}

function markInk(v) {
  $('padEmpty').classList.toggle('hidden', v);
}

/** Paint a real MNIST test digit onto the pad and run it. */
function loadSample(digit) {
  const pool = digit === undefined ? samples : samples.filter((s) => s.label === digit);
  const s = pool[Math.floor(Math.random() * pool.length)];
  const bytes = Uint8Array.from(atob(s.pixels), (ch) => ch.charCodeAt(0));
  const input = new Float32Array(784);
  const small = document.createElement('canvas');
  small.width = small.height = 28;
  const g = small.getContext('2d');
  const img = g.createImageData(28, 28);
  for (let i = 0; i < 784; i++) {
    input[i] = bytes[i] / 255;
    img.data[i * 4] = img.data[i * 4 + 1] = img.data[i * 4 + 2] = 255;
    img.data[i * 4 + 3] = bytes[i];
  }
  g.putImageData(img, 0, 0);
  ctx.clearRect(0, 0, pad.width, pad.height);
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(small, 0, 0, pad.width, pad.height);
  markInk(true);
  currentMeta = { source: 'sample', label: s.label };
  runNetwork(input, { animate: true }); // use the exact MNIST pixels
}

function buildSampleButtons() {
  const col = $('sampleButtons');
  for (let d = 0; d < 10; d++) {
    const b = document.createElement('button');
    b.textContent = d;
    b.title = `Load an MNIST "${d}"`;
    b.addEventListener('click', () => loadSample(d));
    col.appendChild(b);
  }
}

// ------------------------------------------------------------------ feature maps (CNN)
function buildFeatureMapCanvases(cnn) {
  const make = (parent, n, size) =>
    Array.from({ length: n }, (_, i) => {
      const c = document.createElement('canvas');
      c.width = c.height = size;
      c.title = `map ${i + 1}`;
      $(parent).appendChild(c);
      return c;
    });
  const conv1 = cnn.layers[0];
  const kernels = make('kernels', conv1.filters, cnn.K);
  // filters never change, so draw them once (green = positive weight, red = negative)
  let max = 0;
  for (const w of conv1.W) max = Math.max(max, Math.abs(w));
  kernels.forEach((cv, f) => {
    const g = cv.getContext('2d');
    const img = g.createImageData(cnn.K, cnn.K);
    for (let p = 0; p < cnn.K * cnn.K; p++) {
      const v = conv1.W[p * conv1.filters + f] / max;
      const a = Math.min(1, Math.abs(v));
      img.data[p * 4] = v < 0 ? 40 + 215 * a : 12;
      img.data[p * 4 + 1] = v > 0 ? 40 + 180 * a : 14;
      img.data[p * 4 + 2] = v > 0 ? 40 + 92 * a : 40 + 66 * a;
      img.data[p * 4 + 3] = 255;
    }
    g.putImageData(img, 0, 0);
  });
  featureCanvases = {
    1: make('maps1', cnn.shapes[1].c, cnn.shapes[1].w),
    3: make('maps2', cnn.shapes[3].c, cnn.shapes[3].w),
  };
  featureShapes = cnn.shapes;
  drawFeatureMaps(null);
}

function drawFeatureMaps(acts) {
  for (const k of [1, 3]) {
    const s = featureShapes[k];
    const a = acts ? acts[k] : null;
    let max = 0;
    if (a) for (const v of a) if (v > max) max = v;
    featureCanvases[k].forEach((cv, c) => {
      const g = cv.getContext('2d');
      const img = g.createImageData(s.w, s.h);
      for (let p = 0; p < s.w * s.h; p++) {
        const v = a && max > 0 ? Math.pow(a[p * s.c + c] / max, 0.7) : 0;
        img.data[p * 4] = 5 + 225 * v;
        img.data[p * 4 + 1] = 8 + 245 * v;
        img.data[p * 4 + 2] = 22 + 233 * v;
        img.data[p * 4 + 3] = 255;
      }
      g.putImageData(img, 0, 0);
    });
  }
}

// ------------------------------------------------------------------ side panels
function buildProbabilityBars() {
  const ul = $('probs');
  for (let d = 0; d < 10; d++) {
    const li = document.createElement('li');
    li.innerHTML = `<span class="d">${d}</span><span class="bar"><span class="fill"></span></span><span class="pct">0.0%</span>`;
    ul.appendChild(li);
  }
}

function showProbabilities(probs) {
  const items = [...$('probs').children];
  if (!probs) {
    items.forEach((li) => {
      li.classList.remove('top');
      li.querySelector('.fill').style.width = '0%';
      li.querySelector('.pct').textContent = '0.0%';
    });
    $('predDigit').textContent = '–';
    $('predLabel').textContent = 'Waiting for input';
    return;
  }
  let best = 0;
  probs.forEach((p, d) => { if (p > probs[best]) best = d; });
  items.forEach((li, d) => {
    li.classList.toggle('top', d === best);
    li.querySelector('.fill').style.width = (probs[d] * 100).toFixed(1) + '%';
    li.querySelector('.pct').textContent = (probs[d] * 100).toFixed(1) + '%';
  });
  const conf = probs[best];
  $('predDigit').textContent = best;
  $('predLabel').textContent =
    conf > 0.9 ? 'Confident' : conf > 0.6 ? 'Fairly sure' : 'Unsure – try drawing bigger or clearer';
}

function buildOverview() {
  const fmt = (n) => n.toLocaleString('en-US');
  const net = models[mode].net;
  let rows, cards;
  if (mode === 'mlp') {
    $('overviewTitle').textContent = 'Dense network';
    rows = [
      ['Total parameters', fmt(net.parameterCount)],
      ['Input neurons', fmt(net.sizes[0]) + ' (28×28)'],
      ['Hidden layers', `${net.sizes[1]} → ${net.sizes[2]}`],
      ['Output classes', fmt(net.sizes[3])],
      ['Test accuracy', (net.testAccuracy * 100).toFixed(2) + '%'],
    ];
    cards = net.layers.map((l) => {
      const act = l.activation === 'linear' ? 'softmax' : l.activation.toUpperCase();
      return [`${l.name} · ${l.inputs} → ${l.outputs}`, `${act} · ${fmt(l.W.length)} weights + ${fmt(l.b.length)} bias`];
    });
  } else {
    $('overviewTitle').textContent = 'Convolutional network';
    const sh = (s) => (s.h === 1 ? `${s.w}` : `${s.h}×${s.w}×${s.c}`);
    rows = [
      ['Total parameters', fmt(net.parameterCount)],
      ['Input', '28×28×1'],
      ['Conv blocks', `${net.shapes[2].c} → ${net.shapes[4].c} maps`],
      ['Dense', `${net.shapes[5].w} → ${net.shapes[6].w}`],
      ['Test accuracy', (net.testAccuracy * 100).toFixed(2) + '%'],
    ];
    cards = net.layers.map((l, k) => {
      const out = sh(net.shapes[k + 1]);
      if (l.type === 'conv') return [`${l.name} · ${net.K}×${net.K} conv → ${out}`, `ReLU · ${fmt(l.W.length)} weights + ${fmt(l.b.length)} bias`];
      if (l.type === 'maxpool') return [`${l.name} · 2×2 max → ${out}`, 'no parameters, keeps the strongest signal'];
      const act = l.activation === 'linear' ? 'softmax' : 'ReLU';
      return [`${l.name} · ${l.inputs} → ${l.outputs}`, `${act} · ${fmt(l.W.length)} weights + ${fmt(l.b.length)} bias`];
    });
  }
  $('stats').innerHTML = rows.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join('');
  $('layerCards').innerHTML = cards
    .map(([t, m]) => `<div class="layer-card"><div class="title">${t}</div><div class="meta">${m}</div></div>`)
    .join('');
}

// ------------------------------------------------------------------ bottom controls
function setupControls() {
  const slider = $('connSlider');
  const show = () => ($('connVal').textContent = Number(slider.value).toLocaleString('en-US'));
  show();
  slider.addEventListener('input', () => {
    show();
    models[mode].viz.setConnectionBudget(Number(slider.value));
  });
  const spread = $('spreadSlider');
  const showSpread = () => ($('spreadVal').textContent = Number(spread.value).toFixed(1) + '×');
  showSpread();
  spread.addEventListener('input', () => {
    showSpread();
    models.cnn.viz.setSpread(Number(spread.value));
  });
  $('rotateChk').addEventListener('change', (e) => (models[mode].viz.autoRotate = e.target.checked));
  $('labelsChk').addEventListener('change', (e) => models[mode].viz.setLabelsVisible(e.target.checked));
  $('resetViewBtn').addEventListener('click', () => models[mode].viz.resetView());
}
