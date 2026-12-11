// Language model in slow motion: page controller.
import { Tokenizer, chatPrompt } from './tokenizer.js';
import { TowerScene } from './tower-scene.js';
import { narrate, attentionRow, escapeHtml } from './narrate.js';

const $ = (id) => document.getElementById(id);

const MODELS = {
  '135m': { name: 'SmolLM2-135M-Instruct', size: '270 MB',
    base: 'https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/resolve/main/' },
  '360m': { name: 'SmolLM2-360M-Instruct', size: '725 MB, smarter but ~3× slower',
    base: 'https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct/resolve/main/' },
};
const params = new URLSearchParams(location.search);
if (params.get('model')) { // e.g. ?model=models/my-model/ for a self-hosted copy
  MODELS.custom = { name: 'Custom model', size: 'custom', base: params.get('model').replace(/\/?$/, '/') };
}
const SPEEDS = [0, 250, 600, 1200, 2500, 5000];            // ms per token on screen
const SPEED_NAMES = ['max', '0.25 s/token', '0.6 s/token', '1.2 s/token', '2.5 s/token', '5 s/token'];
const EXAMPLES = ['What is the capital of France?', 'What is 7 + 5?', 'Write a haiku about rain.',
  'Why is the sky blue?', 'Name three fruits.', 'Translate "good morning" into German.'];
const END_TEXT = ['<|im_end|>', '<|endoftext|>'];

const st = {
  worker: null, tok: null, info: null, lensLayers: [], scene: null, modelKey: null,
  promptIds: [], steps: [], view: -1, seen: -1, playing: false, waiting: false, finished: false,
  epoch: 0, timer: null, stepOnce: false, lastTiming: null, endIds: new Set(),
};

// ------------------------------------------------------------------ setup
function init() {
  for (const ex of EXAMPLES) {
    const b = document.createElement('button');
    b.textContent = ex;
    b.addEventListener('click', () => { $('prompt').value = ex; generate(); });
    $('examples').appendChild(b);
  }
  for (const [k, m] of Object.entries(MODELS)) {
    const o = document.createElement('option');
    o.value = k; o.textContent = `${m.name} (${m.size})`;
    $('modelSel').appendChild(o);
  }
  if (MODELS.custom) $('modelSel').value = 'custom';
  $('modelSel').addEventListener('change', () => prepareModel($('modelSel').value));

  const temp = $('temp');
  const showTemp = () => {
    const t = Number(temp.value);
    $('tempVal').textContent = t.toFixed(2);
    $('tempHelp').textContent = t <= 0.01
      ? '0 = always take the most likely token (same answer every time).'
      : t < 0.6 ? 'Low: mostly picks the top candidates, with a little variety.'
        : t <= 1 ? 'Medium: more varied, occasionally surprising.'
          : 'High: adventurous, often goes off the rails. Fun to watch!';
  };
  temp.addEventListener('input', showTemp); showTemp();
  const maxTok = $('maxTok');
  const showMax = () => ($('maxVal').textContent = `${maxTok.value} tokens`);
  maxTok.addEventListener('input', showMax); showMax();
  const speed = $('speed');
  const showSpeed = () => ($('speedVal').textContent = SPEED_NAMES[speed.value]);
  speed.addEventListener('input', showSpeed); showSpeed();

  $('genBtn').addEventListener('click', generate);
  $('prompt').addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); generate(); }
  });
  $('playBtn').addEventListener('click', () => (st.playing ? pause() : play()));
  $('fwdBtn').addEventListener('click', stepForward);
  $('backBtn').addEventListener('click', () => { pause(); if (st.view > 0) show(st.view - 1, false); });
  $('firstBtn').addEventListener('click', () => { pause(); if (st.steps.length) show(0, false); });
  $('attnLayer').addEventListener('change', () => st.view >= 0 && render(st.view));
  $('rotateChk').addEventListener('change', (e) => st.scene && (st.scene.autoRotate = e.target.checked));
  $('resetViewBtn').addEventListener('click', () => st.scene && st.scene.resetView());
  $('loadBtn').addEventListener('click', () => loadModel(st.modelKey));
  window.addEventListener('keydown', (e) => {
    if (['TEXTAREA', 'INPUT', 'SELECT'].includes(e.target.tagName)) return;
    if (e.key === ' ') { e.preventDefault(); st.playing ? pause() : play(); }
    if (e.key === 'ArrowRight') { e.preventDefault(); stepForward(); }
    if (e.key === 'ArrowLeft') { e.preventDefault(); pause(); if (st.view > 0) show(st.view - 1, false); }
  });
  prepareModel($('modelSel').value);
}

const settings = () => ({
  temperature: Number($('temp').value), topK: 40, lens: $('lensChk').checked, seed: Number($('seed').value) || 1,
});
const maxTokens = () => Number($('maxTok').value);
const speedMs = () => SPEEDS[$('speed').value];

// ------------------------------------------------------------------ model loading
async function prepareModel(key) {
  st.modelKey = key;
  const m = MODELS[key];
  setProgress(0);
  $('genBtn').disabled = true;
  let cached = false;
  try {
    const c = await caches.open('nnv-llm-v1');
    cached = !!(await c.match(new URL(m.base + 'model.safetensors', location.href).href));
  } catch { /* no Cache API */ }
  if (cached || key === 'custom') return loadModel(key);
  $('loadText').innerHTML = `<b>${m.name}</b> is an open-source model by Hugging Face (${m.size}). It downloads once and is then saved in your browser.`;
  $('loadBtn').hidden = false;
  $('loadBtn').textContent = `Download ${m.name}`;
}

function loadModel(key) {
  const m = MODELS[key];
  $('loadBtn').hidden = true;
  if (st.worker) st.worker.terminate();
  st.worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
  st.worker.onmessage = (e) => onWorker(e.data);
  st.worker.onerror = (e) => { $('loadText').textContent = `Worker error: ${e.message}`; };
  $('loadText').textContent = `Loading ${m.name}…`;
  // resolve relative paths against the page (the worker would resolve them against its own folder)
  st.worker.postMessage({ type: 'load', base: new URL(m.base, location.href).href });
}

function setProgress(f) { $('loadBar').style.width = `${Math.round(f * 100)}%`; }

function onWorker(m) {
  if (m.type === 'progress') {
    if (m.label === 'weights' && m.total) {
      setProgress(m.frac);
      $('loadText').textContent = `Downloading weights: ${(m.got / 1e6).toFixed(0)} of ${(m.total / 1e6).toFixed(0)} MB…`;
    } else if (m.label === 'weights' && m.cached) {
      $('loadText').textContent = 'Loading the saved model from your browser…';
    } else if (m.label === 'unpacking') {
      setProgress(1);
      $('loadText').textContent = 'Unpacking the weights…';
    } else if (m.label === 'reading') {
      $('speedNote').textContent = `reading your prompt… ${Math.round(m.frac * 100)}%`;
    }
    return;
  }
  if (m.type === 'ready') return onReady(m);
  if (m.type === 'error') {
    $('loadText').textContent = `Problem: ${m.message}`;
    st.waiting = false;
    return;
  }
  if (m.epoch !== st.epoch) return; // result from an abandoned branch
  if (m.type === 'prefilled') {
    $('speedNote').textContent = `read ${m.tokens} prompt tokens in ${(m.ms / 1000).toFixed(1)} s`;
  } else if (m.type === 'step') {
    onStep(m);
  }
}

function onReady(m) {
  st.tok = new Tokenizer(m.tokenizer);
  st.info = m.config;
  st.lensLayers = m.lensLayers;
  st.endIds = new Set(END_TEXT.map((t) => st.tok.tokenId(t)).filter((x) => x !== undefined));
  setProgress(1);
  const name = MODELS[st.modelKey].name;
  $('loadText').innerHTML = `<b>${name}</b> ready: ${(m.config.params / 1e6).toFixed(1)}M parameters, ${m.config.layers} layers, saved in your browser.`;
  $('genBtn').disabled = false;
  // layer choices for the attention panel
  const sel = $('attnLayer');
  sel.length = 1;
  for (let l = 0; l < m.config.layers; l++) {
    const o = document.createElement('option');
    o.value = l; o.textContent = `Layer ${l}`;
    sel.appendChild(o);
  }
  if (st.scene) {
    st.scene.setActive(false);
    st.scene.renderer.domElement.remove();
    st.scene.renderer.dispose();
  }
  st.scene = new TowerScene($('scene'), { lensLayers: m.lensLayers, layers: m.config.layers });
  st.scene.autoRotate = $('rotateChk').checked;
  st.scene.setActive(true);
  resetRun();
}

// ------------------------------------------------------------------ generation & playback
function resetRun() {
  st.epoch++;
  st.steps = []; st.view = -1; st.seen = -1; st.finished = false; st.waiting = false;
  clearTimeout(st.timer);
}

function generate() {
  if (!st.tok || !st.worker) return;
  const q = $('prompt').value.trim();
  if (!q) return;
  resetRun();
  st.question = q;
  st.promptIds = st.tok.encode(chatPrompt(q));
  st.waiting = true;
  st.playing = true;
  updatePlay();
  renderAnswer();
  $('story').innerHTML = '';
  $('speedNote').textContent = `reading your prompt (${st.promptIds.length} tokens)…`;
  st.worker.postMessage({ type: 'start', ids: st.promptIds, settings: settings(), epoch: st.epoch });
}

function onStep(m) {
  st.waiting = false;
  if (m.timing) st.lastTiming = m.timing;
  if (m.partial) { // a forced token: same distribution, new choice and lens
    Object.assign(st.steps[m.step], { chosen: m.chosen, forced: true, lens: m.lens });
    show(m.step, true);
    return;
  }
  st.steps[m.step] = m;
  if (st.lastTiming) {
    const ms = st.lastTiming.forward + st.lastTiming.lens;
    $('speedNote').textContent = `model: ${Math.round(st.lastTiming.forward)} ms/token` +
      (st.lastTiming.lens ? ` + ${Math.round(st.lastTiming.lens)} ms layer guesses` : '') + ` (≈${(1000 / ms).toFixed(1)} tokens/s)`;
  }
  const want = st.view + 1;
  if (m.step === want && (st.playing || st.stepOnce) && !st.timer) {
    st.stepOnce = false;
    show(want, true);
  } else if (m.step === 0 && st.view < 0) {
    show(0, true);
  }
}

function isEnd(id) { return st.endIds.has(id); }

function requestNext() {
  if (st.waiting || st.finished || !st.steps.length) return;
  const last = st.steps.length - 1;
  if (isEnd(st.steps[last].chosen) || st.steps.length >= maxTokens()) { st.finished = true; return; }
  st.waiting = true;
  st.worker.postMessage({ type: 'next', token: st.steps[last].chosen, step: last + 1, settings: settings(), epoch: st.epoch });
}

/** Display step k (animate = climb animation). */
function show(k, animate) {
  clearTimeout(st.timer);
  st.timer = null;
  st.view = k;
  st.seen = Math.max(st.seen, k);
  render(k, animate);
  if (k === st.steps.length - 1) requestNext(); // compute the next token while this one is on screen
  if (st.playing) {
    const dur = Math.max(speedMs(), 30);
    st.timer = setTimeout(() => {
      st.timer = null;
      if (!st.playing) return;
      if (st.steps[k + 1]) show(k + 1, true);
      else if (st.finished || (k === st.steps.length - 1 && !st.waiting && isEnd(st.steps[k].chosen))) { st.finished = true; pause(); }
      // otherwise wait: onStep() continues playback when the next token arrives
    }, dur);
  }
}

function play() {
  if (!st.steps.length) return generate();
  st.playing = true;
  updatePlay();
  if (st.view >= st.steps.length - 1 && (st.finished || isEnd(st.steps[st.view].chosen))) show(0, true);
  else if (st.steps[st.view + 1]) show(st.view + 1, true);
  else requestNext();
}

function pause() {
  st.playing = false;
  clearTimeout(st.timer);
  st.timer = null;
  updatePlay();
}

function stepForward() {
  pause();
  if (!st.steps.length) return;
  if (st.steps[st.view + 1]) show(st.view + 1, true);
  else if (!st.finished && !isEnd(st.steps[st.view].chosen)) { st.stepOnce = true; requestNext(); }
}

function updatePlay() { $('playBtn').textContent = st.playing ? '❚❚ Pause' : '▶ Play'; }

/** Force a different token at the step currently on screen. */
function force(id) {
  const k = st.view;
  if (k < 0 || !st.steps[k] || st.steps[k].chosen === id) return;
  st.epoch++;
  st.steps.length = k + 1;
  st.seen = k;
  st.finished = false;
  st.steps[k] = { ...st.steps[k], chosen: id, forced: true, lens: null };
  const ids = st.promptIds.concat(st.steps.slice(0, k).map((s) => s.chosen));
  st.waiting = true;
  st.worker.postMessage({ type: 'force', step: k, ids, token: id, settings: settings(), epoch: st.epoch });
  render(k, false);
}

// ------------------------------------------------------------------ rendering
const shown = (id) => st.tok.display(id);
const visible = (t) => escapeHtml(t).replace(/ /g, '<span class="sp">·</span>');
const pct = (p) => (p >= 0.995 ? '>99%' : p < 0.001 ? '<0.1%' : `${(p * 100).toFixed(p < 0.1 ? 1 : 0)}%`);

function allIdsAt(k) { // tokens in the context when step k was computed
  return st.promptIds.concat(st.steps.slice(0, k).map((s) => s.chosen));
}

function render(k, animate) {
  const s = st.steps[k];
  if (!s) return;
  renderAnswer();
  const ids = allIdsAt(k);
  const input = ids[ids.length - 1];
  const layerSel = $('attnLayer').value === 'all' ? 'all' : Number($('attnLayer').value);

  // candidates
  $('candTitle').textContent = `Next-token candidates · step ${k + 1}`;
  const cands = (s.candidates || []).slice().sort((a, b) => b.raw - a.raw);
  const maxP = cands.length ? cands[0].raw : 1;
  const T = settings().temperature;
  $('cands').innerHTML = cands.map((c) => `
    <li class="${c.id === s.chosen ? 'chosen' : ''}" data-id="${c.id}"
        title="Model probability ${pct(c.raw)}${T > 0.01 && Math.abs(T - 1) > 0.01 ? ` · chance of being picked at temperature ${T}: ${pct(c.p)}` : ''} · click to force this token">
      <span class="tokname">${c.id === s.chosen ? '✓ ' : ''}${visible(shown(c.id))}</span>
      <span class="bar"><span class="fill" style="width:${(100 * c.raw) / maxP}%"></span></span>
      <span class="pct">${pct(c.raw)}</span>
    </li>`).join('');
  if (s.forced && !cands.some((c) => c.id === s.chosen)) {
    $('cands').insertAdjacentHTML('beforeend', `<li class="chosen"><span class="tokname">✓ ${visible(shown(s.chosen))}</span><span>(forced)</span><span></span></li>`);
  }
  $('cands').querySelectorAll('li[data-id]').forEach((li) => li.addEventListener('click', () => force(Number(li.dataset.id))));

  // attention
  if (s.attn) {
    const row = attentionRow(s, layerSel, st.info.layers);
    const ranked = Array.from(row.keys()).filter((p) => p > 0).sort((a, b) => row[b] - row[a]);
    const top = ranked.slice(0, 8);
    const maxA = top.length ? row[top[0]] : 1;
    $('attnList').innerHTML = top.map((p) => `
      <li title="position ${p}"><span class="tokname">${visible(shown(ids[p]))}</span>
      <span class="bar"><span class="fill" style="width:${(100 * row[p]) / maxA}%"></span></span>
      <span class="pct">${pct(row[p])}</span></li>`).join('');
    $('sinkNote').textContent = row[0] > 0.2
      ? `The first token takes ${pct(row[0])} of the attention: an "attention sink" where the model parks attention it doesn't need.` : '';
    const level = layerSel === 'all' ? null : nearestLevel(layerSel + 1);
    st.scene.setAttention({
      level,
      items: ranked.slice(0, 10).sort((a, b) => a - b).map((p) => ({ pos: p, text: shown(ids[p]).trim() || '·', w: row[p] })),
    });
  }

  // 3D tower
  st.scene.showStep({
    input: shown(input), output: shown(s.chosen), lens: s.lens, show: shown, chosen: s.chosen,
    title: `step ${k + 1}${s.forced ? ' · forced by you' : ''}`,
  }, animate ? Math.max(0, Math.min(speedMs() * 0.85, 4000)) : 0);

  // story
  const answerSoFar = st.tok.decode(st.steps.slice(0, k).map((s) => s.chosen), { skipSpecial: true });
  const before = answerSoFar.replace(/\s+/g, ' ').slice(-40);
  $('story').innerHTML = narrate(s, k, {
    show: shown, before: before || 'the start of its answer', layers: st.info.layers, lensLayers: st.lensLayers,
    temperature: settings().temperature, endIds: st.endIds, attnLayer: layerSel, tokenAt: (p) => shown(ids[p]),
  });
}

function nearestLevel(layer) {
  let best = 0;
  st.lensLayers.forEach((l, i) => { if (Math.abs(l - layer) < Math.abs(st.lensLayers[best] - layer)) best = i; });
  return best;
}

function renderAnswer() {
  const box = $('answer');
  if (!st.question) return;
  const chips = [];
  for (let i = 0; i <= Math.min(st.seen, st.steps.length - 1); i++) {
    const s = st.steps[i];
    const end = isEnd(s.chosen);
    const conf = s.candidates ? (s.candidates.find((c) => c.id === s.chosen) || { raw: 0 }).raw : 1;
    const cls = ['tokchip', i === st.view ? 'current' : '', i > st.view ? 'pending' : '', s.forced ? 'forced' : '', end ? 'end' : ''].join(' ');
    const text = end ? '⏹ end' : escapeHtml(st.tok.decode([s.chosen]));
    const bg = `rgba(255, 150, 60, ${(0.55 * (1 - conf)).toFixed(2)})`;
    chips.push(`<span class="${cls}" data-k="${i}" style="background:${bg}" title="step ${i + 1} · ${pct(conf)} confident${s.forced ? ' · forced' : ''}">${text}</span>`);
  }
  const waiting = st.waiting && st.seen === st.steps.length - 1 ? '<span class="muted"> …</span>' : '';
  box.innerHTML = `<span class="q">Q: ${escapeHtml(st.question)}</span><br>${chips.join('')}${waiting}`;
  box.querySelectorAll('.tokchip').forEach((c) => c.addEventListener('click', () => { pause(); show(Number(c.dataset.k), false); }));
  const cur = box.querySelector('.current');
  if (cur) cur.scrollIntoView({ block: 'nearest' });
}

init();
