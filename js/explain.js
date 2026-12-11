// Builds the step-by-step walkthrough from the *actual* numbers flowing through
// the network for the current input. Every sentence is computed: nothing here
// is canned text about "a digit" in general.
//
// A step is { title, focus, highlight, html, visuals }
//   focus      layer index to zoom to in 3D (null = whole network)
//   highlight  index of a cell in that layer whose wiring should be drawn (CNN)
//   visuals    small charts drawn by tour.js: {type:'img'|'bars', ...}

const fmt = (v) => Math.round(v).toLocaleString('en-US');
const n = (v) => `<b class="num">${v}</b>`;
const pctOf = (a, b) => (b ? Math.round((100 * a) / b) : 0);
const fx = (v, d = 2) => Number(v).toFixed(d);
const P = (p) => (p >= 0.995 ? '>99' : p < 0.001 ? '<0.1' : (p * 100).toFixed(p < 0.1 ? 1 : 0)) + '%';

function argsortDesc(a) {
  return Array.from(a.keys()).sort((i, j) => a[j] - a[i]);
}
function maxIndex(a) {
  let b = 0;
  for (let i = 1; i < a.length; i++) if (a[i] > a[b]) b = i;
  return b;
}
function countAbove(a, t = 0) {
  let c = 0;
  for (const v of a) if (v > t) c++;
  return c;
}
function sum(a) {
  let s = 0;
  for (const v of a) s += v;
  return s;
}

/** Where on the 28×28 input a point lies, in words (the digit occupies roughly 4..24). */
function region(y, x) {
  const v = y < 10.7 ? 'top' : y > 17.3 ? 'bottom' : 'middle';
  const h = x < 10.7 ? 'left' : x > 17.3 ? 'right' : 'center';
  let r;
  if (v === 'middle' && h === 'center') r = 'center';
  else if (v === 'middle') r = `${h} side`;
  else if (h === 'center') r = v;
  else r = `${v === 'top' ? 'upper' : 'lower'}-${h} part`;
  return `the ${r} of your digit`;
}

// classic look-alike pairs and what tells them apart
const CONFUSIONS = {
  '1-7': 'the little flag at the top of a 7',
  '4-9': 'whether the top of the 4 is closed into a loop',
  '3-5': 'which way the top stroke goes',
  '3-8': 'whether the left side is closed',
  '5-6': 'whether the bottom loop is closed',
  '7-9': 'whether there is a loop at the top',
  '2-7': 'the flat stroke along the bottom of a 2',
  '0-6': 'whether the top is open',
  '8-9': 'whether the bottom loop is closed',
  '5-8': 'whether the loops are closed',
  '2-3': 'the bottom: flat for a 2, curved for a 3',
  '1-4': 'the crossbar of the 4',
  '0-8': 'the pinch in the middle of an 8',
  '6-8': 'whether the top loop is closed',
};
const confusionNote = (a, b) => CONFUSIONS[[a, b].sort().join('-')];

// ------------------------------------------------------------------ filter shapes
const KT = (() => {
  const mk = (fn) => {
    const t = [];
    for (let y = -2; y <= 2; y++) for (let x = -2; x <= 2; x++) t.push(fn(x, y));
    const m = t.reduce((a, b) => a + b) / t.length;
    const c = t.map((v) => v - m);
    const nrm = Math.hypot(...c);
    return c.map((v) => v / nrm);
  };
  return [
    { t: mk((x) => x), pos: 'the left edge of vertical strokes', neg: 'the right edge of vertical strokes', short: 'vertical edge' },
    { t: mk((x, y) => y), pos: 'the top edge of horizontal strokes', neg: 'the bottom edge of horizontal strokes', short: 'horizontal edge' },
    { t: mk((x, y) => x + y), pos: 'diagonal ( / ) edges', neg: 'diagonal ( / ) edges', short: 'diagonal edge' },
    { t: mk((x, y) => x - y), pos: 'diagonal ( \\ ) edges', neg: 'diagonal ( \\ ) edges', short: 'diagonal edge' },
    { t: mk((x) => (Math.abs(x) < 1 ? 1 : 0)), pos: 'vertical strokes', neg: 'the space beside vertical strokes', short: 'vertical stroke' },
    { t: mk((x, y) => (Math.abs(y) < 1 ? 1 : 0)), pos: 'horizontal strokes', neg: 'the space above and below horizontal strokes', short: 'horizontal stroke' },
    { t: mk((x, y) => (Math.abs(x - y) < 1 ? 1 : 0)), pos: 'diagonal ( \\ ) strokes', neg: 'the space beside ( \\ ) strokes', short: 'diagonal stroke' },
    { t: mk((x, y) => (Math.abs(x + y) < 1 ? 1 : 0)), pos: 'diagonal ( / ) strokes', neg: 'the space beside ( / ) strokes', short: 'diagonal stroke' },
    { t: mk((x, y) => (x * x + y * y <= 2 ? 1 : 0)), pos: 'thick spots and stroke centres', neg: 'outlines around strokes', short: 'spot' },
  ];
})();

/** Name what a 5×5 conv-1 filter responds to, by matching it against simple templates. */
export function describeFilter(cnn, f) {
  const l = cnn.layers[0], F = l.filters, K = cnn.K;
  const w = Array.from({ length: K * K }, (_, p) => l.W[p * F + f]);
  const m = w.reduce((a, b) => a + b) / w.length;
  const c = w.map((v) => v - m);
  const sd = Math.hypot(...c) / Math.sqrt(w.length);
  if (m > 0.8 * sd) return { text: 'ink in general (it is mostly positive, so any stroke excites it)', short: 'ink detector' };
  if (m < -0.8 * sd) return { text: 'empty space (it is mostly negative)', short: 'background detector' };
  const nrm = Math.hypot(...c) || 1;
  let best = null, bestCos = 0;
  for (const tpl of KT) {
    let d = 0;
    for (let i = 0; i < c.length; i++) d += (c[i] / nrm) * tpl.t[i];
    if (Math.abs(d) > Math.abs(bestCos)) { bestCos = d; best = tpl; }
  }
  if (Math.abs(bestCos) < 0.4) return { text: 'a mixed texture rather than one simple shape', short: 'mixed pattern' };
  return { text: bestCos > 0 ? best.pos : best.neg, short: best.short };
}

// ------------------------------------------------------------------ shared steps
function inputStep(ctx, total) {
  const { input, meta, mode } = ctx;
  const ink = countAbove(input, 0.2);
  let how;
  if (meta && meta.source === 'sample') {
    how = `This is a real handwritten ${n(meta.label)} from the MNIST test set, which the network never saw while training. It is already a 28×28 grayscale image, so no preprocessing is needed.`;
  } else if (meta) {
    const cells = (v) => fx(v / (meta.padW / 28), 0);
    const big = Math.max(meta.bw, meta.bh);
    const size = big < 110 ? ` You drew small, so it was <i>enlarged</i> ${n(fx(meta.scale * (meta.padW / 28), 1) + '×')}, which also makes thin strokes thicker.`
      : big > 250 ? ' You drew big, so it was shrunk a lot. Fine detail can get lost when that happens.' : '';
    const shift = Math.hypot(meta.dx, meta.dy);
    how = `Your drawing spanned about ${n(cells(meta.bw) + '×' + cells(meta.bh))} grid squares. It was cropped, scaled to fit a 20×20 box and shifted ${n(fx(shift, 1) + ' px')} so its centre of mass lands in the middle of a 28×28 grid. That is exactly how the MNIST training digits were prepared.${size}`;
  } else {
    how = '';
  }
  const shape = mode === 'cnn'
    ? 'The convolutional network keeps the 28×28 grid shape, so its first layers know which pixels are neighbours.'
    : 'From here on, the dense network sees only a flat list of 784 numbers. It has no built-in idea that pixel 30 sits right below pixel 2.';
  return {
    title: 'Your drawing becomes numbers',
    focus: 0,
    html: `<p>${how}</p><p>${n(ink)} of the 784 pixels contain ink (${n(pctOf(ink, 784) + '%')}). Each pixel becomes a number from 0 (empty) to 1 (full ink). ${shape}</p>`,
    visuals: [{ type: 'img', w: 28, h: 28, data: input, caption: 'network input · 28×28' }],
  };
}

/** Output step: logits → softmax, and which neurons pushed for the winner vs. the runner-up. */
function outputStep(ctx, hidden, layer, hiddenName) {
  const { logits, probs } = ctx.result;
  const order = argsortDesc(probs);
  const [a, b] = order;
  const contrib = (d) => Array.from(hidden, (h, j) => h * layer.W[j * layer.outputs + d]);
  const ca = contrib(a), cb = contrib(b);
  const ja = maxIndex(ca), jb = maxIndex(cb);
  const gap = logits[a] - logits[b];
  return {
    title: 'Scores become probabilities',
    focus: ctx.mode === 'cnn' ? 6 : 3,
    highlight: a,
    html: `<p>Each of the 10 output neurons adds up its weighted inputs from the ${hiddenName} into a raw score (a <i>logit</i>). The top scores are ${n(a)} with ${n(fx(logits[a]))} and ${n(b)} with ${n(fx(logits[b]))}, a gap of ${n(fx(gap))}.</p>
      <p><b>Softmax</b> turns the scores into probabilities: e<sup>score</sup> divided by the sum over all ten. Because e<sup>x</sup> grows so fast, that gap becomes ${n(P(probs[a]))} vs ${n(P(probs[b]))}.</p>
      <p>The biggest single push toward ${n(a)} came from neuron #${ja} (+${fx(ca[ja])}). For ${n(b)}, it came from neuron #${jb} (+${fx(cb[jb])}).</p>`,
    visuals: [{ type: 'bars', values: logits, labels: true, signed: true, highlight: [a], second: [b], caption: 'raw scores (logits) for 0–9' }],
  };
}

function verdictStep(ctx) {
  const { probs } = ctx.result;
  const [a, b] = argsortDesc(probs);
  const pa = probs[a], pb = probs[b];
  let html = pa > 0.95 ? `<p>The network is <b>very confident</b> this is a ${n(a)} (${n(P(pa))}).</p>`
    : pa > 0.7 ? `<p>The network thinks this is a ${n(a)} (${n(P(pa))}), but ${n(b)} is still in the running (${n(P(pb))}).</p>`
      : `<p>The network is <b>unsure</b>: it is torn between ${n(a)} (${n(P(pa))}) and ${n(b)} (${n(P(pb))}).</p>`;
  const note = confusionNote(a, b);
  if (pb > 0.03 && note) html += `<p>${a} vs ${b} is a classic mix-up. The deciding detail is ${note}.</p>`;
  if (ctx.meta && ctx.meta.source === 'sample') {
    html += ctx.meta.label === a
      ? `<p>✓ Correct: the true label of this MNIST digit is ${n(ctx.meta.label)}.</p>`
      : `<p>✗ Wrong: the true label is ${n(ctx.meta.label)}. Even a ${ctx.mode === 'cnn' ? '99.2' : '98.7'}%-accurate model misses some.</p>`;
  }
  if (ctx.other) {
    const op = ctx.other.result.probs, oa = maxIndex(op);
    html += oa === a
      ? `<p>The ${ctx.other.name} agrees: ${n(oa)} at ${n(P(op[oa]))}.</p>`
      : `<p>Interesting: the ${ctx.other.name} disagrees and says ${n(oa)} (${n(P(op[oa]))}). Switch modes to compare.</p>`;
  }
  html += '<p class="tip">Try it: erase part of a stroke (right-click) or add a small mark, and watch which step changes.</p>';
  return {
    title: 'The verdict',
    focus: null,
    html,
    visuals: [{ type: 'bars', values: probs, labels: true, highlight: [a], second: [b], max: 1, caption: 'probability for each digit' }],
  };
}

// ------------------------------------------------------------------ dense network
function mlpSteps(ctx) {
  const net = ctx.net, [x, h1, h2] = ctx.result.activations;
  const L1 = net.layers[0], L2 = net.layers[1], L3 = net.layers[2];
  const steps = [inputStep(ctx)];

  // hidden layer 1
  const act1 = countAbove(h1), j = maxIndex(h1);
  let pos = 0, neg = 0;
  const wImg = new Float32Array(784);
  for (let i = 0; i < 784; i++) {
    const w = L1.W[i * L1.outputs + j];
    wImg[i] = w;
    if (w > 0) pos += x[i] * w; else neg += x[i] * w;
  }
  steps.push({
    title: 'Hidden layer 1 · pattern matching',
    focus: 1,
    html: `<p>Each of the 128 neurons multiplies every one of the 784 pixels by its own weight, adds them up, adds a bias, then applies <b>ReLU</b>, which turns negative results into 0. That is ${n(fmt(L1.W.length + L1.b.length))} parameters.</p>
      <p>For your drawing, ${n(act1)} of 128 neurons fired and ${n(128 - act1)} were silenced by ReLU.</p>
      <p>The strongest is neuron #${j} (${n(fx(h1[j]))}). Its weights act like a stencil: <span class="g">green</span> pixels reward ink and <span class="r">red</span> pixels punish it. Your strokes earned ${n('+' + fx(pos))} on green and lost ${n(fx(-neg))} on red, plus a bias of ${fx(L1.b[j])}.</p>`,
    visuals: [
      { type: 'img', w: 28, h: 28, data: wImg, diverging: true, overlay: x, caption: `neuron #${j}'s weights + your ink` },
      { type: 'bars', values: h1, highlight: [j], caption: 'all 128 activations' },
    ],
  });

  // hidden layer 2
  const act2 = countAbove(h2), ord2 = argsortDesc(h2), top5 = ord2.slice(0, 5);
  const share = pctOf(top5.reduce((s, i) => s + h2[i], 0), sum(h2));
  const k = ord2[0];
  const fav = maxIndex(Array.from({ length: 10 }, (_, d) => L3.W[k * 10 + d]));
  const pred = maxIndex(ctx.result.probs);
  steps.push({
    title: 'Hidden layer 2 · combining patterns',
    focus: 2,
    html: `<p>Layer 2 never looks at pixels. Its 64 neurons combine the 128 outputs of layer 1, so each one responds to a <i>combination</i> of the stencils from before.</p>
      <p>${n(act2)} of 64 fired. The top 5 carry ${n(share + '%')} of this layer's total activation. ${share > 55 ? 'A handful of neurons dominate the decision.' : 'The work is shared by a whole team of neurons rather than a few stars.'}</p>
      <p>The strongest, neuron #${k} (${n(fx(h2[k]))}), has its largest outgoing weight to output ${n(fav)}${fav === pred ? ', the digit that ends up winning.' : `, even though ${pred} ends up winning, so other neurons outvote it.`}</p>`,
    visuals: [{ type: 'bars', values: h2, highlight: top5, caption: 'all 64 activations (top 5 highlighted)' }],
  });

  steps.push(outputStep(ctx, h2, L3, 'second hidden layer'));
  steps.push(verdictStep(ctx));
  return steps;
}

// ------------------------------------------------------------------ convolutional network
function cnnSteps(ctx) {
  const net = ctx.net, S = net.shapes;
  const [x, c1, p1, c2, p2, d1] = ctx.result.activations;
  const steps = [inputStep(ctx)];
  const F1 = S[1].c, F2 = S[3].c;

  // conv 1
  const mapMax1 = Array.from({ length: F1 }, (_, f) => {
    let m = 0;
    for (let i = f; i < c1.length; i += F1) if (c1[i] > m) m = c1[i];
    return m;
  });
  const fBest = maxIndex(mapMax1);
  let iBest = fBest;
  for (let i = fBest; i < c1.length; i += F1) if (c1[i] > c1[iBest]) iBest = i;
  const by = Math.floor(iBest / F1 / S[1].w), bx = Math.floor(iBest / F1) % S[1].w;
  const quiet = mapMax1.map((m, f) => [m, f]).filter(([m]) => m < 0.15 * mapMax1[fBest]).map(([, f]) => f);
  const dBest = describeFilter(net, fBest);
  const kernel = Float32Array.from({ length: 25 }, (_, p) => net.layers[0].W[p * F1 + fBest]);
  const map1 = Float32Array.from({ length: 576 }, (_, p) => c1[p * F1 + fBest]);
  const quietText = quiet.length
    ? `Filter${quiet.length > 1 ? 's' : ''} ${quiet.map((f) => f + 1).join(', ')} barely reacted (they look for ${quiet.slice(0, 2).map((f) => describeFilter(net, f).text).join(' and ')}, which your drawing has little of).`
    : 'Every filter found at least something it likes in your drawing.';
  steps.push({
    title: 'Convolution 1 · finding edges',
    focus: 1,
    highlight: iBest,
    html: `<p>8 small <b>filters</b>, each a 5×5 grid of weights, slide across the image. At each of the 24×24 = 576 positions a filter multiplies the 25 pixels under it by its weights and adds them up. In effect it asks "does this patch look like me?". That gives 8 feature maps, ${n(fmt(c1.length))} numbers in all, from only ${n(208)} parameters.</p>
      <p>Filter ${n(fBest + 1)} looks for ${dBest.text}. It reacted most strongly (${n(fx(c1[iBest]))}) near ${region(by + 2.5, bx + 2.5)}. In 3D, the lines show the 5×5 patch that produced that value.</p>
      <p>${quietText}</p>`,
    visuals: [
      { type: 'img', w: 5, h: 5, data: kernel, diverging: true, caption: `filter ${fBest + 1} (5×5 weights)` },
      { type: 'arrow' },
      { type: 'img', w: 24, h: 24, data: map1, caption: `its feature map (24×24)` },
    ],
  });

  // pool 1
  const pool1 = Float32Array.from({ length: 144 }, (_, p) => p1[p * F1 + fBest]);
  const keep = pctOf(sum(p1), sum(c1));
  let ip1 = fBest;
  for (let i = fBest; i < p1.length; i += F1) if (p1[i] > p1[ip1]) ip1 = i;
  steps.push({
    title: 'Max pooling · keep the strongest',
    focus: 2,
    highlight: ip1,
    html: `<p>Each map is shrunk from 24×24 to 12×12 by keeping only the <b>largest</b> value in every 2×2 block. The ${n(fmt(c1.length))} numbers become ${n(fmt(p1.length))}, so 75% are thrown away.</p>
      <p>Yet for your drawing the survivors still hold ${n(keep + '%')} of the total signal, because the strongest responses always survive. Filter ${fBest + 1}'s peak of ${fx(mapMax1[fBest])} passes through unchanged.</p>
      <p>Pooling also adds some tolerance to small shifts: nudge a stroke by one pixel and it often lands in the same 2×2 block.</p>`,
    visuals: [
      { type: 'img', w: 24, h: 24, data: map1, caption: 'map before (24×24)' },
      { type: 'arrow' },
      { type: 'img', w: 12, h: 12, data: pool1, caption: 'after max pool (12×12)' },
    ],
  });

  // conv 2
  const i2 = maxIndex(c2);
  const f2 = i2 % F2, ox = Math.floor(i2 / F2) % S[3].w, oy = Math.floor(i2 / F2 / S[3].w);
  const activeMaps2 = Array.from({ length: F2 }, (_, f) => {
    for (let i = f; i < c2.length; i += F2) if (c2[i] > 0) return 1;
    return 0;
  }).reduce((a, b) => a + b, 0);
  // which conv-1 map feeds this cell the most
  const L = net.layers[2], K = net.K, C = S[2].c;
  const perCh = new Float32Array(C);
  for (let dy = 0; dy < K; dy++)
    for (let dx = 0; dx < K; dx++)
      for (let c = 0; c < C; c++)
        perCh[c] += p1[((oy + dy) * S[2].w + ox + dx) * C + c] * L.W[((dy * K + dx) * C + c) * F2 + f2];
  const cTop = maxIndex(perCh);
  const map2 = Float32Array.from({ length: 64 }, (_, p) => c2[p * F2 + f2]);
  steps.push({
    title: 'Convolution 2 · building parts',
    focus: 3,
    highlight: i2,
    html: `<p>16 new filters, each 5×5 <i>across all 8 maps</i> (200 weights), combine the simple edges from before into larger parts: corners, curves, line ends. Each cell here sees a ${n('14×14')} patch of your original drawing, half the image.</p>
      <p>${n(activeMaps2)} of 16 maps found their part somewhere. The strongest response is map ${n(f2 + 1)} (${n(fx(c2[i2]))}), looking at ${region(2 * oy + 7, 2 * ox + 7)} (outlined in the input on the left). Its biggest input came from conv-1 filter ${cTop + 1}, the ${describeFilter(net, cTop).short} detector.</p>`,
    visuals: [
      { type: 'img', w: 28, h: 28, data: x, rect: [2 * ox, 2 * oy, 14, 14], caption: 'the area it looks at' },
      { type: 'arrow' },
      { type: 'img', w: 8, h: 8, data: map2, caption: `map ${f2 + 1} (8×8)` },
    ],
  });

  // pool 2
  const nz = countAbove(p2);
  const mosaic = new Float32Array(19 * 19).fill(-1);
  for (let f = 0; f < F2; f++) {
    const gx = (f % 4) * 5, gy = Math.floor(f / 4) * 5;
    for (let y = 0; y < 4; y++) for (let xx = 0; xx < 4; xx++) mosaic[(gy + y) * 19 + gx + xx] = p2[(y * 4 + xx) * F2 + f];
  }
  steps.push({
    title: 'Max pooling again · a compact summary',
    focus: 4,
    highlight: maxIndex(p2),
    html: `<p>Another 2×2 max pool shrinks each map from 8×8 to 4×4. Your whole drawing, 784 pixels, is now summarised by just ${n(256)} numbers (16 maps × 4×4). ${n(nz)} of them are non-zero.</p>
      <p>Each number roughly answers "is feature <i>X</i> present in this part of the digit, and how strongly?". The precise pixel positions are gone, but which parts appear, and roughly where, is kept.</p>`,
    visuals: [{ type: 'img', w: 19, h: 19, data: mosaic, caption: 'all 16 pooled maps (4×4 each)' }],
  });

  // dense
  const D = net.layers[4], O = net.layers[5];
  const actD = countAbove(d1), jd = maxIndex(d1);
  const favD = maxIndex(Array.from({ length: 10 }, (_, d) => O.W[jd * 10 + d]));
  const perMap = new Float32Array(F2);
  for (let i = 0; i < p2.length; i++) perMap[i % F2] += p2[i] * D.W[i * D.outputs + jd];
  const mTop = maxIndex(perMap);
  const pred = maxIndex(ctx.result.probs);
  steps.push({
    title: 'Dense layer · voting on features',
    focus: 5,
    highlight: jd,
    html: `<p>The 256 numbers are <b>flattened</b> into one list and fed into 64 fully connected neurons (${n(fmt(D.W.length))} weights). From here on, it is no longer about where something is. These neurons weigh up <i>which combination</i> of parts is present.</p>
      <p>${n(actD)} of 64 fired. The strongest, #${jd} (${n(fx(d1[jd]))}), gets most of its input from pooled map ${mTop + 1}. Its largest outgoing weight goes to ${n(favD)}${favD === pred ? ', the eventual winner.' : `, but ${pred} ends up winning.`}</p>`,
    visuals: [{ type: 'bars', values: d1, highlight: [jd], caption: 'all 64 activations' }],
  });

  steps.push(outputStep(ctx, d1, O, 'dense layer'));
  steps.push(verdictStep(ctx));
  return steps;
}

/**
 * @param {object} ctx { mode, net, input, meta, result, other?: {name, result} }
 * @returns {Array} steps; a single "draw something" step when there is no input
 */
export function buildSteps(ctx) {
  if (!ctx.input || !ctx.result) {
    return [{
      title: 'Draw a digit to begin',
      focus: null,
      empty: true,
      html: `<p>Draw a digit on the pad, or load a real MNIST sample, and I'll walk you through what ${ctx.mode === 'cnn' ? 'each layer of the convolutional network' : 'each layer of the dense network'} does with <i>your</i> input, step by step.</p>`,
      visuals: [],
    }];
  }
  return ctx.mode === 'cnn' ? cnnSteps(ctx) : mlpSteps(ctx);
}
