// Plain-English explanation of one generation step, computed from that step's numbers.
const q = (t) => `<b class="tok">${escapeHtml(t)}</b>`;
const n = (v) => `<b class="num">${v}</b>`;
const pct = (p) => (p >= 0.995 ? '>99%' : p < 0.001 ? '<0.1%' : `${(p * 100).toFixed(p < 0.1 ? 1 : 0)}%`);

export function escapeHtml(s) {
  return String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
}

/**
 * @param {object} s     the step (from the worker)
 * @param {number} k     step index
 * @param {object} ctx   { show(id), before: string, layers: number, lensLayers: number[], temperature, endIds: Set,
 *                         attnLayer: 'all'|number, tokenAt(pos): string }
 */
export function narrate(s, k, ctx) {
  const parts = [];
  const chosen = ctx.show(s.chosen);
  parts.push(k === 0
    ? `<p><b>Step 1:</b> choosing the first token of the answer.</p>`
    : `<p><b>Step ${k + 1}:</b> choosing what comes after “…${escapeHtml(ctx.before)}”.</p>`);

  // ---- how the guess formed through the layers (logit lens)
  if (s.lens) {
    const lens = s.lens;
    const seq = [];
    for (const l of lens) {
      const t = ctx.show(l.top[0].id);
      if (seq[seq.length - 1] !== t) seq.push(t);
    }
    let lock = -1;
    for (let i = lens.length - 1; i >= 0; i--) {
      if (lens[i].chosenRank === 0) lock = i; else break;
    }
    const firstTop5 = lens.findIndex((l) => l.chosenRank < 5);
    const journey = seq.length > 1
      ? `Layer by layer, its best guess went ${seq.slice(0, 5).map(q).join(' → ')}${seq.length > 5 ? ' → …' : ''}.`
      : `Its best guess was ${q(seq[0])} at every checkpoint.`;
    let verdict;
    if (lock === -1) {
      verdict = `${q(chosen)} was never the model's own top guess at the final layer, so it came from sampling or from you.`;
    } else if (lock === 0) {
      verdict = `${q(chosen)} led from the very first layer: an easy, almost automatic token.`;
    } else {
      const L = lens[lock].layer, depth = L / ctx.layers;
      const where = depth < 0.35 ? 'early, so this was an easy call' : depth > 0.7 ? 'only in the deepest layers, so this was a harder decision' : 'in the middle of the network';
      verdict = `${q(chosen)} took the lead at layer ${n(L)} and kept it: decided ${where}.`;
      if (firstTop5 >= 0 && firstTop5 < lock) verdict += ` It first appeared among the top 5 at layer ${lens[firstTop5].layer}.`;
    }
    parts.push(`<p>${journey} ${verdict}</p>`);
  }

  // ---- final probabilities
  if (s.candidates) {
    const sorted = s.candidates.slice().sort((a, b) => b.raw - a.raw);
    const me = sorted.find((c) => c.id === s.chosen);
    const other = sorted.find((c) => c.id !== s.chosen);
    let line = `At the output, ${q(chosen)} gets ${n(pct(me ? me.raw : 0))}`;
    if (other) line += `; the runner-up ${q(ctx.show(other.id))} gets ${pct(other.raw)}`;
    line += '.';
    if (s.entropy < 0.5) line += ' The model is very sure here.';
    else if (s.entropy > 3) line += ` Many continuations look plausible (uncertainty ${s.entropy.toFixed(1)} bits).`;
    parts.push(`<p>${line}</p>`);
  }

  // ---- attention
  if (s.attn) {
    const w = attentionRow(s, ctx.attnLayer, ctx.layers);
    const ranked = Array.from(w.keys()).filter((p) => p > 0).sort((a, b) => w[b] - w[a]).slice(0, 2);
    const where = ctx.attnLayer === 'all' ? 'Averaged over all layers' : `In layer ${ctx.attnLayer}`;
    let line = `${where}, it looked most at ${ranked.map((p) => `${q(ctx.tokenAt(p))} (${pct(w[p])})`).join(' and ')}.`;
    if (w[0] > 0.3) line += ` The very first token soaks up ${pct(w[0])} of the attention. Models use it as a "resting spot" when nothing else is relevant (an <i>attention sink</i>).`;
    parts.push(`<p>${line}</p>`);
  }

  // ---- how the token was picked
  let pick;
  if (s.forced) pick = `You forced ${q(chosen)}. Everything after this point follows from your choice.`;
  else if (ctx.temperature <= 0.01) pick = 'Temperature is 0, so it always takes the top candidate.';
  else if (s.sampled === top(s)) pick = `Sampling at temperature ${ctx.temperature} landed on the top candidate.`;
  else pick = `Sampling at temperature ${ctx.temperature} picked the #${rankOf(s, s.chosen) + 1} candidate instead of the top one. That small dose of randomness is what makes answers vary.`;
  parts.push(`<p class="pick">${pick}</p>`);
  if (ctx.endIds.has(s.chosen)) parts.push('<p><b>The model chose to stop.</b> This special token marks the end of its answer.</p>');
  return parts.join('');
}

/** Attention from the current position to every earlier one, for one layer or averaged over all. */
export function attentionRow(s, layer, L) {
  const n = s.positions;
  const out = new Float32Array(n);
  if (layer === 'all') {
    for (let l = 0; l < L; l++) for (let t = 0; t < n; t++) out[t] += s.attn[l * n + t] / L;
  } else {
    out.set(s.attn.subarray(layer * n, (layer + 1) * n));
  }
  return out;
}

const top = (s) => s.candidates.reduce((a, b) => (b.raw > a.raw ? b : a)).id;
const rankOf = (s, id) => s.candidates.slice().sort((a, b) => b.raw - a.raw).findIndex((c) => c.id === id);
