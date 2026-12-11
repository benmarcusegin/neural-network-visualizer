// Turns a free-hand drawing into an MNIST-style 28x28 input:
// crop to the ink, scale the longer side to 20px, then centre by mass in a 28x28 field.

/** What the last call to canvasToInput did, for the step-by-step explanation. */
export let lastPreprocess = null;

const work = document.createElement('canvas');
const scaled = document.createElement('canvas');
scaled.width = scaled.height = 28;

/**
 * @param {HTMLCanvasElement} pad  white strokes on a transparent/black canvas
 * @returns {Float32Array|null}    784 values in [0,1], or null if nothing is drawn
 */
export function canvasToInput(pad) {
  const w = pad.width, h = pad.height;
  const src = pad.getContext('2d', { willReadFrequently: true }).getImageData(0, 0, w, h).data;

  // 1. bounding box of the ink (alpha channel holds the stroke)
  let minX = w, minY = h, maxX = -1, maxY = -1;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      if (src[(y * w + x) * 4 + 3] > 20) {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }
  if (maxX < 0) { lastPreprocess = null; return null; }

  const bw = maxX - minX + 1, bh = maxY - minY + 1;
  const scale = 20 / Math.max(bw, bh);
  const tw = Math.max(1, bw * scale), th = Math.max(1, bh * scale);

  // 2. downscale in steps (halving) for a smooth anti-aliased result
  let cur = pad, cx = minX, cy = minY, cw = bw, ch = bh;
  while (cw / 2 > tw * 1.5 && ch / 2 > th * 1.5) {
    work.width = Math.ceil(cw / 2);
    work.height = Math.ceil(ch / 2);
    const g = work.getContext('2d');
    g.imageSmoothingQuality = 'high';
    g.drawImage(cur, cx, cy, cw, ch, 0, 0, work.width, work.height);
    // copy to a fresh canvas so the next iteration can read from it
    const next = document.createElement('canvas');
    next.width = work.width; next.height = work.height;
    next.getContext('2d').drawImage(work, 0, 0);
    cur = next; cx = 0; cy = 0; cw = next.width; ch = next.height;
  }

  // 3. place the 20px box in the middle of a 28x28 field
  const g = scaled.getContext('2d', { willReadFrequently: true });
  g.clearRect(0, 0, 28, 28);
  g.imageSmoothingQuality = 'high';
  g.drawImage(cur, cx, cy, cw, ch, (28 - tw) / 2, (28 - th) / 2, tw, th);
  let px = readAlpha(g);

  // 4. shift so the centre of mass sits at the centre (as MNIST does)
  let m = 0, mx = 0, my = 0;
  for (let y = 0; y < 28; y++) {
    for (let x = 0; x < 28; x++) {
      const v = px[y * 28 + x];
      m += v; mx += v * (x + 0.5); my += v * (y + 0.5);
    }
  }
  let dx = 0, dy = 0;
  if (m > 0) {
    dx = 14 - mx / m; dy = 14 - my / m;
    px = shift(px, dx, dy);
  }
  lastPreprocess = { source: 'drawing', padW: w, bw, bh, scale, dx, dy };

  // 5. normalise so the strongest stroke is 1.0
  let max = 0;
  for (const v of px) if (v > max) max = v;
  if (max > 0) for (let i = 0; i < 784; i++) px[i] = Math.min(1, px[i] / max);
  return px;
}

function readAlpha(g) {
  const d = g.getImageData(0, 0, 28, 28).data;
  const out = new Float32Array(784);
  for (let i = 0; i < 784; i++) out[i] = d[i * 4 + 3] / 255;
  return out;
}

// bilinear sub-pixel shift
function shift(px, dx, dy) {
  const out = new Float32Array(784);
  for (let y = 0; y < 28; y++) {
    for (let x = 0; x < 28; x++) {
      const sx = x - dx, sy = y - dy;
      const x0 = Math.floor(sx), y0 = Math.floor(sy);
      const fx = sx - x0, fy = sy - y0;
      out[y * 28 + x] =
        at(px, x0, y0) * (1 - fx) * (1 - fy) +
        at(px, x0 + 1, y0) * fx * (1 - fy) +
        at(px, x0, y0 + 1) * (1 - fx) * fy +
        at(px, x0 + 1, y0 + 1) * fx * fy;
    }
  }
  return out;
}
function at(px, x, y) {
  return x < 0 || y < 0 || x > 27 || y > 27 ? 0 : px[y * 28 + x];
}

/** Paint 784 values onto a small canvas (used for the "what the network sees" preview). */
export function drawInputPreview(canvas, input) {
  const g = canvas.getContext('2d');
  const img = g.createImageData(28, 28);
  for (let i = 0; i < 784; i++) {
    const v = input ? input[i] : 0;
    img.data[i * 4] = 5 + v * 250;
    img.data[i * 4 + 1] = 8 + v * 247;
    img.data[i * 4 + 2] = 22 + v * 233;
    img.data[i * 4 + 3] = 255;
  }
  g.putImageData(img, 0, 0);
}
