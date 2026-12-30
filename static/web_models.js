// FitNaap's own trained models, running in the browser.
// Same steps as ai/silhouette.py and ai/predict.py. The numbers come from models/web_models.json,
// which export_web_models.py creates from the trained Python models.

let M = null;

export async function loadModels(url) {
  if (M) return;
  const res = await fetch(url);
  if (!res.ok) throw new Error('Could not load the trained models');
  M = await res.json();
}

// Keep only the biggest connected piece of the outline (removes small stray spots)
function largestPiece(mask) {
  const { data, w, h } = mask, label = new Int32Array(w * h), stack = new Int32Array(w * h);
  let best = 0, bestSize = 0, count = 0;
  for (let start = 0; start < w * h; start++) {
    if (label[start] || !(data[start] > 0.5)) continue;
    let top = 0, size = 0;
    label[start] = ++count; stack[top++] = start;
    while (top) {
      const p = stack[--top], x = p % w, y = (p - x) / w;
      size++;
      for (let yy = Math.max(0, y - 1); yy <= Math.min(h - 1, y + 1); yy++)
        for (let xx = Math.max(0, x - 1); xx <= Math.min(w - 1, x + 1); xx++) {
          const q = yy * w + xx;
          if (!label[q] && data[q] > 0.5) { label[q] = count; stack[top++] = q; }
        }
    }
    if (size > bestSize) { bestSize = size; best = count; }
  }
  return best ? { label, best } : null;
}

// Body width in cm at several heights (0 = top of the head, 1 = feet)
function widths(mask, heightCm) {
  const piece = largestPiece(mask);
  if (!piece) return null;
  const { w, h } = mask, on = (x, y) => piece.label[y * w + x] === piece.best;
  let top = -1, bottom = -1;
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) if (on(x, y)) { if (top < 0) top = y; bottom = y; break; }
  const heightPx = bottom - top + 1;
  if (heightPx < 100) return null;
  return M.levels.map(level => {
    const y = Math.floor(top + level * (heightPx - 1));
    let widest = 0, run = 0;
    for (let x = 0; x < w; x++) { run = on(x, y) ? run + 1 : 0; widest = Math.max(widest, run); }
    return widest * heightCm / heightPx;   // the widest piece on a row is the torso, not the arms
  });
}

const linear = (model, x) => model.weights.map((row, t) => row.reduce((sum, w, i) => sum + w * x[i], model.intercept[t]));
const round1 = v => Math.round(v * 10) / 10;

// Ridge regression (BodyM). Falls back to height + weight + gender if the outline looks wrong.
export function estimate(frontMask, sideMask, heightCm, weightKg, isMale) {
  const basic = [heightCm, weightKg, isMale ? 1 : 0];
  let answer = linear(M.without_outlines, basic), usedPhotos = false;
  const front = widths(frontMask, heightCm), side = widths(sideMask, heightCm);
  if (front && side) {
    const better = linear(M.with_outlines, [...basic, ...front, ...side]);
    if (better.every((v, i) => Math.abs(v - answer[i]) <= M.max_gap[i])) { answer = better; usedPhotos = true; }
  }
  const out = { usedPhotos };
  M.targets.forEach((name, i) => { out[name] = round1(answer[i]); });
  return out;
}

// Random forest (ANSUR II): the average answer of all trees. No photos.
export function firstModel(heightCm, weightKg, isMale) {
  const x = [heightCm, weightKg, isMale ? 1 : 0], sum = [0, 0, 0];
  for (const tree of M.forest) {
    let node = tree[0];
    while (node.length === 4) node = tree[x[node[0]] <= node[1] ? node[2] : node[3]];
    node.forEach((v, i) => { sum[i] += v; });
  }
  const [chest, waist, hips] = sum.map(v => round1(v / M.forest.length));
  return { chest, waist, hips };
}

// The sizes shown to the user: our trained model, and the camera for length only
export function finalSizes(camera, model) {
  const c = M.darzi_correction;
  return { shoulder: round1(model.shoulder * c.shoulder), sleeve: round1(model.sleeve * c.sleeve),
           length: camera.length, chest: model.chest, waist: model.waist, hips: model.hips };
}
