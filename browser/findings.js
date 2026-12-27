// From the networks' output to the findings, by the rules of thirtytwo/detectors.py, core/teeth.py and pipeline.py.

function iou(a, b) {
  const w = Math.min(a[2], b[2]) - Math.max(a[0], b[0]);
  const h = Math.min(a[3], b[3]) - Math.max(a[1], b[1]);
  if (w <= 0 || h <= 0) return 0;
  return (w * h) / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h);
}

// Non-maximum suppression. The network gives n columns: centre x, centre y, width, height, one score per class.
// perClass: every class above conf counts, and only boxes of one class compete; else the best class of each column.
export function detections(raw, n, rows, { conf, iou: limit, max_det: most, perClass }) {
  const found = [];
  for (let i = 0; i < n; i++) {
    let best = -1;
    for (let c = 0; c < rows - 4; c++) {
      const score = raw[(4 + c) * n + i];
      if (perClass) {
        if (score > conf) found.push({ i, cls: c, score });
      } else if (best < 0 || score > raw[(4 + best) * n + i]) {
        best = c;
      }
    }
    if (!perClass && raw[(4 + best) * n + i] > conf) found.push({ i, cls: best, score: raw[(4 + best) * n + i] });
  }
  found.sort((a, b) => b.score - a.score);
  const kept = [];
  for (const f of found) {
    const [x, y, w, h] = [raw[f.i], raw[n + f.i], raw[2 * n + f.i] / 2, raw[3 * n + f.i] / 2];
    f.box = [x - w, y - h, x + w, y + h];
    if (!kept.some((k) => (!perClass || k.cls === f.cls) && iou(k.box, f.box) > limit)) kept.push(f);
    if (kept.length === most) break;
  }
  return kept;
}

// from the framed network input back to the picture that was framed
export function unframe(box, framed, inner, picture) {
  const x = (v) => Math.min(picture.width, Math.max(0, (v - framed.left) / (inner.width / picture.width)));
  const y = (v) => Math.min(picture.height, Math.max(0, (v - framed.top) / (inner.height / picture.height)));
  return [x(box[0]), y(box[1]), x(box[2]), y(box[3])];
}

// one box per tooth number, the most confident one; class 0 is tooth 11, class 31 is tooth 48
export function teethFrom(found) {
  const teeth = new Map();
  for (const f of found) {
    const fdi = 10 * (Math.floor(f.cls / 8) + 1) + (f.cls % 8) + 1;
    if (!teeth.has(fdi)) teeth.set(fdi, { fdi, box: f.box, score: f.score });
  }
  return [...teeth.values()];
}

// The tooth a finding sits on: the one it overlaps most (IoU of 0.3 or more), else the nearest one if they overlap a
// little (0.1 or more), else none.
export function toothOf(box, teeth) {
  if (!teeth.length) return null;
  const overlap = teeth.map((t) => iou(box, t.box));
  let j = overlap.indexOf(Math.max(...overlap));
  if (overlap[j] < 0.3) {
    const away = teeth.map((t) => ((t.box[0] + t.box[2] - box[0] - box[2]) / 2) ** 2
      + ((t.box[1] + t.box[3] - box[1] - box[3]) / 2) ** 2);
    j = away.indexOf(Math.min(...away));
  }
  return overlap[j] >= 0.1 ? teeth[j].fdi : null;
}

export function panoramicWarning(width, height, teeth, { aspect_range: [low, high], min_teeth: few }) {
  if (width / height < low || width / height > high) {
    return 'This does not look like a panoramic X-ray. Panoramic X-rays are about twice as wide as they are tall, '
      + 'and this image is not.';
  }
  if (teeth && teeth.length < few) {
    return `Only ${teeth.length} teeth were found, so this may not be a panoramic X-ray. The system expects a full `
      + 'panoramic X-ray of the jaws.';
  }
  return null;
}
