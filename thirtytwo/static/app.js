// Thirty Two: upload, call /api/predict, draw the findings. No libraries.
'use strict';

const CLASSES = [
  { key: 'caries', name: 'Caries', code: 'C', colour: '#E69F00' },
  { key: 'deep_caries', name: 'Deep caries', code: 'DC', colour: '#CC79A7' },
  { key: 'periapical_lesion', name: 'Periapical lesion', code: 'PL', colour: '#56B4E9' },
  { key: 'impacted', name: 'Impacted tooth', code: 'IT', colour: '#F0E442' },
];
const BY_KEY = Object.fromEntries(CLASSES.map((c) => [c.key, c]));
const $ = (id) => document.getElementById(id);

const S = {
  file: null, name: '', url: null, results: {}, measured: {}, mode: 'quick', expected: { full: 10, quick: 1 },
  shown: Object.fromEntries(CLASSES.map((c) => [c.key, true])), factor: 1, allTeeth: false,
  hover: null, selected: null, open: null, focus: null, view: { k: 1, x: 0, y: 0, fit: 1 }, busy: false,
};

// ------------------------------------------------------------------ helpers
function show(el, on) { el.hidden = !on; }
function plural(n, one, many) { return `${n} ${n === 1 ? one : many}`; }
function seconds(s) { return s < 10 ? `${s.toFixed(1)} s` : `${Math.round(s)} s`; }   // a measured time
function about(s) { return `about ${Math.max(1, Math.round(s))} s`; }                      // an expected time
function current() { return S.results[S.mode]; }
function message(text) { $('message').textContent = text || ''; show($('message'), !!text); }

function visible() {
  const r = current();
  if (!r) return [];
  const thr = r.thresholds || {};
  return r.findings.filter((f) => S.shown[f.class] && f.score >= (thr[f.class] ?? 0.3) * S.factor);
}

// ------------------------------------------------------------------ the board of close-ups
function start(on) {                                // choosing an X-ray, or looking at one
  show($('intro'), on);
  show($('back'), !on);
}

function waitFor(text) {                            // progress without a known length
  message('');
  start(false);
  show($('back'), false);                             // nothing to go back from yet
  show($('results'), false); show($('warning'), false);
  $('progress-text').textContent = text;
  $('progress-fill').style.transition = 'none';
  $('progress-fill').style.width = '15%';
  show($('progress'), true);
  window.scrollTo(0, 0);
}

async function openSample(sample, finding) {
  if (S.busy) return;
  const name = `DENTEX ${sample}.png`;
  if (S.name === name && current() && !$('results').hidden) {      // already open: only move to the finding
    window.scrollTo(0, 0);
    select(finding);
    if (location.hash.startsWith('#val_')) history.back();          // the link to it was one step more
    return;
  }
  S.busy = true;
  waitFor('Opening the X-ray.');
  try {
    const blob = await (await fetch(`samples/${sample}.png`)).blob();
    if (location.hash.startsWith('#val_')) history.replaceState(null, '', location.pathname);     // came from a link to it
    S.busy = false;
    useFile(new File([blob], name, { type: 'image/png' }), name, finding);
  } catch (e) {
    S.busy = false;
    show($('progress'), false);
    start(true);
    message('The X-ray could not be loaded. Try again in a moment.');
  }
}

function pin(p) {
  const c = BY_KEY[p.class];
  const b = document.createElement('button');
  b.type = 'button';
  b.className = 'pin';
  b.dataset.kind = p.class;
  const picture = document.createElement('span');
  picture.className = 'picture';
  const img = new Image(p.width, p.height);
  img.src = `pins/${p.file}`;
  img.alt = '';
  img.decoding = 'async';
  const box = document.createElement('span');
  box.className = 'box';
  box.style.borderColor = c.colour;
  ['left', 'top', 'width', 'height'].forEach((side, i) => { box.style[side] = `${p.box[i]}%`; });
  picture.append(img, box);
  const name = document.createElement('strong');
  name.append(swatch(c.colour), c.name);
  const tooth = document.createElement('span');
  tooth.className = 'tooth';
  tooth.textContent = `Tooth ${p.tooth}`;
  b.append(picture, name, tooth);
  b.addEventListener('click', () => openSample(p.sample, p.id));
  return b;
}

async function board() {
  if (!$('board')) return;                          // the website has a page for them
  try {
    const pins = await (await fetch('pins/pins.json')).json();
    $('board').append(...pins.map(pin));
  } catch (e) { /* adding an X-ray still works */ }
}

document.querySelectorAll('.chip').forEach((chip) => chip.addEventListener('click', () => {
  document.querySelectorAll('.chip').forEach((c) => c.setAttribute('aria-pressed', String(c === chip)));
  document.querySelectorAll('.pin').forEach((p) => show(p, !chip.dataset.kind || p.dataset.kind === chip.dataset.kind));
}));

// ------------------------------------------------------------------ upload
async function health() {
  try {
    const h = await (await fetch('api/health')).json();
    if (h.expected_s) S.expected = h.expected_s;
    if (!S.file && (h.default_mode === 'full' || h.default_mode === 'quick')) S.mode = h.default_mode;
  } catch (e) { /* the page still works; predict will report the problem */ }
  document.querySelectorAll('input[name="mode"]').forEach((i) => { i.checked = i.value === S.mode; });
  modeLabels();
}

function useFile(file, name, finding = null) {
  if (S.busy) return;
  message('');
  if (file.size > 20 * 1024 * 1024) { message('The file is larger than 20 MB.'); window.scrollTo(0, 0); return; }
  if (S.url) URL.revokeObjectURL(S.url);
  S.file = file; S.name = name || file.name || 'x-ray'; S.url = URL.createObjectURL(file);
  S.results = {}; S.measured = {}; S.selected = null; S.hover = null; S.open = finding;
  analyse(S.mode);
}

// Sends an X-ray to the server. The free Hugging Face Space replaces this for Full mode (tools/space/space.js).
window.send = async (image, name, mode) => {
  const body = new FormData();
  body.append('image', image, name);
  body.append('mode', mode);
  const res = await fetch('api/predict', { method: 'POST', body });
  const r = await res.json();
  if (!res.ok) throw new Error(r.error || `The server answered ${res.status}.`);
  return r;
};

async function analyse(mode) {
  S.busy = true;
  const previous = S.mode;
  // switching modes on a shown X-ray: the results stay, the progress line sits in the mode block (where the user is)
  const switching = !!S.results[previous] && !$('results').hidden;
  S.mode = mode;
  const wait = S.expected[mode] || 5;
  const text = mode === 'full'
    ? `Running the full system. This usually takes ${about(wait)}.`
    : `Running Quick mode. This usually takes ${about(wait)}.`;
  const box = switching ? $('mode-progress') : $('progress');
  const fill = switching ? $('mode-fill') : $('progress-fill');
  if (switching) {
    $('mode-hint').textContent = text;
    document.querySelectorAll('input[name="mode"]').forEach((i) => { i.disabled = true; });
  } else {
    waitFor(text);
  }
  fill.style.transition = 'none'; fill.style.width = '0';
  show(box, true);
  void fill.offsetWidth;
  fill.style.transition = `width ${Math.max(wait, 0.5)}s linear`; fill.style.width = '90%';
  let r;
  try {
    r = await window.send(S.file, S.name, mode);
  } catch (e) {
    S.busy = false;
    show(box, false);
    document.querySelectorAll('input[name="mode"]').forEach((i) => { i.disabled = false; });
    const text = e.message && !e.message.startsWith('Failed to fetch') && !e.message.includes('JSON')
      ? e.message : 'The server could not be reached. Try again in a moment.';
    if (S.results[previous]) {
      S.mode = previous;
      show($('results'), true);
      syncMode();
      $('mode-hint').textContent = text;
    } else {
      start(true);
      message(text);
    }
    return;
  }
  fill.style.transition = 'width 0.2s'; fill.style.width = '100%';
  S.busy = false;
  S.results[mode] = r;
  S.measured[mode] = r.time_s;
  show(box, false);
  document.querySelectorAll('input[name="mode"]').forEach((i) => { i.disabled = false; });
  if (r.warning) {
    $('warning-text').textContent = r.warning;
    show($('warning'), true);
    show($('back'), true);
    return;
  }
  await showResults();
}

// ------------------------------------------------------------------ results
async function showResults() {
  const r = current();
  const img = $('xray');
  const src = r.preview || S.url;            // DICOM: the server sends a JPEG preview
  const fresh = img.dataset.src !== src;
  if (fresh) {
    img.dataset.src = src;
    img.src = src;
    try { await img.decode(); } catch (e) { /* drawn when it loads */ }
    if (r !== current()) return;              // the visitor went back in the meantime
    img.style.width = `${img.naturalWidth}px`;
    img.style.height = `${img.naturalHeight}px`;
  }
  if (fresh && !location.hash) history.pushState(null, '', '#xray');        // so the back button closes it
  show($('results'), true);
  show($('back'), true);
  syncMode();
  if (fresh) fit();                          // a mode switch keeps the current zoom
  panel();
  if (S.open != null) select(S.open);
  S.open = null;
}

function syncMode() {
  document.querySelectorAll('input[name="mode"]').forEach((i) => { i.checked = i.value === S.mode; });
  modeLabels();
}

function modeLabels() {
  for (const m of ['quick', 'full']) {
    $(`time-${m}`).textContent = S.measured[m] != null ? seconds(S.measured[m]) : about(S.expected[m]);
  }
  $('mode-hint').textContent = S.mode === 'quick'
    ? `Full mode runs all nine models and takes ${about(S.measured.full ?? S.expected.full)}.`
    : 'Quick mode runs one detector and is many times faster.';
}

function panel() {
  const r = current();
  const vis = visible();
  const teeth = new Set(vis.filter((f) => f.tooth != null).map((f) => f.tooth));
  $('summary').textContent = vis.length
    ? `${plural(vis.length, 'finding', 'findings')} on ${plural(teeth.size, 'tooth', 'teeth')}`
    : 'No findings at this sensitivity';
  const groups = $('groups');
  groups.replaceChildren();
  for (const c of CLASSES) {
    const fs = vis.filter((f) => f.class === c.key);
    if (!fs.length) continue;
    const g = document.createElement('div');
    g.className = 'group';
    const h = document.createElement('h2');
    h.append(swatch(c.colour), `${c.name} (${fs.length})`);
    const ul = document.createElement('ul');
    for (const f of fs) {
      const li = document.createElement('li');
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'row';
      b.dataset.id = f.id;
      const name = document.createElement('span');
      name.textContent = c.name;
      const tooth = document.createElement('span');
      tooth.className = 'tooth';
      tooth.textContent = f.tooth != null ? `Tooth ${f.tooth}` : 'No tooth number';
      const pct = document.createElement('span');
      pct.className = 'pct num';
      pct.textContent = `${Math.round(f.score * 100)}%`;
      const sure = document.createElement('span');
      sure.className = 'visually-hidden';
      sure.textContent = ' confidence';
      pct.append(sure);
      b.append(swatch(c.colour), name, tooth, pct);
      b.addEventListener('mouseenter', () => { S.hover = f.id; draw(); });
      b.addEventListener('mouseleave', () => { S.hover = null; draw(); });
      b.addEventListener('focus', () => { S.hover = f.id; draw(); });
      b.addEventListener('blur', () => { S.hover = null; draw(); });
      b.addEventListener('click', () => select(S.selected === f.id ? null : f.id));
      li.append(b);
      ul.append(li);
    }
    g.append(h, ul);
    groups.append(g);
  }
  if (!vis.length) {
    const p = document.createElement('p');
    p.className = 'empty';
    p.textContent = r.findings.length ? 'Move the sensitivity towards "More findings" to see weaker ones.' : '';
    if (p.textContent) groups.append(p);
  }
  markRows();
  draw();
}

function select(id) {                               // marks a finding and moves the view to it, or shows everything
  S.selected = id;
  S.focus = id;
  markRows();
  place();
}

function swatch(colour) {
  const s = document.createElement('span');
  s.className = 'swatch';
  s.style.background = colour;
  return s;
}

function markRows() {
  document.querySelectorAll('.row').forEach((b) => b.classList.toggle('on', Number(b.dataset.id) === S.selected));
}

function toggles() {
  const box = $('toggles');
  for (const c of CLASSES) {
    const l = document.createElement('label');
    const i = document.createElement('input');
    i.type = 'checkbox';
    i.checked = true;
    i.addEventListener('change', () => { S.shown[c.key] = i.checked; panel(); });
    l.append(i, swatch(c.colour), c.name);
    box.append(l);
  }
}

// ------------------------------------------------------------------ viewer
const viewer = $('viewer');
const canvas = $('overlay');
const ctx = canvas.getContext('2d');

function scale() {                                  // displayed image pixels per original pixel
  const r = current();
  return r ? $('xray').naturalWidth / r.image.width : 1;
}

function fit() {
  const img = $('xray');
  const w = viewer.clientWidth;
  const h = viewer.clientHeight;
  if (!img.naturalWidth || !w) return;
  const k = Math.min(w / img.naturalWidth, h / img.naturalHeight);
  S.view = { k, fit: k, x: (w - img.naturalWidth * k) / 2, y: (h - img.naturalHeight * k) / 2 };
  apply();
}

function place() {
  fit();
  const f = S.focus != null && visible().find((v) => v.id === S.focus);
  if (!f) return;
  const s = scale();
  const [x1, y1, x2, y2] = f.box.map((v) => v * s);
  const w = viewer.clientWidth;
  const h = viewer.clientHeight;
  const k = Math.max(S.view.fit, Math.min(w / ((x2 - x1) * 3), h / ((y2 - y1) * 2.2)));
  Object.assign(S.view, { k, x: w / 2 - k * (x1 + x2) / 2, y: h / 2 - k * (y1 + y2) / 2 });
  apply();
}

function apply() {
  const v = S.view;
  $('xray').style.transform = `translate(${v.x}px, ${v.y}px) scale(${v.k})`;
  draw();
}

function zoomAt(px, py, factor) {
  S.focus = null;                                   // the visitor moves the view now
  const v = S.view;
  const k = Math.min(Math.max(v.k * factor, v.fit * 0.5), v.fit * 16);
  const f = k / v.k;
  v.x = px - (px - v.x) * f;
  v.y = py - (py - v.y) * f;
  v.k = k;
  apply();
}

function filters() {
  $('xray').style.filter = `brightness(${$('brightness').value}%) contrast(${$('contrast').value}%)`;
}

function label(c, text, x, y, colour, size) {
  c.font = `600 ${size}px Figtree, "Segoe UI", Roboto, Arial, sans-serif`;
  const w = c.measureText(text).width + size * 0.6;
  const h = size * 1.45;
  const ty = y - h >= 0 ? y - h : y;
  c.fillStyle = colour;
  c.fillRect(x, ty, w, h);
  c.fillStyle = '#111111';
  c.textBaseline = 'middle';
  c.fillText(text, x + size * 0.3, ty + h / 2 + 0.5);
}

// draws the boxes onto a 2D context; `to` maps original pixels to that context's pixels
function paint(c, to, opts) {
  const r = current();
  if (!r) return;
  if (S.allTeeth) {
    c.lineWidth = opts.thin;
    for (const t of r.teeth) {
      const [x, y, w, h] = to(t.box);
      c.strokeStyle = 'rgba(250, 250, 249, 0.35)';
      c.strokeRect(x, y, w, h);
      c.font = `500 ${opts.small}px Figtree, "Segoe UI", Roboto, Arial, sans-serif`;
      c.fillStyle = 'rgba(250, 250, 249, 0.7)';
      c.textBaseline = 'top';
      c.fillText(String(t.fdi), x + 3, y + 2);
    }
  }
  const hl = opts.highlight;
  const vis = visible().sort((a, b) => (a.id === hl) - (b.id === hl));
  for (const f of vis) {
    const cls = BY_KEY[f.class];
    const [x, y, w, h] = to(f.box);
    c.globalAlpha = hl != null && f.id !== hl ? 0.35 : 1;
    c.lineWidth = f.id === hl ? opts.line * 2 : opts.line;
    c.strokeStyle = cls.colour;
    c.strokeRect(x, y, w, h);
    label(c, f.tooth != null ? `${f.tooth} ${cls.code}` : cls.code, x, y, cls.colour, opts.font);
  }
  c.globalAlpha = 1;
}

function draw() {
  const dpr = window.devicePixelRatio || 1;
  const w = viewer.clientWidth;
  const h = viewer.clientHeight;
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  const v = S.view;
  const s = scale() * v.k;
  paint(ctx, (b) => [v.x + b[0] * s, v.y + b[1] * s, (b[2] - b[0]) * s, (b[3] - b[1]) * s],
    { line: 1.5, thin: 1, font: 11, small: 10, highlight: S.hover ?? S.selected });
}

function hit(px, py) {                              // the smallest visible box under the point
  const v = S.view;
  const s = scale() * v.k;
  const x = (px - v.x) / s;
  const y = (py - v.y) / s;
  let best = null;
  for (const f of visible()) {
    const [x1, y1, x2, y2] = f.box;
    if (x >= x1 && x <= x2 && y >= y1 && y <= y2) {
      const a = (x2 - x1) * (y2 - y1);
      if (!best || a < best.a) best = { f, a };
    }
  }
  return best && best.f;
}

const pointers = new Map();
let moved = 0;
let pinch = null;
viewer.addEventListener('pointerdown', (e) => {
  viewer.setPointerCapture(e.pointerId);
  pointers.set(e.pointerId, { x: e.offsetX, y: e.offsetY });
  moved = 0;
  viewer.classList.add('dragging');
});
viewer.addEventListener('pointermove', (e) => {
  const p = pointers.get(e.pointerId);
  if (!p) return;
  const q = { x: e.offsetX, y: e.offsetY };
  if (pointers.size === 1) {
    S.focus = null;
    S.view.x += q.x - p.x;
    S.view.y += q.y - p.y;
    moved += Math.abs(q.x - p.x) + Math.abs(q.y - p.y);
    pointers.set(e.pointerId, q);
    apply();
    return;
  }
  pointers.set(e.pointerId, q);
  const [a, b] = [...pointers.values()];
  const d = Math.hypot(a.x - b.x, a.y - b.y);
  const mx = (a.x + b.x) / 2;
  const my = (a.y + b.y) / 2;
  if (pinch) {
    S.view.x += mx - pinch.mx;
    S.view.y += my - pinch.my;
    zoomAt(mx, my, d / pinch.d);
  }
  pinch = { d: Math.max(d, 1), mx, my };
  moved += 10;
});
function release(e) {
  const tap = pointers.size === 1 && moved < 4;
  pointers.delete(e.pointerId);
  if (pointers.size < 2) pinch = null;
  if (!pointers.size) viewer.classList.remove('dragging');
  if (tap && e.type === 'pointerup') {
    const f = hit(e.offsetX, e.offsetY);
    S.selected = f ? f.id : null;
    markRows();
    draw();
    if (f) {
      const row = document.querySelector(`.row[data-id="${f.id}"]`);
      if (row) { row.scrollIntoView({ block: 'nearest' }); row.focus({ preventScroll: true }); }
    }
  }
}
viewer.addEventListener('pointerup', release);
viewer.addEventListener('pointercancel', release);
viewer.addEventListener('wheel', (e) => {
  e.preventDefault();
  zoomAt(e.offsetX, e.offsetY, Math.exp(-e.deltaY * (e.deltaMode === 1 ? 0.05 : 0.0015)));
}, { passive: false });
viewer.addEventListener('keydown', (e) => {
  const w = viewer.clientWidth / 2;
  const h = viewer.clientHeight / 2;
  const moves = { ArrowLeft: [40, 0], ArrowRight: [-40, 0], ArrowUp: [0, 40], ArrowDown: [0, -40] };
  if (e.key === '+' || e.key === '=') zoomAt(w, h, 1.25);
  else if (e.key === '-' || e.key === '_') zoomAt(w, h, 0.8);
  else if (e.key === '0') fit();
  else if (moves[e.key]) { S.view.x += moves[e.key][0]; S.view.y += moves[e.key][1]; apply(); }
  else return;
  e.preventDefault();
});
new ResizeObserver(() => { if (current() && !$('results').hidden) place(); }).observe(viewer);

// ------------------------------------------------------------------ downloads
function save(blob, name) {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = name;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

function baseName() { return S.name.replace(/\.[^.]+$/, '').replace(/[^\w.-]+/g, '-') || 'x-ray'; }

$('dl-png').addEventListener('click', () => {
  const img = $('xray');
  const c = document.createElement('canvas');
  c.width = img.naturalWidth;
  c.height = img.naturalHeight;
  const x = c.getContext('2d');
  x.filter = img.style.filter || 'none';
  x.drawImage(img, 0, 0);
  x.filter = 'none';
  const s = scale();
  const u = Math.max(1, c.width / 1400);
  paint(x, (b) => [b[0] * s, b[1] * s, (b[2] - b[0]) * s, (b[3] - b[1]) * s],
    { line: 1.5 * u, thin: u, font: Math.round(11 * u * 1.3), small: Math.round(10 * u * 1.3), highlight: null });
  c.toBlob((blob) => save(blob, `${baseName()}-thirtytwo.png`), 'image/png');
});

$('dl-json').addEventListener('click', () => {
  const r = current();
  const thr = Object.fromEntries(CLASSES.map((c) => [c.key, +((r.thresholds?.[c.key] ?? 0.3) * S.factor).toFixed(5)]));
  const out = {
    app: 'Thirty Two', note: 'Research prototype. Not a medical device. Do not use it to diagnose or treat anyone.',
    file: S.name, mode: r.mode, image: r.image, time_s: r.time_s, sensitivity: S.factor, thresholds: thr,
    shown: CLASSES.filter((c) => S.shown[c.key]).map((c) => c.key),
    findings: visible().map(({ id, ...f }) => f), teeth: r.teeth,
  };
  save(new Blob([JSON.stringify(out, null, 1)], { type: 'application/json' }), `${baseName()}-thirtytwo.json`);
});

// ------------------------------------------------------------------ wiring
function reset() {
  if (S.busy) return;
  show($('results'), false); show($('warning'), false);
  start(true);
  message('');
  S.results = {};
  $('file').value = '';
  window.scrollTo(0, 0);
}

$('choose').addEventListener('click', () => $('file').click());
document.querySelectorAll('.example').forEach((b) => b.addEventListener('click', () => openSample(b.dataset.sample.match(/val_\d+/)[0], null)));
$('file').addEventListener('change', (e) => { if (e.target.files[0]) useFile(e.target.files[0]); });
const drop = $('drop');
drop.addEventListener('dragover', (e) => { e.preventDefault(); drop.classList.add('over'); });
drop.addEventListener('dragleave', () => drop.classList.remove('over'));
drop.addEventListener('drop', (e) => {
  e.preventDefault();
  drop.classList.remove('over');
  if (e.dataTransfer.files[0]) useFile(e.dataTransfer.files[0]);
});
window.addEventListener('dragover', (e) => e.preventDefault());        // a file that misses the tile
window.addEventListener('drop', (e) => {
  if (!e.defaultPrevented && e.dataTransfer.files[0]) useFile(e.dataTransfer.files[0]);
  e.preventDefault();
});
$('back').addEventListener('click', () => { if (location.hash) history.back(); else reset(); });
window.addEventListener('popstate', () => { if (!location.hash) reset(); });
history.scrollRestoration = 'manual';                 // every step starts at the top
const linked = () => location.hash.match(/^#(val_\d+)(?:-(\d+))?$/);           // a link to an example, or to one of its findings
const follow = (link) => openSample(link[1], link[2] === undefined ? null : Number(link[2]));
const asked = linked();
window.addEventListener('hashchange', () => { if (linked()) follow(linked()); });       // such a link on this page
if (location.hash && !asked) history.replaceState(null, '', location.pathname);         // a reload starts at the beginning
document.querySelectorAll('input[name="mode"]').forEach((i) => i.addEventListener('change', () => {
  if (!i.checked || S.busy) return;
  if (S.results[i.value]) { S.mode = i.value; S.selected = null; syncMode(); panel(); } else analyse(i.value);
}));
$('sensitivity').addEventListener('input', (e) => {
  S.factor = 2 ** (Number(e.target.value) / 100);
  $('sens-value').textContent = `×${S.factor.toFixed(2).replace(/0$/, '')}`;
  e.target.setAttribute('aria-valuetext', `thresholds times ${S.factor.toFixed(2)}`);
  panel();
});
$('brightness').addEventListener('input', filters);
$('contrast').addEventListener('input', filters);
$('all-teeth').addEventListener('change', (e) => { S.allTeeth = e.target.checked; draw(); });
$('reset').addEventListener('click', () => {
  $('brightness').value = 100;
  $('contrast').value = 100;
  filters();
  select(null);
});

toggles();
health().then(() => { if (asked) follow(asked); });
board();
