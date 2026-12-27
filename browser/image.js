// The image steps of Quick mode. They follow OpenCV and libjpeg number by number, because the models only ever saw
// images prepared by those two: images.export() and the letterboxes of thirtytwo/detectors.py.
// A picture is { data, width, height }, one byte per pixel.

const f32 = Math.fround;

export function roundEven(x) {                       // like Python's round() and OpenCV's cvRound()
  const r = Math.round(x);
  return r - x === 0.5 && r % 2 !== 0 ? r - 1 : r;
}

// RGBA pixels from a canvas to grey, which leaves grey pictures as they are. For a colour PNG this is libpng's sum, which
// cuts off the fraction. A JPEG stores the brightness itself, and rounding gets closest to that.
export function toGray(rgba, width, height, png) {
  const data = new Uint8Array(width * height);
  const half = png ? 0 : 16384;
  for (let i = 0, p = 0; i < data.length; i++, p += 4) {
    data[i] = (rgba[p] * 9797 + rgba[p + 1] * 19234 + rgba[p + 2] * 3737 + half) >> 15;
  }
  return { data, width, height };
}

// ------------------------------------------------------------------ cv2.resize(..., INTER_AREA), for shrinking
function areaTable(from, to) {                       // which source pixels go into each new pixel, and how much of them
  const scale = 1 / (to / from);
  const target = [];
  const source = [];
  const weight = [];
  const add = (t, s, w) => { target.push(t); source.push(s); weight.push(w); };
  for (let t = 0; t < to; t++) {
    const a = t * scale;
    const b = a + scale;
    const cell = Math.min(scale, from - a);
    const last = Math.min(Math.floor(b), from - 1);
    const first = Math.min(Math.ceil(a), last);
    if (first - a > 1e-3) add(t, first - 1, (first - a) / cell);
    for (let s = first; s < last; s++) add(t, s, 1 / cell);
    if (b - last > 1e-3) add(t, last, Math.min(b - last, 1, cell) / cell);
  }
  return { target, source, weight: Float32Array.from(weight) };
}

function shrinkByWholeNumber(im, width, height, k) {
  const out = new Uint8Array(width * height);
  const scale = f32(1 / (k * k));
  for (let y = 0, o = 0; y < height; y++) {
    for (let x = 0; x < width; x++, o++) {
      let sum = 0;
      for (let j = 0; j < k; j++) {
        const row = (y * k + j) * im.width + x * k;
        for (let i = 0; i < k; i++) sum += im.data[row + i];
      }
      out[o] = k === 2 ? (sum + 2) >> 2 : roundEven(f32(sum * scale));
    }
  }
  return { data: out, width, height };
}

export function resizeArea(im, width, height) {
  const kx = 1 / (width / im.width);
  const ky = 1 / (height / im.height);
  if (kx === ky && Number.isInteger(kx)) return shrinkByWholeNumber(im, width, height, kx);
  const cols = areaTable(im.width, width);
  const rows = areaTable(im.height, height);
  const out = new Uint8Array(width * height);
  const line = new Float32Array(width);
  const sum = new Float32Array(width);
  const finish = (y) => { for (let x = 0; x < width; x++) out[y * width + x] = Math.min(255, roundEven(sum[x])); };
  let current = 0;
  for (let r = 0; r < rows.target.length; r++) {
    line.fill(0);
    const start = rows.source[r] * im.width;
    for (let c = 0; c < cols.target.length; c++) {
      line[cols.target[c]] += f32(im.data[start + cols.source[c]] * cols.weight[c]);
    }
    const beta = rows.weight[r];
    if (rows.target[r] !== current) {
      finish(current);
      current = rows.target[r];
      for (let x = 0; x < width; x++) sum[x] = beta * line[x];
    } else {
      for (let x = 0; x < width; x++) sum[x] += f32(beta * line[x]);
    }
  }
  finish(current);
  return { data: out, width, height };
}

// ------------------------------------------------------------------ cv2.resize(..., INTER_LINEAR)
// the left (or upper) neighbour of each new pixel and the two weights, times 2048. At the sides OpenCV takes the
// outermost pixel alone; at the top and bottom it mixes the outermost row with itself, which rounds differently.
function linearTable(from, to, sides) {
  const scale = 1 / (to / from);
  const first = new Int32Array(to);
  const weights = new Int32Array(to * 2);
  for (let t = 0; t < to; t++) {
    let f = f32((t + 0.5) * scale - 0.5);
    let s = Math.floor(f);
    f = f32(f - s);
    if (sides && s < 0) { s = 0; f = 0; }
    if (sides && s >= from - 1) { s = from - 1; f = 0; }
    first[t] = s;
    weights[2 * t] = roundEven(f32(f32(1 - f) * 2048));
    weights[2 * t + 1] = roundEven(f32(f * 2048));
  }
  return { first, weights };
}

export function resizeLinear(im, width, height) {
  const cols = linearTable(im.width, width, true);
  const rows = linearTable(im.height, height, false);
  const out = new Uint8Array(width * height);
  const lines = new Map();                           // source rows that are already stretched to the new width
  const stretched = (y) => {
    let line = lines.get(y);
    if (!line) {
      line = new Int32Array(width);
      const start = y * im.width;
      for (let x = 0; x < width; x++) {
        const s = cols.first[x];
        const next = Math.min(s + 1, im.width - 1);
        line[x] = im.data[start + s] * cols.weights[2 * x] + im.data[start + next] * cols.weights[2 * x + 1];
      }
      if (lines.size > 2) lines.delete(lines.keys().next().value);
      lines.set(y, line);
    }
    return line;
  };
  for (let y = 0; y < height; y++) {
    const s = rows.first[y];
    const upper = stretched(Math.max(s, 0));
    const lower = stretched(Math.min(s + 1, im.height - 1));
    const a = rows.weights[2 * y];
    const b = rows.weights[2 * y + 1];
    for (let x = 0; x < width; x++) {
      out[y * width + x] = (((a * (upper[x] >> 4)) >> 16) + ((b * (lower[x] >> 4)) >> 16) + 2) >> 2;
    }
  }
  return { data: out, width, height };
}

// ------------------------------------------------------------------ saving as a grey JPEG and reading it back
// What a JPEG file loses is the rounding of the frequencies in every 8x8 block. The rest of the format is lossless, so
// only that part is needed here (libjpeg's accurate integer DCT).
const LUMINANCE = [
  16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56,
  14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
  49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99];

function quantisers(quality) {
  const scale = quality < 50 ? Math.floor(5000 / quality) : 200 - 2 * quality;
  return LUMINANCE.map((v) => Math.min(255, Math.max(1, Math.floor((v * scale + 50) / 100))));
}

const shift = (x, n) => (x + (1 << (n - 1))) >> n;

function forward(b, i, step, even, odd) {            // one row or column; even and odd are the final shifts
  const [i1, i2, i3, i4, i5, i6, i7] = [1, 2, 3, 4, 5, 6, 7].map((n) => i + n * step);
  const s0 = b[i] + b[i7];
  const s1 = b[i1] + b[i6];
  const s2 = b[i2] + b[i5];
  const s3 = b[i3] + b[i4];
  let d0 = b[i3] - b[i4];
  let d1 = b[i2] - b[i5];
  let d2 = b[i1] - b[i6];
  let d3 = b[i] - b[i7];
  const p = s0 + s3;
  const q = s1 + s2;
  const u = s1 - s2;
  const v = s0 - s3;
  b[i] = even < 0 ? (p + q) << -even : shift(p + q, even);
  b[i4] = even < 0 ? (p - q) << -even : shift(p - q, even);
  const c = (u + v) * 4433;
  b[i2] = shift(c + v * 6270, odd);
  b[i6] = shift(c - u * 15137, odd);
  const z5 = (d0 + d2 + d1 + d3) * 9633;
  const z1 = (d0 + d3) * -7373;
  const z2 = (d1 + d2) * -20995;
  const z3 = (d0 + d2) * -16069 + z5;
  const z4 = (d1 + d3) * -3196 + z5;
  d0 *= 2446; d1 *= 16819; d2 *= 25172; d3 *= 12299;
  b[i7] = shift(d0 + z1 + z3, odd);
  b[i5] = shift(d1 + z2 + z4, odd);
  b[i3] = shift(d2 + z2 + z3, odd);
  b[i1] = shift(d3 + z1 + z4, odd);
}

function inverse(b, i, step, bits) {
  const [i1, i2, i3, i4, i5, i6, i7] = [1, 2, 3, 4, 5, 6, 7].map((n) => i + n * step);
  const c = (b[i2] + b[i6]) * 4433;
  const e2 = c - b[i6] * 15137;
  const e3 = c + b[i2] * 6270;
  const e0 = (b[i] + b[i4]) << 13;
  const e1 = (b[i] - b[i4]) << 13;
  let t0 = b[i7];
  let t1 = b[i5];
  let t2 = b[i3];
  let t3 = b[i1];
  const z5 = (t0 + t2 + t1 + t3) * 9633;
  const z1 = (t0 + t3) * -7373;
  const z2 = (t1 + t2) * -20995;
  const z3 = (t0 + t2) * -16069 + z5;
  const z4 = (t1 + t3) * -3196 + z5;
  t0 = t0 * 2446 + z1 + z3;
  t1 = t1 * 16819 + z2 + z4;
  t2 = t2 * 25172 + z2 + z3;
  t3 = t3 * 12299 + z1 + z4;
  b[i] = shift(e0 + e3 + t3, bits);
  b[i7] = shift(e0 + e3 - t3, bits);
  b[i1] = shift(e1 + e2 + t2, bits);
  b[i6] = shift(e1 + e2 - t2, bits);
  b[i2] = shift(e1 - e2 + t1, bits);
  b[i5] = shift(e1 - e2 - t1, bits);
  b[i3] = shift(e0 - e3 + t0, bits);
  b[i4] = shift(e0 - e3 - t0, bits);
}

export function jpegRoundTrip(im, quality) {
  const { data, width, height } = im;
  const table = quantisers(quality);
  const out = new Uint8Array(width * height);
  const b = new Int32Array(64);
  for (let top = 0; top < height; top += 8) {
    for (let left = 0; left < width; left += 8) {
      for (let y = 0; y < 8; y++) {                  // blocks over the edge repeat the last row and column
        const row = Math.min(top + y, height - 1) * width;
        for (let x = 0; x < 8; x++) b[8 * y + x] = data[row + Math.min(left + x, width - 1)] - 128;
      }
      for (let y = 0; y < 8; y++) forward(b, 8 * y, 1, -2, 11);
      for (let x = 0; x < 8; x++) forward(b, x, 8, 2, 15);
      for (let i = 0; i < 64; i++) {
        const step = table[i] << 3;
        const n = Math.floor((Math.abs(b[i]) + (step >> 1)) / step);
        b[i] = (b[i] < 0 ? -n : n) * table[i];
      }
      for (let x = 0; x < 8; x++) inverse(b, x, 8, 11);
      for (let y = 0; y < 8; y++) inverse(b, 8 * y, 1, 18);
      const h = Math.min(8, height - top);
      const w = Math.min(8, width - left);
      for (let y = 0; y < h; y++) {
        for (let x = 0; x < w; x++) {
          out[(top + y) * width + left + x] = Math.min(255, Math.max(0, b[8 * y + x] + 128));
        }
      }
    }
  }
  return { data: out, width, height };
}

// ------------------------------------------------------------------ what the detectors read
// images.export(): long side at most longSide, saved as JPEG. scale goes from original to export pixels.
export function exportImage(im, longSide, quality) {
  const scale = Math.min(1, longSide / Math.max(im.width, im.height));
  const small = scale < 1 ? resizeArea(im, roundEven(im.width * scale), roundEven(im.height * scale)) : im;
  return { image: jpegRoundTrip(small, quality), scale };
}

// The picture in the middle of a grey (114) frame, as the network input: 1 x 3 x height x width, 0 to 1
export function frame(im, width, height) {
  const left = Math.round((width - im.width) / 2 - 0.1);
  const top = Math.round((height - im.height) / 2 - 0.1);
  const size = width * height;
  const input = new Float32Array(3 * size).fill(114 / 255);
  for (let y = 0; y < im.height; y++) {
    for (let x = 0, o = (top + y) * width + left, i = y * im.width; x < im.width; x++) input[o + x] = im.data[i + x] / 255;
  }
  input.copyWithin(size, 0, size);
  input.copyWithin(2 * size, 0, size);
  return { input, width, height, left, top };
}
