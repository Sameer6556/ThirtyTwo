// Quick mode without a server: the tooth detector for the tooth numbers and the self-trained YOLO11m for the findings,
// as in ThirtyTwo.run(gray, 'quick') and to_json() of thirtytwo/pipeline.py.
import { exportImage, frame, resizeLinear, roundEven } from './image.js';
import { detections, panoramicWarning, teethFrom, toothOf, unframe } from './findings.js';

const round = (v, digits) => Number(v.toFixed(digits));

async function detect(run, framed, inner, picture, options) {
  const { data, dims } = await run(framed.input, [1, 3, framed.height, framed.width]);
  return detections(data, dims[2], dims[1], options)
    .map((f) => ({ ...f, box: unframe(f.box, framed, inner, picture) }));
}

// ToothDetector: the X-ray in a square frame
function findTeeth(run, image, scale, settings) {
  const size = settings.imgsz;
  const r = Math.min(size / image.height, size / image.width);
  const [w, h] = [roundEven(image.width * r), roundEven(image.height * r)];
  const inner = w === image.width && h === image.height ? image : resizeLinear(image, w, h);
  return detect(run, frame(inner, size, size), inner, image, { ...settings, perClass: false })
    .then((found) => teethFrom(found).map((t) => ({ ...t, box: t.box.map((v) => v / scale) })));
}

// DiseaseDetector: a frame just larger than the X-ray, in steps of 32 pixels
async function findDiseases(run, image, scale, settings) {
  const size = settings.imgsz;
  const r = size / Math.max(image.width, image.height);
  const inner = r === 1 ? image : resizeLinear(image, Math.min(Math.ceil(image.width * r), size),
    Math.min(Math.ceil(image.height * r), size));
  const side = (share) => Math.ceil((share * size) / 32 + 0.5) * 32;
  const framed = frame(inner, side(1), side(image.height / image.width));
  const found = await detect(run, framed, inner, image, { ...settings, perClass: true });
  return found.map(({ box: [x1, y1, x2, y2], cls, score }) => {
    const [x, y, w, h] = [x1, y1, x2 - x1, y2 - y1].map((v) => round(v, 3));
    return { cls, score: round(score, 5), box: [x / scale, y / scale, (x + w) / scale, (y + h) / scale] };
  });
}

// picture: { data, width, height } in grey. models: { tooth, disease }, functions that run a network on
// (input, shape) and resolve to { data, dims }. settings: settings.json, written by tools/build_site.py.
export async function analyse(picture, models, settings) {
  const start = performance.now();
  const { width, height } = picture;
  const answer = (warning, teeth, findings) => ({
    mode: 'quick',
    image: { width, height },
    warning,
    findings: findings.sort((a, b) => b.score - a.score).map((f, id) => {
      const { key, name, code } = settings.diseases[f.cls];
      return { id, class: key, name, code, score: f.score, box: f.box.map((v) => round(v, 1)), tooth: toothOf(f.box, teeth) };
    }),
    teeth: [...teeth].sort((a, b) => a.fdi - b.fdi)
      .map((t) => ({ fdi: t.fdi, box: t.box.map((v) => round(v, 1)), score: round(t.score, 5) })),
    thresholds: settings.thresholds,
    time_s: round((performance.now() - start) / 1000, 3),
  });
  let warning = panoramicWarning(width, height, null, settings);
  if (warning) return answer(warning, [], []);
  const { image, scale } = exportImage(picture, settings.long_side, settings.jpeg_quality);
  const teeth = await findTeeth(models.tooth, image, scale, settings.tooth);
  warning = panoramicWarning(width, height, teeth, settings);
  if (warning) return answer(warning, teeth, []);
  return answer(null, teeth, await findDiseases(models.disease, image, scale, settings.disease));
}
