// Reads SYS / DIA / pulse from a cropped display image using the digit model.
import { extractSlots } from "./preprocess.js";

const BLANK = 10;
export const UNSURE = 0.85; // digits below this confidence get highlighted

export function readDisplay(imageData, layout, model) {
  const slots = extractSlots(imageData.data, imageData.width, imageData.height, layout);
  const byField = {};
  for (const s of slots) {
    const r = model.predict(s.input);
    (byField[s.field] ??= []).push({ cls: r.cls, p: r.p });
  }
  const out = {};
  for (const [field, digits] of Object.entries(byField)) {
    let str = "", started = false, valid = true;
    for (const d of digits) {
      if (d.cls === BLANK) { if (started) valid = false; }
      else { started = true; str += d.cls; }
    }
    out[field] = {
      value: valid && str ? parseInt(str, 10) : null,
      confidence: Math.min(...digits.map((d) => d.p)),
      digits,
    };
  }
  return out;
}

/** Plausibility warnings for a set of values. */
export function sanityWarnings({ sys, dia, pulse }) {
  const w = [];
  if (sys != null && (sys < 60 || sys > 260)) w.push("systolic looks out of range");
  if (dia != null && (dia < 30 || dia > 160)) w.push("diastolic looks out of range");
  if (sys != null && dia != null && sys <= dia) w.push("systolic should be higher than diastolic");
  if (pulse != null && (pulse < 30 || pulse > 220)) w.push("pulse looks out of range");
  return w;
}
