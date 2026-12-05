// Turns a cropped display image into normalized digit-slot tensors.
// Must stay numerically identical to training/common.py (checked by training/parity_test.mjs).

export const SS = 2; // supersamples per axis when shrinking a slot

/** RGBA bytes -> grayscale Float64Array in [0,1]. */
export function toGray(rgba, W, H) {
  const g = new Float64Array(W * H);
  for (let i = 0, j = 0; i < g.length; i++, j += 4) {
    g[i] = (0.299 * rgba[j] + 0.587 * rgba[j + 1] + 0.114 * rgba[j + 2]) / 255;
  }
  return g;
}

function bilinear(gray, W, H, x, y) {
  x = Math.min(Math.max(x, 0), W - 1);
  y = Math.min(Math.max(y, 0), H - 1);
  const x0 = Math.floor(x), y0 = Math.floor(y);
  const x1 = Math.min(x0 + 1, W - 1), y1 = Math.min(y0 + 1, H - 1);
  const fx = x - x0, fy = y - y0;
  const a = gray[y0 * W + x0], b = gray[y0 * W + x1];
  const c = gray[y1 * W + x0], d = gray[y1 * W + x1];
  return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy;
}

/** Sample one slot (rect in display fractions) to outW x outH grayscale, Float64Array. */
export function sampleSlot(gray, W, H, rect, outW, outH) {
  const [nx, ny, nw, nh] = rect;
  const x0 = nx * W, y0 = ny * H, sw = nw * W, sh = nh * H;
  const out = new Float64Array(outW * outH);
  for (let oy = 0; oy < outH; oy++) {
    for (let ox = 0; ox < outW; ox++) {
      let acc = 0;
      for (let sy = 0; sy < SS; sy++) {
        for (let sx = 0; sx < SS; sx++) {
          const px = x0 + (ox + (sx + 0.5) / SS) * sw / outW - 0.5;
          const py = y0 + (oy + (sy + 0.5) / SS) * sh / outH - 0.5;
          acc += bilinear(gray, W, H, px, py);
        }
      }
      out[oy * outW + ox] = acc / (SS * SS);
    }
  }
  return out;
}

/** Contrast-stretch and invert so dark LCD segments become ~1 and background ~0. */
export function normalize(v) {
  const s = Float64Array.from(v).sort();
  const n = s.length;
  const lo = s[Math.floor(0.02 * (n - 1))];
  const hi = s[Math.floor(0.98 * (n - 1))];
  const range = Math.max(hi - lo, 0.15);
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[i] = Math.min(Math.max((hi - v[i]) / range, 0), 1);
  return out;
}

/** All slots of a layout, in field order. Returns [{field, index, input: Float32Array}]. */
export function extractSlots(rgba, W, H, layout) {
  const gray = toGray(rgba, W, H);
  const [sw, sh] = layout.slot_size;
  const out = [];
  for (const [field, def] of Object.entries(layout.fields)) {
    def.slots.forEach((rect, index) => {
      out.push({ field, index, input: normalize(sampleSlot(gray, W, H, rect, sw, sh)) });
    });
  }
  return out;
}
