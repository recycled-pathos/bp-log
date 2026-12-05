// Screen finder: locates the LCD panel's 4 corners in an ordinary photo (no lining up needed),
// then straightens it into the display crop the digit model reads. Mirrors training/finder.py + finder_data.py.

function decodeF32(b64) {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new Float32Array(bytes.buffer);
}

// ---------- tiny CNN runtime (conv kxk with dilation, maxpool2, nearest upsample2, concat) ----------
function conv(x, C, H, W, op) {
  const { out: O, k, d, w, b, relu } = op;
  const HW = H * W;
  const y = new Float32Array(O * HW);
  const half = (k - 1) / 2;
  for (let o = 0; o < O; o++) {
    const yo = o * HW;
    y.fill(b[o], yo, yo + HW);
    for (let c = 0; c < C; c++) {
      const xc = c * HW;
      for (let ky = 0; ky < k; ky++) {
        const dy = (ky - half) * d;
        const y0 = Math.max(0, -dy), y1 = Math.min(H, H - dy);
        for (let kx = 0; kx < k; kx++) {
          const wv = w[((o * C + c) * k + ky) * k + kx];
          if (wv === 0) continue;
          const dx = (kx - half) * d;
          const x0 = Math.max(0, -dx), x1 = Math.min(W, W - dx);
          for (let yy = y0; yy < y1; yy++) {
            const orow = yo + yy * W, irow = xc + (yy + dy) * W + dx;
            for (let xx = x0; xx < x1; xx++) y[orow + xx] += wv * x[irow + xx];
          }
        }
      }
    }
    if (relu) for (let i = yo; i < yo + HW; i++) if (y[i] < 0) y[i] = 0;
  }
  return y;
}

function maxpool(x, C, H, W) {
  const h = H >> 1, w = W >> 1, y = new Float32Array(C * h * w);
  for (let c = 0; c < C; c++) for (let i = 0; i < h; i++) for (let j = 0; j < w; j++) {
    const s = c * H * W + 2 * i * W + 2 * j;
    y[(c * h + i) * w + j] = Math.max(x[s], x[s + 1], x[s + W], x[s + W + 1]);
  }
  return y;
}

function upsample(x, C, H, W) {
  const y = new Float32Array(C * H * W * 4), W2 = W * 2;
  for (let c = 0; c < C; c++) for (let i = 0; i < H * 2; i++) for (let j = 0; j < W2; j++) {
    y[(c * H * 2 + i) * W2 + j] = x[(c * H + (i >> 1)) * W + (j >> 1)];
  }
  return y;
}

export function loadFinder(json) {
  const ops = json.ops.map((o) => (o.op === "conv" ? { ...o, w: decodeF32(o.w), b: decodeF32(o.b) } : o));
  const size = json.input, stride = json.stride;

  /** input: Float32Array 3 x size x size in [-0.5, 0.5] -> logits Float32Array 4 x out x out */
  function logits(input) {
    let x = input, C = 3, H = size, W = size;
    const saved = {};
    for (const op of ops) {
      if (op.op === "conv") { x = conv(x, C, H, W, op); C = op.out; }
      else if (op.op === "pool") { x = maxpool(x, C, H, W); H >>= 1; W >>= 1; }
      else if (op.op === "up") { x = upsample(x, C, H, W); H *= 2; W *= 2; }
      else if (op.op === "save") saved[op.name] = { x, C };
      else if (op.op === "concat") {
        const s = saved[op.name], y = new Float32Array(x.length + s.x.length);
        y.set(x); y.set(s.x, x.length); x = y; C += s.C;
      }
    }
    return { x, C, H, W };
  }

  /** RGBA ImageData (size x size) -> corners [[x,y] x4] (pixel centres at integers) + peak sharpness. */
  function predict(imageData) {
    const n = size * size, input = new Float32Array(3 * n), d = imageData.data;
    for (let i = 0; i < n; i++) {
      input[i] = d[4 * i] / 255 - 0.5;
      input[n + i] = d[4 * i + 1] / 255 - 0.5;
      input[2 * n + i] = d[4 * i + 2] / 255 - 0.5;
    }
    const { x, C, H, W } = logits(input);
    const corners = [];
    let peak = 1;
    for (let k = 0; k < C; k++) {
      const off = k * H * W;
      let m = -Infinity;
      for (let i = 0; i < H * W; i++) if (x[off + i] > m) m = x[off + i];
      let sum = 0, sx = 0, sy = 0, pmax = 0;
      for (let i = 0; i < H; i++) for (let j = 0; j < W; j++) {
        const p = Math.exp(x[off + i * W + j] - m);
        sum += p; sx += p * j; sy += p * i; if (p > pmax) pmax = p;
      }
      corners.push([(sx / sum) * stride + (stride - 1) / 2, (sy / sum) * stride + (stride - 1) / 2]);
      peak = Math.min(peak, pmax / sum);
    }
    return { corners, peak };
  }

  return { size, logits, predict, meta: json.meta || {} };
}

// ---------- geometry ----------
/** Homography mapping 4 src points to 4 dst points (3x3 row-major). */
export function homography(src, dst) {
  const A = [], bvec = [];
  for (let i = 0; i < 4; i++) {
    const [x, y] = src[i], [u, v] = dst[i];
    A.push([x, y, 1, 0, 0, 0, -u * x, -u * y]); bvec.push(u);
    A.push([0, 0, 0, x, y, 1, -v * x, -v * y]); bvec.push(v);
  }
  for (let c = 0; c < 8; c++) { // Gaussian elimination with partial pivoting
    let p = c;
    for (let r = c + 1; r < 8; r++) if (Math.abs(A[r][c]) > Math.abs(A[p][c])) p = r;
    [A[c], A[p]] = [A[p], A[c]]; [bvec[c], bvec[p]] = [bvec[p], bvec[c]];
    for (let r = 0; r < 8; r++) {
      if (r === c) continue;
      const f = A[r][c] / A[c][c];
      for (let k = c; k < 8; k++) A[r][k] -= f * A[c][k];
      bvec[r] -= f * bvec[c];
    }
  }
  const h = bvec.map((v, i) => v / A[i][i]);
  return [h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7], 1];
}

export function applyH(H, [x, y]) {
  const w = H[6] * x + H[7] * y + H[8];
  return [(H[0] * x + H[1] * y + H[2]) / w, (H[3] * x + H[4] * y + H[5]) / w];
}

function invert3(m) {
  const [a, b, c, d, e, f, g, h, i] = m;
  const A = e * i - f * h, B = -(d * i - f * g), C = d * h - e * g;
  const det = a * A + b * B + c * C;
  return [A, -(b * i - c * h), b * f - c * e, B, a * i - c * g, -(a * f - c * d), C, -(a * h - b * g), a * e - b * d]
    .map((v) => v / det);
}

const dist = (p, q) => Math.hypot(p[0] - q[0], p[1] - q[1]);

// ---------- image helpers ----------
function scaledCanvas(src, w, h) {
  const c = document.createElement("canvas");
  c.width = Math.max(1, Math.round(w));
  c.height = Math.max(1, Math.round(h));
  const ctx = c.getContext("2d", { willReadFrequently: true });
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(src, 0, 0, c.width, c.height);
  return c;
}

/** Warp so srcQuad (in src) lands on dstQuad in an outW x outH image. Pre-shrinks the source to limit aliasing. */
export function warpQuad(src, srcW, srcH, srcQuad, dstQuad, outW, outH, maxRatio = 1.5) {
  const f = Math.min(1, (maxRatio * dist(dstQuad[0], dstQuad[1])) / dist(srcQuad[0], srcQuad[1]));
  const s = scaledCanvas(src, srcW * f, srcH * f);
  const sw = s.width, sh = s.height, sd = s.getContext("2d").getImageData(0, 0, sw, sh).data;
  const fx = sw / srcW, fy = sh / srcH;
  const Hinv = invert3(homography(srcQuad.map(([x, y]) => [x * fx, y * fy]), dstQuad));
  const out = new ImageData(outW, outH), od = out.data;
  for (let y = 0; y < outH; y++) {
    for (let x = 0; x < outW; x++) {
      const [u, v] = applyH(Hinv, [x, y]);
      const o = 4 * (y * outW + x);
      od[o + 3] = 255;
      if (u < -0.5 || v < -0.5 || u > sw - 0.5 || v > sh - 0.5) { od[o] = od[o + 1] = od[o + 2] = 128; continue; }
      const uu = Math.min(Math.max(u, 0), sw - 1), vv = Math.min(Math.max(v, 0), sh - 1);
      const x0 = Math.floor(uu), y0 = Math.floor(vv), x1 = Math.min(x0 + 1, sw - 1), y1 = Math.min(y0 + 1, sh - 1);
      const ax = uu - x0, ay = vv - y0;
      for (let ch = 0; ch < 3; ch++) {
        const p00 = sd[4 * (y0 * sw + x0) + ch], p01 = sd[4 * (y0 * sw + x1) + ch];
        const p10 = sd[4 * (y1 * sw + x0) + ch], p11 = sd[4 * (y1 * sw + x1) + ch];
        od[o + ch] = (p00 * (1 - ax) + p01 * ax) * (1 - ay) + (p10 * (1 - ax) + p11 * ax) * ay;
      }
    }
  }
  return out;
}

const REFINE_QUAD = [[18, 37], [110, 37], [110, 91], [18, 91]];

/** Two-pass corner search on a photo (ImageBitmap or canvas). Returns {corners, ok, reason}. */
export function findScreen(finder, photo, aspect = 1.7) {
  const W = photo.width, H = photo.height, S = finder.size;
  // pass 1: whole photo, letterboxed
  const s = S / Math.max(W, H);
  const nw = Math.round(W * s), nh = Math.round(H * s), ox = Math.floor((S - nw) / 2), oy = Math.floor((S - nh) / 2);
  const box = document.createElement("canvas");
  box.width = box.height = S;
  const bctx = box.getContext("2d", { willReadFrequently: true });
  bctx.fillStyle = "rgb(128,128,128)";
  bctx.fillRect(0, 0, S, S);
  bctx.imageSmoothingQuality = "high";
  bctx.drawImage(photo, ox, oy, nw, nh);
  const p1 = finder.predict(bctx.getImageData(0, 0, S, S));
  const c1 = p1.corners.map(([x, y]) => [(x - ox) / s, (y - oy) / s]);
  // pass 2: straightened zoom around the first guess
  const zoom = warpQuad(photo, W, H, c1, REFINE_QUAD, S, S);
  const p2 = finder.predict(zoom);
  const back = invert3(homography(c1, REFINE_QUAD));
  const corners = p2.corners.map((p) => applyH(back, p));

  // sanity: convex, plausible aspect and size
  const top = dist(corners[0], corners[1]), bottom = dist(corners[3], corners[2]);
  const left = dist(corners[0], corners[3]), right = dist(corners[1], corners[2]);
  const asp = (top + bottom) / (left + right);
  let convex = true;
  for (let i = 0; i < 4; i++) {
    const a = corners[i], b = corners[(i + 1) % 4], c = corners[(i + 2) % 4];
    if ((b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]) <= 0) convex = false;
  }
  const big = Math.max(top, bottom) > 0.15 * Math.max(W, H);
  const ok = convex && big && asp > aspect * 0.6 && asp < aspect * 1.6 && p2.peak > 0.02;
  return { corners, ok, peak: p2.peak, reason: ok ? "" : !big ? "screen too small" : "screen not found" };
}

/** Straightened display crop (ImageData outW x outH) from the photo and screen corners. */
export function rectify(photo, corners, outW, outH) {
  return warpQuad(photo, photo.width, photo.height, corners, [[0, 0], [outW, 0], [outW, outH], [0, outH]], outW, outH, 2);
}
