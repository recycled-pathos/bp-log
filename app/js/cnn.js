// Plain-JS forward pass for the tiny digit CNN trained by training/train.py.
// Architecture: 3 x [conv3x3 (BN folded in) -> ReLU -> pool2] -> flatten -> linear -> softmax.
// The first two pools are max, the last is average.

function decodeF32(b64) {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new Float32Array(bytes.buffer);
}

function conv3x3Relu(x, C, H, W, w, b, O) {
  const out = new Float32Array(O * H * W);
  for (let o = 0; o < O; o++) {
    const bo = b[o];
    for (let y = 0; y < H; y++) {
      for (let xx = 0; xx < W; xx++) {
        let acc = bo;
        for (let c = 0; c < C; c++) {
          const wBase = (o * C + c) * 9;
          const xBase = c * H * W;
          for (let ky = 0; ky < 3; ky++) {
            const iy = y + ky - 1;
            if (iy < 0 || iy >= H) continue;
            for (let kx = 0; kx < 3; kx++) {
              const ix = xx + kx - 1;
              if (ix < 0 || ix >= W) continue;
              acc += w[wBase + ky * 3 + kx] * x[xBase + iy * W + ix];
            }
          }
        }
        out[(o * H + y) * W + xx] = acc > 0 ? acc : 0;
      }
    }
  }
  return out;
}

function pool2(x, C, H, W, mode) {
  const h = H >> 1, w = W >> 1;
  const out = new Float32Array(C * h * w);
  for (let c = 0; c < C; c++) {
    for (let y = 0; y < h; y++) {
      for (let xx = 0; xx < w; xx++) {
        const i = c * H * W + 2 * y * W + 2 * xx;
        const a = x[i], b = x[i + 1], d = x[i + W], e = x[i + W + 1];
        out[(c * h + y) * w + xx] = mode === "max" ? Math.max(a, b, d, e) : (a + b + d + e) / 4;
      }
    }
  }
  return out;
}

export function loadModel(json) {
  const convs = json.convs.map((l) => ({ ...l, w: decodeF32(l.w), b: decodeF32(l.b) }));
  const fc = { ...json.fc, w: decodeF32(json.fc.w), b: decodeF32(json.fc.b) };
  const [inW, inH] = json.input; // [width, height]

  function logits(input) {
    let x = input, C = 1, H = inH, W = inW;
    convs.forEach((l, i) => {
      x = conv3x3Relu(x, C, H, W, l.w, l.b, l.out);
      C = l.out;
      x = pool2(x, C, H, W, i === convs.length - 1 ? "avg" : "max");
      H >>= 1; W >>= 1;
    });
    const out = new Float32Array(fc.out);
    for (let o = 0; o < fc.out; o++) {
      let acc = fc.b[o];
      for (let i = 0; i < fc.in; i++) acc += fc.w[o * fc.in + i] * x[i];
      out[o] = acc;
    }
    return out;
  }

  function predict(input) {
    const z = logits(input);
    const m = Math.max(...z);
    const e = Array.from(z, (v) => Math.exp(v - m));
    const sum = e.reduce((a, b) => a + b, 0);
    const probs = e.map((v) => v / sum);
    let cls = 0;
    for (let i = 1; i < probs.length; i++) if (probs[i] > probs[cls]) cls = i;
    return { cls, p: probs[cls], probs };
  }

  return { classes: json.classes, logits, predict, meta: json.meta || {} };
}
