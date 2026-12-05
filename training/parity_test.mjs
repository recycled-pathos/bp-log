// Checks the app's JS preprocessing and CNN against Python. Run after train.py:
//   node training/parity_test.mjs
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";
import { normalize, sampleSlot, toGray } from "../app/js/preprocess.js";
import { loadModel } from "../app/js/cnn.js";

const here = dirname(fileURLToPath(import.meta.url));
const fx = JSON.parse(readFileSync(join(here, ".cache", "parity.json"), "utf8"));
const weights = JSON.parse(readFileSync(join(here, "..", "app", "model", "weights.json"), "utf8"));

const p = fx.preprocess;
const rgba = Uint8Array.from(Buffer.from(p.rgba, "base64"));
const got = normalize(sampleSlot(toGray(rgba, p.W, p.H), p.W, p.H, p.rect, 32, 48));
const prepErr = Math.max(...got.map((v, i) => Math.abs(v - p.expected[i])));

const model = loadModel(weights);
let modelErr = 0;
fx.model.inputs.forEach((inp, k) => {
  const z = model.logits(Float32Array.from(inp));
  z.forEach((v, i) => { modelErr = Math.max(modelErr, Math.abs(v - fx.model.logits[k][i])); });
});

console.log(`preprocess max abs diff: ${prepErr.toExponential(2)}`);
console.log(`model logits max abs diff: ${modelErr.toExponential(2)}`);
const ok = prepErr < 1e-6 && modelErr < 1e-3;
console.log(ok ? "PARITY OK" : "PARITY FAILED");
process.exit(ok ? 0 : 1);
