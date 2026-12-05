// Checks app/js/finder.js against PyTorch on a training-style sample. Run after train_finder.py.
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { loadFinder } from "../app/js/finder.js";

const here = dirname(fileURLToPath(import.meta.url));
const fx = JSON.parse(readFileSync(join(here, ".cache", "finder_parity.json"), "utf8"));
const finder = loadFinder(JSON.parse(readFileSync(join(here, "..", "app", "model", "finder.json"), "utf8")));

const n = 128 * 128, rgba = new Uint8ClampedArray(4 * n);
for (let i = 0; i < n; i++) {
  rgba[4 * i] = fx.img[3 * i]; rgba[4 * i + 1] = fx.img[3 * i + 1]; rgba[4 * i + 2] = fx.img[3 * i + 2]; rgba[4 * i + 3] = 255;
}
const t = performance.now();
const { corners, peak } = finder.predict({ data: rgba });
const ms = performance.now() - t;
const err = Math.max(...corners.flatMap((c, k) => [Math.abs(c[0] - fx.corners[k][0]), Math.abs(c[1] - fx.corners[k][1])]));
console.log(`corner max abs diff: ${err.toExponential(2)} px, peak ${peak.toFixed(3)}, one pass ${ms.toFixed(0)} ms (node)`);
console.log(err < 1e-2 ? "FINDER PARITY OK" : "FINDER PARITY FAILED");
process.exit(err < 1e-2 ? 0 : 1);
