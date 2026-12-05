// End-to-end check of the app's reader on fake display images.
// Usage: node e2e_test.mjs <raw.json>  (raw.json from e2e_test.py: [{expected, W, H, rgba(base64)}])
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { loadModel } from "../app/js/cnn.js";
import { readDisplay } from "../app/js/reader.js";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const layout = JSON.parse(readFileSync(join(root, "app", "layout.json"), "utf8"));
const model = loadModel(JSON.parse(readFileSync(join(root, "app", "model", "weights.json"), "utf8")));
const cases = JSON.parse(readFileSync(process.argv[2], "utf8"));

let ok = 0;
for (const c of cases) {
  const data = Uint8ClampedArray.from(Buffer.from(c.rgba, "base64"));
  const t = performance.now();
  const r = readDisplay({ data, width: c.W, height: c.H }, layout, model);
  const got = [r.sys.value, r.dia.value, r.pulse.value];
  const pass = got.every((v, i) => v === c.expected[i]);
  ok += pass;
  console.log(`${pass ? "ok  " : "FAIL"} expected ${c.expected.join("/")} got ${got.join("/")} ` +
    `(min conf ${Math.min(r.sys.confidence, r.dia.confidence, r.pulse.confidence).toFixed(2)}, ${(performance.now() - t).toFixed(0)} ms)`);
}
console.log(`${ok}/${cases.length} fake displays read correctly`);
