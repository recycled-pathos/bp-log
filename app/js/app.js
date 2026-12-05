import { allReadings, deleteReading, getReading, putReading } from "./db.js";
import { findScreen, loadFinder, rectify } from "./finder.js";
import { loadModel } from "./cnn.js";
import { readDisplay, sanityWarnings, UNSURE } from "./reader.js";
import { makeZip } from "./zip.js";

const $ = (id) => document.getElementById(id);
const state = {
  layout: null,
  model: null,
  readings: [],
  month: startOfMonth(new Date()),
  selectedDay: dayKey(new Date()),
  finder: null,
  draft: null, // reading being confirmed/edited
  log: [], // readings excluding training-session photos
  training: localStorage.getItem("bp-training") === "1",
};
const MAIN = ["sys", "dia", "pulse"];
const PRIOR = ["prior_sys", "prior_dia", "prior_pulse"];

/** Layout restricted to what should be shown/read right now (history slots only in training sessions). */
function activeLayout(training = state.training) {
  const fields = Object.fromEntries(Object.entries(state.layout.fields).filter(([, d]) => training || !d.train_only));
  return { ...state.layout, fields };
}

function setTraining(on) {
  state.training = on;
  localStorage.setItem("bp-training", on ? "1" : "0");
  $("training-toggle").checked = on;
  $("training-banner").hidden = !on;
}

// ---------- helpers ----------
function startOfMonth(d) { return new Date(d.getFullYear(), d.getMonth(), 1); }
function dayKey(d) { return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`; }
function pad(n) { return String(n).padStart(2, "0"); }
function toLocalInput(ms) {
  const d = new Date(ms);
  return `${dayKey(d)}T${pad(d.getHours())}:${pad(d.getMinutes())}`;
}
const timeFmt = new Intl.DateTimeFormat(undefined, { hour: "2-digit", minute: "2-digit" });
const dayFmt = new Intl.DateTimeFormat(undefined, { weekday: "long", day: "numeric", month: "long" });
const monthFmt = new Intl.DateTimeFormat(undefined, { month: "long", year: "numeric" });
const avg = (xs) => Math.round(xs.reduce((a, b) => a + b, 0) / xs.length);

function toast(msg) {
  const t = $("toast");
  t.textContent = msg;
  t.classList.add("show");
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => t.classList.remove("show"), 2600);
}

function show(view) {
  document.querySelectorAll(".view").forEach((v) => v.classList.toggle("active", v.id === `view-${view}`));
}

async function shareOrDownload(blob, filename) {
  const file = new File([blob], filename, { type: blob.type });
  if (navigator.canShare?.({ files: [file] })) {
    try { await navigator.share({ files: [file], title: filename }); return; }
    catch (e) { if (e.name === "AbortError") return; }
  }
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = filename;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 10000);
}

// ---------- log view ----------
async function refresh() {
  state.readings = await allReadings();
  state.log = state.readings.filter((r) => !r.training);
  renderSummary();
  renderCalendar();
  renderDay();
}

function renderSummary() {
  const el = $("summary");
  const r = state.log;
  if (!r.length) {
    el.innerHTML = `<div class="stat" style="grid-column:1/-1"><div class="label">No readings yet</div>
      <div class="sub">Tap “New reading” and photograph your monitor's screen.</div></div>`;
    return;
  }
  const last = r[r.length - 1];
  const weekAgo = Date.now() - 7 * 864e5;
  const week = r.filter((x) => x.takenAt >= weekAgo);
  el.innerHTML = `
    <div class="stat"><div class="label">Latest</div>
      <div class="value">${last.sys}/${last.dia}</div>
      <div class="sub">${last.pulse ? `♥ ${last.pulse} · ` : ""}${dayFmt.format(last.takenAt).split(",")[0]} ${timeFmt.format(last.takenAt)}</div></div>
    <div class="stat"><div class="label">7-day average</div>
      <div class="value">${week.length ? `${avg(week.map((x) => x.sys))}/${avg(week.map((x) => x.dia))}` : "–"}</div>
      <div class="sub">${week.length} reading${week.length === 1 ? "" : "s"}</div></div>`;
}

function renderCalendar() {
  const m = state.month;
  $("month-title").textContent = monthFmt.format(m);
  const byDay = {};
  for (const r of state.log) (byDay[dayKey(new Date(r.takenAt))] ??= []).push(r);

  const cal = $("calendar");
  cal.replaceChildren();
  const firstDow = (m.getDay() + 6) % 7; // Monday first
  const base = new Date(2024, 0, 1); // a Monday
  for (let i = 0; i < 7; i++) {
    const d = document.createElement("div");
    d.className = "dow";
    d.textContent = new Intl.DateTimeFormat(undefined, { weekday: "narrow" }).format(new Date(base.getTime() + i * 864e5));
    cal.append(d);
  }
  for (let i = 0; i < firstDow; i++) {
    const d = document.createElement("div");
    d.className = "day other";
    cal.append(d);
  }
  const days = new Date(m.getFullYear(), m.getMonth() + 1, 0).getDate();
  const today = dayKey(new Date());
  for (let n = 1; n <= days; n++) {
    const key = dayKey(new Date(m.getFullYear(), m.getMonth(), n));
    const rs = byDay[key] || [];
    const b = document.createElement("button");
    b.className = "day" + (rs.length ? " has" : "") + (key === today ? " today" : "") + (key === state.selectedDay ? " selected" : "");
    b.innerHTML = `<span class="num">${n}</span>` + (rs.length
      ? `<span class="dots">${"<i></i>".repeat(Math.min(rs.length, 4))}</span><span class="avg">${avg(rs.map((r) => r.sys))}/${avg(rs.map((r) => r.dia))}</span>`
      : "");
    b.onclick = () => { state.selectedDay = key; renderCalendar(); renderDay(); };
    cal.append(b);
  }
}

function renderDay() {
  const [y, mo, d] = state.selectedDay.split("-").map(Number);
  $("day-title").textContent = dayFmt.format(new Date(y, mo - 1, d));
  const list = $("day-list");
  list.replaceChildren();
  const rs = state.log.filter((r) => dayKey(new Date(r.takenAt)) === state.selectedDay);
  if (!rs.length) {
    list.innerHTML = `<li class="empty">No readings this day</li>`;
    return;
  }
  for (const r of rs.slice().reverse()) {
    const li = document.createElement("li");
    const b = document.createElement("button");
    b.className = "reading";
    b.innerHTML = `
      <span class="time">${timeFmt.format(r.takenAt)}</span>
      <span><span class="bp">${r.sys}/${r.dia}</span> ${r.pulse ? `<span class="pulse">♥ ${r.pulse}</span>` : ""}</span>
      ${r.image ? `<img alt="">` : "<span></span>"}
      ${r.note ? `<span class="note"></span>` : ""}`;
    if (r.note) b.querySelector(".note").textContent = r.note;
    if (r.image) {
      const img = b.querySelector("img");
      img.src = URL.createObjectURL(r.image);
      img.onload = () => URL.revokeObjectURL(img.src);
    }
    b.onclick = () => openEdit(r.id);
    li.append(b);
    list.append(li);
  }
}

// ---------- photo -> screen -> digits ----------
function openCamera() {
  if (!state.layout) return openConfirm({ takenAt: Date.now() });
  const input = $("photo-input");
  input.value = "";
  input.click();
}

function busy(text) {
  $("busy").hidden = !text;
  if (text) $("busy-text").textContent = text;
}
const nextFrame = () => new Promise((r) => requestAnimationFrame(() => setTimeout(r, 0)));
const toBlob = (canvas, q) => new Promise((res) => canvas.toBlob(res, "image/jpeg", q));

async function onPhoto(file) {
  if (!file) return;
  busy("Finding the screen…");
  await nextFrame();
  try {
    const t0 = performance.now();
    const bitmap = await createImageBitmap(file); // applies the photo's EXIF rotation
    // Work on (and keep) a 1280px copy: enough detail, and it is what retraining uses.
    const sc = Math.min(1, 1280 / Math.max(bitmap.width, bitmap.height));
    const photo = document.createElement("canvas");
    photo.width = Math.round(bitmap.width * sc);
    photo.height = Math.round(bitmap.height * sc);
    const pctx = photo.getContext("2d");
    pctx.imageSmoothingQuality = "high";
    pctx.drawImage(bitmap, 0, 0, photo.width, photo.height);
    bitmap.close?.();

    const found = state.finder ? findScreen(state.finder, photo, state.layout.display.aspect) : null;
    let canvas = null, image = null, predicted = null;
    if (found?.ok) {
      busy("Reading the digits…");
      await nextFrame();
      const { width } = state.layout.display;
      const height = Math.round(width / state.layout.display.aspect);
      const crop = rectify(photo, found.corners, width, height);
      canvas = document.createElement("canvas");
      canvas.width = width;
      canvas.height = height;
      canvas.getContext("2d").putImageData(crop, 0, 0);
      image = await toBlob(canvas, 0.92);
      if (state.model) {
        predicted = readDisplay(crop, activeLayout(), state.model);
        predicted.ms = Math.round(performance.now() - t0);
      }
    }
    const photoBlob = await toBlob(photo, 0.88);
    busy(null);
    if (!found?.ok) toast(state.finder ? `Couldn't find the screen (${found.reason}). Retake, or type the values.` : "Screen finder not loaded: type the values.");
    openConfirm({
      takenAt: file.lastModified || Date.now(), image, photo: photoBlob, corners: found?.ok ? found.corners : null,
      predicted, createdAt: Date.now(), training: state.training || undefined,
    }, canvas, photo);
  } catch (e) {
    busy(null);
    toast(`Couldn't read the photo: ${e.message}`);
  }
}

/** Show the whole photo with the detected screen outline (to check what the finder did). */
function drawPhoto(photo, corners) {
  const out = $("photo-canvas");
  const s = Math.min(1, 900 / Math.max(photo.width, photo.height));
  out.width = Math.round(photo.width * s);
  out.height = Math.round(photo.height * s);
  const ctx = out.getContext("2d");
  ctx.drawImage(photo, 0, 0, out.width, out.height);
  if (corners) {
    ctx.strokeStyle = "#2fbf71";
    ctx.lineWidth = 3;
    ctx.beginPath();
    corners.forEach(([x, y], i) => (i ? ctx.lineTo(x * s, y * s) : ctx.moveTo(x * s, y * s)));
    ctx.closePath();
    ctx.stroke();
  }
  out.hidden = false;
}

// ---------- confirm / edit ----------
function drawCrop(canvas, predicted, layout) {
  const out = $("crop-canvas");
  if (!canvas) { out.hidden = true; return; }
  out.hidden = false;
  out.width = canvas.width;
  out.height = canvas.height;
  const ctx = out.getContext("2d");
  ctx.drawImage(canvas, 0, 0);
  if (!layout) return;
  ctx.lineWidth = 2;
  for (const [field, def] of Object.entries(layout.fields)) {
    def.slots.forEach(([x, y, w, h], i) => {
      const d = predicted?.[field]?.digits[i];
      ctx.strokeStyle = !d ? "rgba(255,255,255,.7)" : d.p < UNSURE ? "#f0a020" : "#2fbf71";
      ctx.strokeRect(x * out.width, y * out.height, w * out.width, h * out.height);
    });
  }
}

async function blobToCanvas(blob) {
  const bmp = await createImageBitmap(blob);
  const c = document.createElement("canvas");
  c.width = bmp.width;
  c.height = bmp.height;
  c.getContext("2d").drawImage(bmp, 0, 0);
  return c;
}

function lastTrainingMain() {
  try { return JSON.parse(localStorage.getItem("bp-training-main")) || null; } catch { return null; }
}

function openConfirm(draft, canvas = null, photo = null) {
  state.draft = draft;
  state.photoView = photo;
  $("btn-show-photo").hidden = !photo;
  $("photo-canvas").hidden = true;
  if (photo && !canvas) drawPhoto(photo, null); // screen not found: show what was photographed
  const p = draft.predicted;
  const isEdit = draft.id != null;
  const training = !!draft.training;
  $("confirm-title").textContent = isEdit ? (training ? "Edit training photo" : "Edit reading") : training ? "Training photo" : "Check reading";
  $("btn-delete").hidden = !isEdit;
  $("btn-retake").hidden = isEdit;
  $("btn-save-next").hidden = !training || isEdit;
  $("prior-fields").hidden = !training;
  drawCrop(canvas, isEdit ? null : p, state.layout && activeLayout(training));

  // In a training session the main reading doesn't change between photos: carry it over.
  const carried = training && !isEdit ? lastTrainingMain() : null;
  const unsure = [];
  const set = (field) => {
    const input = $(`in-${field}`);
    let v;
    if (isEdit) v = field.startsWith("prior_") ? draft.prior?.[field.slice(6)] : draft[field];
    else v = carried?.[field] ?? p?.[field]?.value;
    input.value = v ?? "";
    const flag = !isEdit && !!p && !carried?.[field] && (v == null || p[field].confidence < UNSURE);
    input.classList.toggle("unsure", flag);
    if (flag) unsure.push(field);
  };
  MAIN.forEach(set);
  if (training) PRIOR.forEach(set);
  $("in-time").value = toLocalInput(draft.takenAt);
  $("in-note").value = draft.note ?? "";

  if (isEdit) $("read-status").textContent = "";
  else if (p) {
    $("read-status").textContent = (carried ? "Main reading carried over from your last training photo. " : `Read in ${p.ms} ms. `) +
      (unsure.length ? `Please check the highlighted value${unsure.length > 1 ? "s" : ""}.` : "Check it matches the screen.");
  } else $("read-status").textContent = canvas ? "Type the values shown on the screen." : "Enter the reading.";
  updateWarnings();
  show("confirm");
  if (!p && !isEdit && !carried) $("in-sys").focus();
}

async function openEdit(id) {
  const r = await getReading(id);
  const canvas = r.image ? await blobToCanvas(r.image) : null;
  const photo = r.photo ? await blobToCanvas(r.photo) : null;
  openConfirm(r, canvas, photo);
}

const num = (id) => ($(id).value === "" ? null : parseInt($(id).value, 10));
function formValues() {
  return { sys: num("in-sys"), dia: num("in-dia"), pulse: num("in-pulse") };
}
function priorValues() {
  return { sys: num("in-prior_sys"), dia: num("in-prior_dia"), pulse: num("in-prior_pulse") };
}

function updateWarnings() {
  const w = sanityWarnings(formValues());
  if (state.draft?.training) w.push(...sanityWarnings(priorValues()).map((s) => `history ${s}`));
  $("form-warning").textContent = w.map((s) => `⚠ ${s}`).join(" · ");
}

async function save(e, next = false) {
  e?.preventDefault();
  const v = formValues();
  const takenAt = new Date($("in-time").value).getTime();
  if (v.sys == null || v.dia == null || Number.isNaN(takenAt)) return toast("Systolic, diastolic and time are required");
  const d = state.draft;
  const record = {
    ...d, ...v, takenAt,
    note: $("in-note").value.trim(),
    image: d.image ?? null,
    createdAt: d.createdAt ?? Date.now(),
  };
  if (d.training) {
    record.training = true;
    record.prior = priorValues();
    localStorage.setItem("bp-training-main", JSON.stringify(v));
  }
  if (d.predicted && d.id == null) {
    const pv = (f) => d.predicted[f]?.value ?? null;
    record.predicted = {
      sys: pv("sys"), dia: pv("dia"), pulse: pv("pulse"),
      prior_sys: pv("prior_sys"), prior_dia: pv("prior_dia"), prior_pulse: pv("prior_pulse"),
      modelTrainedAt: state.model?.meta?.trained_at ?? null,
    };
    record.modelCorrect = MAIN.every((f) => record.predicted[f] === v[f]);
  }
  await putReading(record);
  if (!record.training) {
    state.selectedDay = dayKey(new Date(takenAt));
    state.month = startOfMonth(new Date(takenAt));
  }
  await refresh();
  if (next) {
    toast("Saved. Next photo");
    return openCamera();
  }
  show("log");
  toast(record.training ? "Training photo saved"
    : record.modelCorrect === false ? "Saved. Your correction will help train the model." : "Saved");
}

async function remove() {
  const d = state.draft;
  if (d.id == null || !confirm(`Delete reading ${d.sys}/${d.dia}?`)) return;
  await deleteReading(d.id);
  await refresh();
  show("log");
  toast("Deleted");
}

// ---------- settings / export ----------
async function openSettings() {
  const r = state.readings;
  const withPhoto = r.filter((x) => x.image);
  const sessions = withPhoto.filter((x) => x.training).length;
  const predicted = r.filter((x) => x.predicted);
  const correct = predicted.filter((x) => x.modelCorrect).length;
  $("training-info").textContent =
    `${withPhoto.length} photo${withPhoto.length === 1 ? "" : "s"} with confirmed values` +
    (sessions ? ` (${sessions} from training sessions)` : "") + ". " +
    (predicted.length ? `The model read the main reading right on ${correct} of ${predicted.length}. ` : "") +
    "Export them to retrain the digit model on your computer.";
  $("btn-delete-train").disabled = !sessions;
  const m = state.model?.meta;
  $("model-info").textContent = !state.model
    ? "Not loaded. Readings must be typed in."
    : `Trained ${m.trained_at ? new Date(m.trained_at).toLocaleString() : "?"} on ${m.real_photos ?? 0} real photos` +
      (m.real_val_reading_acc != null ? `; read ${Math.round(m.real_val_reading_acc * 100)}% of held-out photos fully correctly.` : ".");
  let storage = "";
  if (navigator.storage?.estimate) {
    const est = await navigator.storage.estimate();
    const persisted = await navigator.storage.persisted?.();
    storage = `${(est.usage / 1e6).toFixed(1)} MB used. ` +
      (persisted ? "Storage is persistent." : "Storage is not marked persistent: the browser may clear it if space runs low. Install the app to the home screen to protect it.");
  }
  $("storage-info").textContent = `${state.log.length} readings in your log. ${storage}`;
  show("settings");
}

function csvCell(v) {
  const s = v == null ? "" : String(v);
  return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
}

async function exportCsv() {
  const rows = [["date", "time", "systolic", "diastolic", "pulse", "note", "source"]];
  for (const r of state.log) {
    const d = new Date(r.takenAt);
    rows.push([dayKey(d), `${pad(d.getHours())}:${pad(d.getMinutes())}`, r.sys, r.dia, r.pulse, r.note, r.image ? "photo" : "manual"]);
  }
  const blob = new Blob([rows.map((row) => row.map(csvCell).join(",")).join("\n") + "\n"], { type: "text/csv" });
  await shareOrDownload(blob, `bp-readings-${dayKey(new Date())}.csv`);
}

async function exportTraining() {
  const rs = state.readings.filter((r) => r.image || r.photo);
  if (!rs.length) return toast("No photos yet");
  const files = [];
  const cols = ["file", "corners", ...MAIN, ...PRIOR, "taken_at", "training",
    ...[...MAIN, ...PRIOR].map((f) => `predicted_${f}`)];
  const lines = [cols.join(",")];
  for (const r of rs) {
    // Prefer the whole photo + screen corners (retrains both models); else the straightened crop.
    const usePhoto = r.photo && r.corners;
    const name = `images/${r.createdAt}-${r.id}${usePhoto ? "-photo" : ""}.jpg`;
    files.push({ name, data: new Uint8Array(await (usePhoto ? r.photo : r.image).arrayBuffer()) });
    const corners = usePhoto ? r.corners.flat().map((v) => v.toFixed(1)).join(" ") : "";
    const p = r.predicted || {};
    const pr = r.prior || {};
    lines.push([name, corners, r.sys, r.dia, r.pulse, pr.sys, pr.dia, pr.pulse, new Date(r.takenAt).toISOString(),
      r.training ? 1 : 0, ...[...MAIN, ...PRIOR].map((f) => p[f])].map(csvCell).join(","));
  }
  files.push({ name: "labels.csv", data: new TextEncoder().encode(lines.join("\n") + "\n") });
  files.push({ name: "layout.json", data: new TextEncoder().encode(JSON.stringify(state.layout, null, 2)) });
  await shareOrDownload(makeZip(files), `bp-training-${dayKey(new Date())}.zip`);
}

async function deleteTrainingPhotos() {
  const rs = state.readings.filter((r) => r.training);
  if (!rs.length || !confirm(`Delete ${rs.length} training-session photos? Export them first if you haven't.`)) return;
  for (const r of rs) await deleteReading(r.id);
  await refresh();
  openSettings();
  toast("Training photos deleted");
}

// ---------- init ----------
async function init() {
  $("btn-capture").onclick = openCamera;
  $("photo-input").onchange = (e) => onPhoto(e.target.files[0]);
  $("btn-manual").onclick = () => openConfirm({ takenAt: Date.now(), training: state.training || undefined });
  $("btn-show-photo").onclick = () => {
    const c = $("photo-canvas");
    if (c.hidden && state.photoView) drawPhoto(state.photoView, state.draft?.corners); else c.hidden = true;
  };
  $("btn-retake").onclick = openCamera;
  $("btn-confirm-back").onclick = () => show("log");
  $("btn-delete").onclick = remove;
  $("reading-form").onsubmit = (e) => save(e);
  $("btn-save-next").onclick = () => {
    if ($("reading-form").reportValidity()) save(null, true);
  };
  $("training-toggle").onchange = (e) => setTraining(e.target.checked);
  $("btn-training-off").onclick = () => setTraining(false);
  $("btn-delete-train").onclick = deleteTrainingPhotos;
  setTraining(state.training);
  [...MAIN, ...PRIOR].map((f) => `in-${f}`).forEach((id) => $(id).addEventListener("input", (e) => {
    e.target.classList.remove("unsure");
    updateWarnings();
  }));
  $("btn-settings").onclick = openSettings;
  $("btn-settings-back").onclick = () => show("log");
  $("btn-export-csv").onclick = exportCsv;
  $("btn-export-train").onclick = exportTraining;
  $("btn-prev").onclick = () => { state.month = new Date(state.month.getFullYear(), state.month.getMonth() - 1, 1); renderCalendar(); };
  $("btn-next").onclick = () => { state.month = new Date(state.month.getFullYear(), state.month.getMonth() + 1, 1); renderCalendar(); };

  const getJson = (url) => fetch(url).then((r) => (r.ok ? r.json() : null)).catch(() => null);
  const [layout, weights, finder] = await Promise.all([getJson("layout.json"), getJson("model/weights.json"), getJson("model/finder.json")]);
  state.layout = layout;
  try { state.model = weights ? loadModel(weights) : null; } catch { state.model = null; }
  try { state.finder = finder ? loadFinder(finder) : null; } catch { state.finder = null; }

  await refresh();
  navigator.storage?.persist?.();
  if ("serviceWorker" in navigator) navigator.serviceWorker.register("sw.js").catch(() => {});
}

init();
