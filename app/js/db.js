// IndexedDB storage for readings (values + the cropped display photo).
const DB_NAME = "bp-log";
const STORE = "readings";

let dbPromise;
function open() {
  dbPromise ??= new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, 1);
    req.onupgradeneeded = () => {
      const s = req.result.createObjectStore(STORE, { keyPath: "id", autoIncrement: true });
      s.createIndex("takenAt", "takenAt");
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
  return dbPromise;
}

async function run(mode, fn) {
  const db = await open();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE, mode);
    const req = fn(tx.objectStore(STORE));
    tx.oncomplete = () => resolve(req?.result);
    tx.onerror = () => reject(tx.error);
  });
}

/** Reading: {id?, takenAt (ms), sys, dia, pulse|null, note, image: Blob|null, predicted|null, createdAt} */
export const putReading = (r) => run("readwrite", (s) => s.put(r));
export const deleteReading = (id) => run("readwrite", (s) => s.delete(id));
export const getReading = (id) => run("readonly", (s) => s.get(id));
export async function allReadings() {
  const rows = await run("readonly", (s) => s.index("takenAt").getAll());
  return rows ?? [];
}
