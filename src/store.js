// Saved photos live in this browser's IndexedDB, on the phone only.
const DB = 'smug-chad', STORE = 'photos';

function open() {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB, 1);
    req.onupgradeneeded = () => {
      if (!req.result.objectStoreNames.contains(STORE)) req.result.createObjectStore(STORE, { keyPath: 'id', autoIncrement: true });
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

async function run(mode, fn) {
  const db = await open();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE, mode);
    const req = fn(tx.objectStore(STORE));
    tx.oncomplete = () => { db.close(); resolve(req.result); };
    tx.onerror = tx.onabort = () => { db.close(); reject(tx.error); };
  });
}

export const addPhoto = (blob, thumb) => run('readwrite', (s) => s.add({ blob, thumb, created: Date.now() }));
export const getPhoto = (id) => run('readonly', (s) => s.get(id));
export const deletePhoto = (id) => run('readwrite', (s) => s.delete(id));
export const listPhotos = async () => (await run('readonly', (s) => s.getAll())).sort((a, b) => b.created - a.created);

export async function requestPersistence() {
  try { await navigator.storage?.persist?.(); } catch { /* not supported */ }
}

export function makeThumb(canvas, size = 320) {
  const r = size / Math.max(canvas.width, canvas.height);
  const c = document.createElement('canvas');
  c.width = Math.max(1, Math.round(canvas.width * r));
  c.height = Math.max(1, Math.round(canvas.height * r));
  c.getContext('2d').drawImage(canvas, 0, 0, c.width, c.height);
  return new Promise((res) => c.toBlob(res, 'image/jpeg', 0.8));
}
