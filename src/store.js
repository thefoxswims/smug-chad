// Local-only photo storage (IndexedDB). Nothing ever leaves the device.
const DB = 'smug-chad';
const STORE = 'photos';

function open() {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB, 1);
    req.onupgradeneeded = () => req.result.createObjectStore(STORE, { keyPath: 'id', autoIncrement: true });
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

async function tx(mode, fn) {
  const db = await open();
  return new Promise((resolve, reject) => {
    const t = db.transaction(STORE, mode);
    const res = fn(t.objectStore(STORE));
    t.oncomplete = () => { db.close(); resolve(res.result); };
    t.onerror = () => { db.close(); reject(t.error); };
  });
}

export const addPhoto = (blob, thumb) => tx('readwrite', (s) => s.add({ blob, thumb, created: Date.now() }));
export const getPhoto = (id) => tx('readonly', (s) => s.get(id));
export const deletePhoto = (id) => tx('readwrite', (s) => s.delete(id));
export const listPhotos = async () => (await tx('readonly', (s) => s.getAll())).sort((a, b) => b.created - a.created);

export async function requestPersistence() {
  try { if (navigator.storage?.persist) await navigator.storage.persist(); } catch (_) { /* ignore */ }
}

export function makeThumb(canvas, size = 320) {
  const r = size / Math.max(canvas.width, canvas.height);
  const c = document.createElement('canvas');
  c.width = Math.max(1, Math.round(canvas.width * r));
  c.height = Math.max(1, Math.round(canvas.height * r));
  c.getContext('2d').drawImage(canvas, 0, 0, c.width, c.height);
  return new Promise((res) => c.toBlob(res, 'image/jpeg', 0.8));
}
