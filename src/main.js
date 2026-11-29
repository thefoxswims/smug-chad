import './style.css';
import { registerSW } from 'virtual:pwa-register';
import { Renderer } from './renderer.js';
import { Tracker } from './tracker.js';
import { buildFace, DEFAULT_PARAMS, PRESETS } from './warp.js';
import { addPhoto, getPhoto, deletePhoto, listPhotos, makeThumb, requestPersistence } from './store.js';

registerSW({ immediate: true });

const $ = (id) => document.getElementById(id);
const app = $('app'), stage = $('stage'), video = $('cam');
const MAX_PHOTO_SIDE = 2048;

let renderer, tracker;
let mode = 'none';                       // 'none' | 'camera' | 'photo'
let facing = localStorage.getItem('facing') || 'user';
let mirror = false;
let stream = null, loopId = 0;
let captureNext = false;
let comparing = false;
let photo = null;                         // { canvas, W, H, faces: landmarks[] }
let params = loadParams();

function loadParams() {
  try { return { ...DEFAULT_PARAMS, ...JSON.parse(localStorage.getItem('params2') || '{}') }; }
  catch { return { ...DEFAULT_PARAMS }; }
}
const saveParams = () => localStorage.setItem('params2', JSON.stringify(params));

// ---------------- helpers ----------------
let toastTimer;
function toast(msg, ms = 2400) {
  const t = $('toast');
  t.textContent = msg; t.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { t.hidden = true; }, ms);
}
const toBlob = (c) => new Promise((res) => c.toBlob(res, 'image/jpeg', 0.92));
function setMode(m) { mode = m; app.dataset.mode = m; $('hint').hidden = true; }

/** Run the warp for every face and draw. Returns the number of faces drawn. */
const caches = [{}, {}, {}];   // per-face grid caches (live camera only)
function draw(source, W, H, landmarks, useCache = false) {
  const faces = comparing ? [] : landmarks.map((pts, i) => buildFace(pts, params, mirror, useCache ? caches[i] : null)).filter(Boolean);
  renderer.render(source, W, H, faces, mirror);
  return landmarks.length;
}

// ---------------- camera ----------------
function stopCamera() {
  loopId++;
  if (video.cancelVideoFrameCallback && video._vfc) video.cancelVideoFrameCallback(video._vfc);
  stream?.getTracks().forEach((t) => t.stop());
  stream = null;
  video.srcObject = null;
}

async function startCamera() {
  stopCamera();
  if (!navigator.mediaDevices?.getUserMedia) throw new Error('Camera API not available (the page must be served over HTTPS)');
  const portrait = innerHeight >= innerWidth;
  stream = await navigator.mediaDevices.getUserMedia({
    audio: false,
    video: { facingMode: { ideal: facing }, width: { ideal: portrait ? 720 : 1280 }, height: { ideal: portrait ? 1280 : 720 } },
  });
  const settings = stream.getVideoTracks()[0].getSettings();
  mirror = settings.facingMode ? settings.facingMode === 'user' : facing === 'user';
  video.srcObject = stream;
  await video.play();
  await tracker.setMode('VIDEO');
  photo = null;
  setMode('camera');
  const id = ++loopId;
  const tick = () => {
    if (id !== loopId) return;
    if (video.readyState >= 2 && video.videoWidth) {
      const W = video.videoWidth, H = video.videoHeight;
      let lms = [];
      try { lms = tracker.detectVideo(video, W, H); } catch (e) { console.warn(e); }
      const n = draw(video, W, H, lms, true);
      $('hint').hidden = n > 0 || comparing;
      if (captureNext) { captureNext = false; capture(); }
    }
    schedule();
  };
  const schedule = () => {
    if (video.requestVideoFrameCallback) video._vfc = video.requestVideoFrameCallback(tick);
    else requestAnimationFrame(tick);
  };
  schedule();
}

async function capture() {
  const blob = await toBlob(stage);
  await saveBlob(blob);
}

function cameraFailed(e) {
  console.warn(e);
  stopCamera();
  photo = null;
  setMode('none');
  $('splash').hidden = false;
  $('splash-error').hidden = false;
  $('splash-error').textContent = e?.name === 'NotAllowedError'
    ? 'Camera permission was refused. You can still choose a photo.'
    : 'Camera unavailable. You can still choose a photo.';
}

// ---------------- photos ----------------
async function openPhoto(file) {
  if (!file) return;
  stopCamera();
  $('splash').hidden = true;
  setMode('photo');
  toast('Finding faces…', 10000);
  try {
    const bmp = await createImageBitmap(file, { imageOrientation: 'from-image' });
    const maxTex = renderer.gl.getParameter(renderer.gl.MAX_TEXTURE_SIZE);
    const r = Math.min(1, Math.min(MAX_PHOTO_SIDE, maxTex) / Math.max(bmp.width, bmp.height));
    const W = Math.round(bmp.width * r), H = Math.round(bmp.height * r);
    const canvas = document.createElement('canvas');
    canvas.width = W; canvas.height = H;
    canvas.getContext('2d').drawImage(bmp, 0, 0, W, H);
    bmp.close?.();
    const faces = await tracker.detectImage(canvas, W, H);
    photo = { canvas, W, H, faces };
    mirror = false;
    renderPhoto();
    toast(faces.length ? `Tough guy mode: ${faces.length} face${faces.length > 1 ? 's' : ''}. Tweak it with ⚙` : 'No face found — try a clearer, front-on photo', 3500);
    $('hint').hidden = faces.length > 0;
  } catch (e) {
    console.error(e);
    toast('Could not open that image');
  }
}

function renderPhoto() {
  if (photo) draw(photo.canvas, photo.W, photo.H, photo.faces);
}

// ---------------- save / share ----------------
async function saveBlob(blob) {
  if (!blob) return toast('Could not save the photo');
  try {
    await addPhoto(blob, await makeThumb(stage));
    requestPersistence();
    toast('Saved on this phone');
    refreshBadge();
  } catch (e) {
    console.error(e);
    toast('Saving failed — storage may be full');
  }
}

async function share(blob, name = 'smug-chad.jpg') {
  const file = new File([blob], name, { type: 'image/jpeg' });
  if (navigator.canShare?.({ files: [file] })) {
    try { await navigator.share({ files: [file] }); } catch { /* cancelled */ }
  } else download(blob, name);
}

function download(blob, name = 'smug-chad.jpg') {
  const url = URL.createObjectURL(blob);
  const a = Object.assign(document.createElement('a'), { href: url, download: name });
  document.body.append(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 5000);
}

// ---------------- settings panel ----------------
const SLIDERS = [
  ['intensity', 'Overall', 0, 2],
  ['jaw', 'Jaw', 0, 2],
  ['chin', 'Chin', 0, 2],
  ['brow', 'Brow arch', 0, 2],
  ['browDark', 'Bold brows', 0, 1.5],
  ['smirk', 'Smirk', 0, 2],
  ['squint', 'Squint', 0, 2],
  ['contour', 'Shading', 0, 1.5],
];

function syncPanel() {
  for (const [key] of SLIDERS) {
    const input = $('s-' + key);
    input.value = params[key];
    input.nextElementSibling.textContent = Math.round(params[key] * 100);
  }
  for (const b of $('presets').children) {
    const pr = PRESETS[b.textContent];
    b.classList.toggle('on', Object.entries(pr).every(([k, v]) => Math.abs(params[k] - v) < 1e-3));
  }
  for (const b of $('side').children) b.classList.toggle('on', Number(b.dataset.side) === Math.sign(params.side));
}

function changed() {
  saveParams();
  syncPanel();
  if (mode === 'photo') renderPhoto();
}

function buildPanel() {
  for (const name of Object.keys(PRESETS)) {
    const b = document.createElement('button');
    b.textContent = name;
    b.addEventListener('click', () => { params = { ...params, ...PRESETS[name] }; changed(); });
    $('presets').append(b);
  }
  for (const [key, label, min, max] of SLIDERS) {
    const row = document.createElement('div');
    row.className = 'slider';
    row.innerHTML = `<label for="s-${key}">${label}</label><input id="s-${key}" type="range" min="${min}" max="${max}" step="0.01"><output></output>`;
    row.querySelector('input').addEventListener('input', (e) => { params[key] = parseFloat(e.target.value); changed(); });
    $('sliders').append(row);
  }
  for (const b of $('side').children) b.addEventListener('click', () => { params.side = Number(b.dataset.side); changed(); });
  $('btn-reset').addEventListener('click', () => { params = { ...DEFAULT_PARAMS }; changed(); });
  syncPanel();
}

// ---------------- gallery ----------------
const urls = [];
const url = (blob) => { const u = URL.createObjectURL(blob); urls.push(u); return u; };
const freeUrls = () => urls.splice(0).forEach((u) => URL.revokeObjectURL(u));

async function refreshBadge() {
  const items = await listPhotos().catch(() => []);
  const el = $('gallery-thumb');
  $('btn-gallery').classList.toggle('empty', !items.length);
  if (el.dataset.url) URL.revokeObjectURL(el.dataset.url);
  el.dataset.url = items.length ? URL.createObjectURL(items[0].thumb || items[0].blob) : '';
  el.style.backgroundImage = el.dataset.url ? `url(${el.dataset.url})` : '';
}

async function openGallery() {
  const items = await listPhotos();
  freeUrls();
  const grid = $('grid');
  grid.replaceChildren();
  $('empty').hidden = items.length > 0;
  for (const it of items) {
    const b = document.createElement('button');
    b.style.backgroundImage = `url(${url(it.thumb || it.blob)})`;
    b.setAttribute('aria-label', 'Open photo');
    b.addEventListener('click', () => openViewer(it.id));
    grid.append(b);
  }
  $('gallery').hidden = false;
}

let viewing = null;
async function openViewer(id) {
  viewing = await getPhoto(id);
  if (!viewing) return;
  $('viewer-img').src = url(viewing.blob);
  $('viewer').hidden = false;
}

// ---------------- wiring ----------------
function wire() {
  $('btn-start').addEventListener('click', async () => {
    $('splash').hidden = true;
    try { await startCamera(); } catch (e) { cameraFailed(e); }
  });
  const pick = () => $('file').click();
  $('btn-splash-import').addEventListener('click', pick);
  $('btn-import').addEventListener('click', pick);
  $('file').addEventListener('change', (e) => { const f = e.target.files[0]; e.target.value = ''; openPhoto(f); });

  $('btn-shutter').addEventListener('click', () => {
    captureNext = true;
    const f = $('flash'); f.classList.remove('go'); void f.offsetWidth; f.classList.add('go');
  });
  $('btn-flip').addEventListener('click', async () => {
    facing = facing === 'user' ? 'environment' : 'user';
    localStorage.setItem('facing', facing);
    try { await startCamera(); } catch (e) { cameraFailed(e); }
  });
  $('btn-back').addEventListener('click', async () => {
    photo = null;
    try { await startCamera(); } catch (e) { cameraFailed(e); }
  });
  $('btn-save').addEventListener('click', async () => { if (photo) { renderPhoto(); await saveBlob(await toBlob(stage)); } });
  $('btn-share').addEventListener('click', async () => { if (photo) { renderPhoto(); share(await toBlob(stage)); } });

  $('btn-tune').addEventListener('click', () => {
    const p = $('panel'); p.hidden = !p.hidden;
    $('btn-tune').setAttribute('aria-expanded', String(!p.hidden));
  });

  // press and hold to compare with the original
  const hold = (on) => {
    if (comparing === on) return;
    comparing = on;
    $('compare-tag').hidden = !on;
    if (mode === 'photo') renderPhoto();
  };
  stage.addEventListener('pointerdown', (e) => { $('panel').hidden = true; hold(true); stage.setPointerCapture(e.pointerId); });
  for (const ev of ['pointerup', 'pointercancel', 'lostpointercapture']) stage.addEventListener(ev, () => hold(false));
  stage.addEventListener('contextmenu', (e) => e.preventDefault());

  $('btn-gallery').addEventListener('click', openGallery);
  $('gallery-close').addEventListener('click', () => { $('gallery').hidden = true; freeUrls(); });
  $('v-close').addEventListener('click', () => { $('viewer').hidden = true; viewing = null; });
  $('v-share').addEventListener('click', () => viewing && share(viewing.blob, `smug-chad-${viewing.id}.jpg`));
  $('v-download').addEventListener('click', () => viewing && download(viewing.blob, `smug-chad-${viewing.id}.jpg`));
  $('v-delete').addEventListener('click', async () => {
    if (!viewing || !confirm('Delete this photo from your phone?')) return;
    await deletePhoto(viewing.id);
    $('viewer').hidden = true; viewing = null;
    await openGallery(); refreshBadge();
  });

  // Let go of the camera while the app is in the background.
  document.addEventListener('visibilitychange', async () => {
    if (mode !== 'camera') return;
    if (document.hidden) stopCamera();
    else { try { await startCamera(); } catch (e) { cameraFailed(e); } }
  });
}

async function boot() {
  buildPanel();
  wire();
  refreshBadge();
  const fail = (msg) => {
    $('splash-error').hidden = false;
    $('splash-error').textContent = msg;
    $('btn-start').textContent = 'Unavailable';
  };
  try { renderer = new Renderer(stage); } catch (e) { return fail('This browser cannot run the filter: ' + e.message); }
  tracker = new Tracker();
  try { await tracker.init(); } catch (e) { console.error(e); return fail('Could not load the face model: ' + (e.message || e)); }
  $('btn-start').disabled = false;
  $('btn-start').textContent = 'Open camera';
  $('btn-splash-import').disabled = false;
  window.__ready = true;
}

boot();
