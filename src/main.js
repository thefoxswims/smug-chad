import './style.css';
import { registerSW } from 'virtual:pwa-register';
import { Renderer } from './renderer.js';
import { Tracker } from './tracker.js';
import { computeFace, DEFAULT_PARAMS, PRESETS, N_POINTS, FACE_OVAL, RING1, RING2 } from './handles.js';
import { addPhoto, getPhoto, deletePhoto, listPhotos, makeThumb, requestPersistence } from './store.js';

registerSW({ immediate: true });

const $ = (id) => document.getElementById(id);
const app = $('app'), stage = $('stage'), video = $('cam');

// ---------- state ----------
let renderer, tracker;
let mode = 'camera';            // 'camera' | 'photo'
let facing = localStorage.getItem('facing') || 'user';
let mirror = facing === 'user';
let stream = null;
let loopToken = 0;
let captureRequested = false;
let started = false;
let photo = null;               // { source, W, H, landmarks }
let params = { ...DEFAULT_PARAMS, ...safeJSON(localStorage.getItem('params')) };

function safeJSON(s) { try { return JSON.parse(s) || {}; } catch (_) { return {}; } }

// ---------- helpers ----------
let toastTimer;
function toast(msg, ms = 2200) {
  const t = $('toast');
  t.textContent = msg; t.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { t.hidden = true; }, ms);
}
const nextFrame = () => new Promise((r) => requestAnimationFrame(r));
const canvasBlob = (c, type = 'image/jpeg', q = 0.92) => new Promise((res) => c.toBlob(res, type, q));

function drawFrame(source, W, H, landmarks) {
  const faces = landmarks.map((lm) => computeFace(lm, W, H, params, mirror)).filter(Boolean);
  renderer.render(source, W, H, faces, { mirror, smooth: params.smooth });
  drawDebug(W, H, faces);
  return faces.length;
}

// ---------- debug view (landmarks, displacement vectors, influence regions) ----------
let debugOn = false;
const FEATURE_COLOURS = { eyes: '#4da3ff', mouth: '#ff5ca8', cheeks: '#ffb347', brows: '#b388ff' };
function drawDebug(W, H, faces) {
  const cv = $('dbg');
  if (!debugOn) { if (cv.width) { cv.width = 0; } return; }
  if (cv.width !== W || cv.height !== H) { cv.width = W; cv.height = H; }
  const g = cv.getContext('2d');
  g.clearRect(0, 0, W, H);
  const X = (x) => (mirror ? W - x : x);
  const r = Math.max(1.5, W / 450);
  for (const f of faces) {
    // jaw / chin influence regions (shaded dots)
    for (let i = 0; i < RING2; i++) {
      const a = f.jawW[i], c = f.chinW[i];
      if (a > 0.02) { g.fillStyle = `rgba(255,70,70,${0.35 * a})`; g.beginPath(); g.arc(X(f.pos[i * 2]), f.pos[i * 2 + 1], r * 5, 0, 7); g.fill(); }
      if (c > 0.02) { g.fillStyle = `rgba(80,255,120,${0.35 * c})`; g.beginPath(); g.arc(X(f.pos[i * 2]), f.pos[i * 2 + 1], r * 3, 0, 7); g.fill(); }
    }
    // nudge influence radii
    g.lineWidth = r * 0.8;
    for (const n of f.nudges) {
      g.strokeStyle = FEATURE_COLOURS[n.f] || '#fff';
      g.beginPath(); g.arc(X(n.c[0]), n.c[1], n.r, 0, 7); g.stroke();
    }
    // outer rings and oval
    g.strokeStyle = '#7fffd4'; g.lineWidth = r;
    for (const base of [0, RING1, RING2]) {
      g.beginPath();
      for (let k = 0; k <= FACE_OVAL.length; k++) {
        const i = base === 0 ? FACE_OVAL[k % FACE_OVAL.length] : base + (k % FACE_OVAL.length);
        const x = X(f.pos[i * 2]), y = f.pos[i * 2 + 1];
        k ? g.lineTo(x, y) : g.moveTo(x, y);
      }
      g.stroke();
    }
    // displacement vectors: original point -> warped point
    g.strokeStyle = '#ffe14d'; g.lineWidth = r * 0.8;
    g.beginPath();
    for (let i = 0; i < RING2; i++) {
      const dx = f.pos[i * 2] - f.src[i * 2], dy = f.pos[i * 2 + 1] - f.src[i * 2 + 1];
      if (Math.hypot(dx, dy) < 1.5) continue;
      g.moveTo(X(f.src[i * 2]), f.src[i * 2 + 1]); g.lineTo(X(f.pos[i * 2]), f.pos[i * 2 + 1]);
    }
    g.stroke();
    // original (green) and transformed (red) landmarks
    g.fillStyle = '#39ff14';
    for (let i = 0; i < N_POINTS; i++) { g.fillRect(X(f.src[i * 2]) - r / 2, f.src[i * 2 + 1] - r / 2, r, r); }
    g.fillStyle = '#ff3355';
    for (let i = 0; i < N_POINTS; i++) { g.fillRect(X(f.pos[i * 2]) - r / 2, f.pos[i * 2 + 1] - r / 2, r, r); }
  }
}

// ---------- camera ----------
function stopCamera() {
  loopToken++;
  if (stream) { stream.getTracks().forEach((t) => t.stop()); stream = null; }
  video.srcObject = null;
}

async function startCamera() {
  stopCamera();
  const portrait = innerHeight >= innerWidth;
  stream = await navigator.mediaDevices.getUserMedia({
    audio: false,
    video: {
      facingMode: { ideal: facing },
      width: { ideal: portrait ? 720 : 1280 },
      height: { ideal: portrait ? 1280 : 720 },
    },
  });
  const s = stream.getVideoTracks()[0].getSettings();
  mirror = s.facingMode ? s.facingMode === 'user' : facing === 'user';
  video.srcObject = stream;
  await video.play();
  setMode('camera');
  tracker.reset();
  runLoop(++loopToken);
}

async function runLoop(token) {
  while (token === loopToken) {
    if (video.readyState >= 2 && video.videoWidth) {
      let lms = [];
      try { lms = await tracker.detect(video); } catch (e) { console.warn(e); }
      if (token !== loopToken) break;
      const W = video.videoWidth, H = video.videoHeight;
      const n = drawFrame(video, W, H, lms);
      $('hint').hidden = n > 0;
      if (captureRequested) {
        captureRequested = false;
        const blob = await canvasBlob(stage);       // grab right after drawing
        savePhotoBlob(blob);
      }
    }
    await nextFrame();
  }
}

// ---------- saving / sharing ----------
async function savePhotoBlob(blob) {
  if (!blob) return toast('Could not save photo');
  try {
    const thumb = await makeThumb(stage);
    await addPhoto(blob, thumb);
    requestPersistence();
    toast('Saved on this phone');
    refreshBadge();
  } catch (e) {
    console.error(e);
    toast('Saving failed — storage may be full');
  }
}

async function shareBlob(blob, name = 'smug-chad.jpg') {
  const file = new File([blob], name, { type: blob.type || 'image/jpeg' });
  if (navigator.canShare?.({ files: [file] })) {
    try { await navigator.share({ files: [file], title: 'Smug Chad' }); } catch (_) { /* cancelled */ }
  } else {
    download(blob, name);
  }
}

function download(blob, name = 'smug-chad.jpg') {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url; a.download = name;
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 4000);
}

// ---------- photo (import) mode ----------
function setMode(m) { mode = m; app.dataset.mode = m; $('hint').hidden = true; }

function renderPhoto() {
  if (!photo) return;
  drawFrame(photo.source, photo.W, photo.H, photo.landmarks);
}

async function openPhotoFile(file) {
  if (!file) return;
  stopCamera();
  setMode('photo');
  $('splash').hidden = true;
  started = true;
  toast('Finding faces…', 8000);
  try {
    const bmp = await createImageBitmap(file, { imageOrientation: 'from-image' });
    const r = Math.min(1, 2048 / Math.max(bmp.width, bmp.height));
    const W = Math.round(bmp.width * r), H = Math.round(bmp.height * r);
    const c = document.createElement('canvas');
    c.width = W; c.height = H;
    c.getContext('2d').drawImage(bmp, 0, 0, W, H);
    bmp.close?.();
    tracker.reset();
    let lms = await tracker.detect(c, { smooth: false });
    if (!lms.length) lms = await tracker.detect(c, { smooth: false });
    photo = { source: c, W, H, landmarks: lms };
    mirror = false;
    renderPhoto();
    toast(lms.length ? 'Tweak the effect with the sliders ⚙' : 'No face found — try a clearer, front-facing photo', 3500);
  } catch (e) {
    console.error(e);
    toast('Could not open that image');
    backToCamera();
  }
}

async function backToCamera() {
  photo = null;
  try { await startCamera(); } catch (e) { cameraError(e); }
}

function cameraError(e) {
  console.warn(e);
  setMode('photo');
  $('hint').textContent = 'Camera unavailable — tap the photo button to choose a picture';
  toast('Camera unavailable. You can still choose a photo.', 3500);
}

// ---------- sliders ----------
const SLIDERS = [
  ['intensity', 'Overall', 0, 2],
  ['jaw', 'Jaw', 0, 2],
  ['chin', 'Chin', 0, 2],
  ['mouth', 'Mouth / smirk', 0, 2],
  ['brows', 'Eyebrows', 0, 2],
  ['cheeks', 'Cheeks', 0, 2],
  ['eyes', 'Squint', 0, 2],
  ['asym', 'Asymmetry', -1, 1],
  ['smooth', 'Skin smoothing', 0, 1],
];

function applyParams(next) {
  params = { ...DEFAULT_PARAMS, ...next };
  localStorage.setItem('params', JSON.stringify(params));
  buildSliders();
  if (mode === 'photo') renderPhoto();
}

function buildSliders() {
  const pr = $('presets');
  if (!pr.childElementCount) {
    for (const [name, vals] of Object.entries(PRESETS)) {
      const b = document.createElement('button');
      b.textContent = name;
      b.addEventListener('click', () => applyParams({ ...params, ...vals }));
      pr.appendChild(b);
    }
  }
  const box = $('sliders');
  box.innerHTML = '';
  for (const [key, label, min, max] of SLIDERS) {
    const row = document.createElement('div');
    row.className = 'row';
    const l = document.createElement('label'); l.textContent = label; l.htmlFor = 's-' + key;
    const input = document.createElement('input');
    input.type = 'range'; input.id = 's-' + key; input.min = min; input.max = max; input.step = 0.01;
    input.value = params[key];
    input.addEventListener('input', () => {
      params[key] = parseFloat(input.value);
      localStorage.setItem('params', JSON.stringify(params));
      if (mode === 'photo') renderPhoto();
    });
    row.append(l, input);
    box.appendChild(row);
  }
}

// ---------- gallery ----------
const urls = [];
function trackURL(blob) { const u = URL.createObjectURL(blob); urls.push(u); return u; }
function freeURLs() { urls.splice(0).forEach((u) => URL.revokeObjectURL(u)); }

async function refreshBadge() {
  const items = await listPhotos().catch(() => []);
  const el = $('gallery-thumb');
  $('btn-gallery').classList.toggle('empty', !items.length);
  if (el.dataset.url) URL.revokeObjectURL(el.dataset.url);
  if (items.length) {
    const u = URL.createObjectURL(items[0].thumb || items[0].blob);
    el.dataset.url = u; el.style.backgroundImage = `url(${u})`;
  } else { el.style.backgroundImage = ''; el.dataset.url = ''; }
}

async function openGallery() {
  const items = await listPhotos();
  const grid = $('grid');
  freeURLs();
  grid.innerHTML = '';
  $('empty').hidden = items.length > 0;
  for (const it of items) {
    const b = document.createElement('button');
    b.style.backgroundImage = `url(${trackURL(it.thumb || it.blob)})`;
    b.setAttribute('aria-label', 'Open photo');
    b.addEventListener('click', () => openViewer(it.id));
    grid.appendChild(b);
  }
  $('gallery').hidden = false;
}

let viewing = null;
async function openViewer(id) {
  const it = await getPhoto(id);
  if (!it) return;
  viewing = it;
  $('viewer-img').src = trackURL(it.blob);
  $('viewer').hidden = false;
}

// ---------- wiring ----------
function wire() {
  $('btn-shutter').addEventListener('click', () => {
    if (mode !== 'camera') return;
    captureRequested = true;
    const f = $('flash'); f.classList.remove('go'); void f.offsetWidth; f.classList.add('go');
  });
  $('btn-flip').addEventListener('click', async () => {
    facing = facing === 'user' ? 'environment' : 'user';
    localStorage.setItem('facing', facing);
    try { await startCamera(); } catch (e) { cameraError(e); }
  });
  const pick = () => $('file').click();
  $('btn-import').addEventListener('click', pick);
  $('btn-splash-import').addEventListener('click', pick);
  $('file').addEventListener('change', (e) => { const f = e.target.files[0]; e.target.value = ''; openPhotoFile(f); });

  $('btn-back').addEventListener('click', backToCamera);
  $('btn-save').addEventListener('click', async () => {
    if (!photo) return;
    renderPhoto();
    await savePhotoBlob(await canvasBlob(stage));
  });
  $('btn-share').addEventListener('click', async () => {
    if (!photo) return;
    renderPhoto();
    shareBlob(await canvasBlob(stage));
  });

  $('btn-tune').addEventListener('click', () => { $('panel').hidden = !$('panel').hidden; });
  $('btn-reset').addEventListener('click', () => applyParams({}));
  $('btn-debug').addEventListener('click', () => {
    debugOn = !debugOn;
    $('btn-debug').textContent = 'Debug view: ' + (debugOn ? 'on' : 'off');
    if (mode === 'photo') renderPhoto();
  });

  $('btn-gallery').addEventListener('click', openGallery);
  $('gallery-close').addEventListener('click', () => { $('gallery').hidden = true; freeURLs(); });
  $('v-close').addEventListener('click', () => { $('viewer').hidden = true; viewing = null; });
  $('v-share').addEventListener('click', () => viewing && shareBlob(viewing.blob, `smug-chad-${viewing.id}.jpg`));
  $('v-download').addEventListener('click', () => viewing && download(viewing.blob, `smug-chad-${viewing.id}.jpg`));
  $('v-delete').addEventListener('click', async () => {
    if (!viewing || !confirm('Delete this photo from your phone?')) return;
    await deletePhoto(viewing.id);
    $('viewer').hidden = true; viewing = null;
    await openGallery(); refreshBadge();
  });

  // Release the camera whenever the app isn't visible.
  document.addEventListener('visibilitychange', async () => {
    if (document.hidden) { if (mode === 'camera') stopCamera(); }
    else if (mode === 'camera' && started) { try { await startCamera(); } catch (e) { cameraError(e); } }
  });
}

async function begin() {
  $('splash').hidden = true;
  started = true;
  localStorage.setItem('seen', '1');
  try { await startCamera(); } catch (e) { cameraError(e); }
}

async function boot() {
  buildSliders();
  wire();
  refreshBadge();
  try {
    renderer = new Renderer(stage);
  } catch (e) {
    $('splash-error').hidden = false;
    $('splash-error').textContent = 'This browser cannot run the filter: ' + e.message;
    $('btn-start').textContent = 'Not supported';
    return;
  }
  tracker = new Tracker();
  try {
    await tracker.init();
  } catch (e) {
    console.error(e);
    $('splash-error').hidden = false;
    $('splash-error').textContent = 'Could not load the face model: ' + e.message;
    $('btn-start').textContent = 'Failed to load';
    return;
  }
  const btn = $('btn-start');
  btn.disabled = false;
  btn.textContent = 'Start camera';
  btn.addEventListener('click', begin);
  if (localStorage.getItem('seen')) begin();   // returning users skip the splash
}

boot();
