// On-device face tracking using the MediaPipe Face Mesh runtime + model that ship
// inside this app (public/mediapipe). Nothing is downloaded from a CDN.
import { N_POINTS } from './handles.js';

const BASE = import.meta.env.BASE_URL;

function loadScript(src) {
  return new Promise((resolve, reject) => {
    const s = document.createElement('script');
    s.src = src;
    s.onload = resolve;
    s.onerror = () => reject(new Error('Could not load ' + src));
    document.head.appendChild(s);
  });
}

export class Tracker {
  constructor() {
    this.fm = null;
    this.last = [];
    this.tracks = []; // smoothing state per face
  }

  async init() {
    await loadScript(`${BASE}mediapipe/face_mesh.js`);
    const fm = new window.FaceMesh({ locateFile: (file) => `${BASE}mediapipe/${file}` });
    fm.setOptions({
      maxNumFaces: 3,
      refineLandmarks: true,
      minDetectionConfidence: 0.5,
      minTrackingConfidence: 0.5,
      selfieMode: false,
    });
    fm.onResults((r) => { this.last = r.multiFaceLandmarks || []; });
    await fm.initialize();
    this.fm = fm;
  }

  /** Forget tracking state (used when switching between video and still photos). */
  reset() {
    this.tracks = [];
    try { this.fm.reset(); } catch (_) { /* older builds lack reset() */ }
  }

  /** Detect faces in a video frame / image. Returns arrays of {x,y} landmarks (normalised). */
  async detect(source, { smooth = true } = {}) {
    this.last = [];
    await this.fm.send({ image: source });
    const faces = this.last;
    return smooth ? this._smooth(faces) : faces;
  }

  _smooth(faces) {
    const prev = this.tracks;
    const used = new Set();
    const next = faces.map((lm) => {
      const c = lm[1];
      let best = -1, bd = 0.04; // max squared distance (normalised units) to be the "same" face
      prev.forEach((t, i) => {
        if (used.has(i)) return;
        const d = (t.c.x - c.x) ** 2 + (t.c.y - c.y) ** 2;
        if (d < bd) { bd = d; best = i; }
      });
      let out;
      if (best >= 0) {
        used.add(best);
        const t = prev[best];
        out = t.lm;
        for (let i = 0; i < N_POINTS; i++) {
          const sp = Math.hypot(lm[i].x - out[i].x, lm[i].y - out[i].y);
          const a = Math.min(0.9, 0.35 + sp * 40); // follow quickly when moving, steady when still
          out[i] = { x: out[i].x + (lm[i].x - out[i].x) * a, y: out[i].y + (lm[i].y - out[i].y) * a };
        }
      } else {
        out = new Array(N_POINTS);
        for (let i = 0; i < N_POINTS; i++) out[i] = { x: lm[i].x, y: lm[i].y };
      }
      return { lm: out, c: { x: out[1].x, y: out[1].y } };
    });
    this.tracks = next;
    return next.map((t) => t.lm);
  }
}
