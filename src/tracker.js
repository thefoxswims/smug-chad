// On-device face tracking with MediaPipe Face Landmarker. The runtime (public/mediapipe) and the
// model (public/models) are served by this app itself, so no image data or requests leave the phone.
import { FaceLandmarker, FilesetResolver } from '@mediapipe/tasks-vision';

const BASE = new URL(import.meta.env.BASE_URL, location.href).href.replace(/\/$/, '');

export const MAX_FACES = 3;

export class Tracker {
  constructor() {
    this.lm = null;
    this.mode = null;
    this.lastTs = 0;
    this.filters = [];
  }

  async init() {
    const fileset = await FilesetResolver.forVisionTasks(`${BASE}/mediapipe`);
    const opts = (delegate) => ({
      baseOptions: { modelAssetPath: `${BASE}/models/face_landmarker.task`, delegate },
      runningMode: 'IMAGE',
      numFaces: MAX_FACES,
      minFaceDetectionConfidence: 0.4,
      minFacePresenceConfidence: 0.4,
      minTrackingConfidence: 0.4,
    });
    try {
      this.lm = await FaceLandmarker.createFromOptions(fileset, opts('GPU'));
    } catch (e) {
      console.warn('GPU delegate unavailable, using CPU', e);
      this.lm = await FaceLandmarker.createFromOptions(fileset, opts('CPU'));
    }
    this.mode = 'IMAGE';
  }

  async setMode(mode) {
    if (this.mode === mode) return;
    await this.lm.setOptions({ runningMode: mode });
    this.mode = mode;
    this.filters = [];
  }

  /** Landmarks for a still image. Returns arrays of 478 {x,y} in pixels. */
  async detectImage(source, W, H) {
    await this.setMode('IMAGE');
    const r = this.lm.detect(source);
    return toPixels(r.faceLandmarks, W, H);
  }

  /** Landmarks for a video frame, smoothed over time to remove jitter. */
  detectVideo(video, W, H) {
    if (this.mode !== 'VIDEO') return [];
    let ts = performance.now();
    if (ts <= this.lastTs) ts = this.lastTs + 1;
    this.lastTs = ts;
    const r = this.lm.detectForVideo(video, ts);
    return this._smooth(toPixels(r.faceLandmarks, W, H), ts / 1000, W);
  }

  // One-Euro-style filter: heavy smoothing when still, light smoothing when moving.
  _smooth(faces, t, W) {
    const prev = this.filters;
    const used = new Set();
    const next = faces.map((pts) => {
      const c = pts[1];
      let best = -1, bd = (0.15 * W) ** 2;
      prev.forEach((f, i) => {
        if (used.has(i)) return;
        const d = (f.pts[1].x - c.x) ** 2 + (f.pts[1].y - c.y) ** 2;
        if (d < bd) { bd = d; best = i; }
      });
      if (best < 0) return { pts, t, v: 0 };
      used.add(best);
      const f = prev[best];
      const dt = Math.max(1e-3, t - f.t);
      // face-level speed (px/s) from the nose tip, smoothed
      const sp = Math.hypot(c.x - f.pts[1].x, c.y - f.pts[1].y) / dt;
      const v = f.v + (sp - f.v) * 0.5;
      const scale = Math.max(40, Math.hypot(pts[33].x - pts[263].x, pts[33].y - pts[263].y));
      const cutoff = 1.5 + 0.08 * (v / scale) * 60; // Hz
      const tau = 1 / (2 * Math.PI * cutoff);
      const a = 1 / (1 + tau / dt);
      const out = pts.map((p, i) => ({ x: f.pts[i].x + (p.x - f.pts[i].x) * a, y: f.pts[i].y + (p.y - f.pts[i].y) * a }));
      return { pts: out, t, v };
    });
    this.filters = next;
    return next.map((f) => f.pts);
  }
}

function toPixels(faces, W, H) {
  return (faces || []).map((f) => f.map((p) => ({ x: p.x * W, y: p.y * H })));
}
