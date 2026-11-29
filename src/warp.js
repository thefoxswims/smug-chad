// The "tough guy" face warp.
//
// How it works
//   1. From the tracked landmarks we build a face-aligned frame (u across the face, v down it, in
//      units of s = distance between the outer eye corners).
//   2. We pick ~100 control points (landmarks + a few synthetic points) and decide where each one
//      should move to: a boxy, wide jaw, a long, broad, flat chin, one eyebrow raised, the other
//      lowered, a one-sided smirk and a slight squint. Eyes, nose, lips and the upper face are pinned.
//      A ring of pinned anchors around the head keeps the background still.
//   3. A thin-plate spline is fitted to the *inverse* mapping (output position -> where to read the
//      original image), and sampled on a grid over the face. The renderer uploads that grid as a
//      texture and, for every output pixel, reads the camera image at the displaced position.
//   4. A soft shadow is painted under the new jaw line to sell the chiselled look.
//
// Everything is in source-image pixel space; mirroring for the selfie camera happens at display time.

export const GRID = 48;

export const DEFAULT_PARAMS = {
  intensity: 1.0,
  jaw: 1.0,
  chin: 1.0,
  brow: 1.0,
  smirk: 1.0,
  squint: 0.5,
  contour: 0.6,
  side: 1, // which side (as seen on screen) gets the raised brow and smirk: 1 = right, -1 = left
};

export const PRESETS = {
  Subtle: { intensity: 0.55, jaw: 1, chin: 1, brow: 0.9, smirk: 0.9, squint: 0.4, contour: 0.4 },
  'Tough guy': { intensity: 1, jaw: 1, chin: 1, brow: 1, smirk: 1, squint: 0.5, contour: 0.6 },
  Gigachad: { intensity: 1.35, jaw: 1.15, chin: 1.3, brow: 1.1, smirk: 1.1, squint: 0.7, contour: 0.85 },
};

// ---- landmark indices (MediaPipe Face Landmarker, 478 points). "R" = subject's right = image left.
// Jaw outline from the ear down to the chin, per side.
const JAW_R = [234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 152];
const JAW_L = [454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152];
const CORNER_K = 5;      // index in JAW_* of the jaw-angle landmark (136 / 365)
const CHINC_K = 8;       // index of the chin-corner landmark (176 / 400)

const PINNED = [
  // upper face oval + forehead
  10, 297, 389, 67, 162, 151,
  // nose
  168, 4, 2, 98, 327, 48, 278,
  // eyes (lids handled separately)
  33, 133, 263, 362,
  // lips
  0, 13, 14, 17, 84, 314, 78, 308,
  // cheeks
  50, 280, 117, 346, 205, 425,
];

// Brows, ordered inner -> outer, upper and lower edge.
const BROW = {
  R: { up: [107, 66, 105, 63, 70], lo: [55, 65, 52, 53, 46] },
  L: { up: [336, 296, 334, 293, 300], lo: [285, 295, 282, 283, 276] },
};
const ARCH = [0.45, 0.78, 1.0, 0.92, 0.65];   // how much each brow point lifts (inner -> outer)
const UPPER_LID = { R: [159, 157, 161], L: [386, 384, 388] };
const LOWER_LID = { R: [145], L: [374] };
// Mouth: corner, then upper/lower lip points near the corner, then the cheek above it.
const MOUTH = {
  R: { corner: 61, near: [40, 91], cheek: [207] },
  L: { corner: 291, near: [270, 321], cheek: [427] },
};
const CHIN_LINE = [18, 200, 199, 175];            // centre line from below the lip to the chin
const CHIN_SIDE = { R: [83, 201, 208, 171], L: [313, 421, 428, 396] };

const smooth01 = (x) => { const t = Math.min(1, Math.max(0, x)); return t * t * (3 - 2 * t); };
const lerp = (a, b, t) => a + (b - a) * t;

/**
 * @param pts    478 landmarks in pixels [{x,y}]
 * @param p      params
 * @param mirror whether the output will be shown mirrored (so "side" refers to the screen)
 * @param cache  optional object kept per tracked face; lets an unchanged face shape reuse its grid
 * @returns {frame:{O,ex,ey,s,ext}, field: Float32Array(GRID*GRID*4) of (du, dv, shade, 0) in face units}
 */
export function buildFace(pts, p, mirror, cache) {
  const a = pts[33], b = pts[263];
  const s = Math.hypot(b.x - a.x, b.y - a.y);
  if (!(s > 12)) return null;
  const ex = [(b.x - a.x) / s, (b.y - a.y) / s];
  const ey = [-ex[1], ex[0]];
  const O = [(a.x + b.x) / 2, (a.y + b.y) / 2];
  const toUV = (q) => {
    const dx = (q.x - O[0]) / s, dy = (q.y - O[1]) / s;
    return [dx * ex[0] + dy * ex[1], dx * ey[0] + dy * ey[1]];
  };
  const uv = (i) => toUV(pts[i]);

  const I = p.intensity;
  const J = I * p.jaw, C = I * p.chin, B = I * p.brow, M = I * p.smirk, Q = I * p.squint;
  // Which subject side gets the raised brow. ex points from image-left to image-right.
  // Screen-right == image-right unless mirrored. Subject's left (L landmarks) is image-right.
  const screenRight = p.side >= 0;
  const up = (screenRight !== !!mirror) ? 'L' : 'R';
  const down = up === 'L' ? 'R' : 'L';

  const ctrl = [];           // [u, v, du, dv] in face units
  const add = (i, du, dv) => { const [u, v] = uv(i); ctrl.push([u, v, du, dv]); };
  const seen = new Set();
  const addOnce = (i, du, dv) => { if (seen.has(i)) return; seen.add(i); add(i, du, dv); };

  // ---------------- jaw + chin ----------------
  const vMouth = uv(13)[1], vLip = uv(17)[1];
  const vChin = uv(152)[1];
  const E = 0.36 * C;                                          // how much longer the chin gets
  const jawTargets = {};                                       // landmark -> [u', v'] (for contour)
  for (const [side, list] of [['R', JAW_R], ['L', JAW_L]]) {
    const P = list.map(uv);
    const sg = Math.sign(P[0][0]) || (side === 'R' ? -1 : 1);
    const wEar = Math.abs(P[0][0]);
    // key points of the box-shaped target outline
    const corner = [sg * lerp(Math.abs(P[CORNER_K][0]), 0.95 * wEar, Math.min(1.3, J)),
      P[CORNER_K][1] + 0.5 * E + 0.05 * J];
    const chinC = [sg * lerp(Math.abs(P[CHINC_K][0]), 0.5 * wEar, Math.min(1.2, 0.5 * J + 0.5 * C)),
      lerp(P[CHINC_K][1], vChin + E - 0.04, Math.min(1.2, C))];
    const chinBottom = [P[10][0], vChin + E];
    const keys = [[0, P[0]], [CORNER_K, corner], [CHINC_K, chinC], [10, chinBottom]];
    const straight = 0.75 * Math.min(1, Math.max(J, C));
    for (let k = 1; k < 11; k++) {
      // find the segment this landmark sits in
      let seg = 0;
      while (seg < keys.length - 2 && k > keys[seg + 1][0]) seg++;
      const [k0, T0] = keys[seg], [k1, T1] = keys[seg + 1];
      // arc fraction along the original contour within the segment
      let total = 0, upto = 0;
      for (let m = k0; m < k1; m++) {
        const d = Math.hypot(P[m + 1][0] - P[m][0], P[m + 1][1] - P[m][1]);
        total += d; if (m < k) upto += d;
      }
      const f = total > 0 ? upto / total : 0;
      const d0 = [T0[0] - P[k0][0], T0[1] - P[k0][1]], d1 = [T1[0] - P[k1][0], T1[1] - P[k1][1]];
      const follow = [P[k][0] + lerp(d0[0], d1[0], f), P[k][1] + lerp(d0[1], d1[1], f)];
      const line = [lerp(T0[0], T1[0], f), lerp(T0[1], T1[1], f)];
      const tgt = [lerp(follow[0], line[0], straight), lerp(follow[1], line[1], straight)];
      jawTargets[list[k]] = tgt;
      addOnce(list[k], tgt[0] - P[k][0], tgt[1] - P[k][1]);
    }
    addOnce(list[0], 0, 0);

    // Neck / outside-of-jaw points: follow the jaw outward so the new jaw has room.
    for (let k = 2; k < 10; k += 2) {
      const q = P[k];
      const nx = q[0], ny = q[1] - 0.45;
      const nl = Math.hypot(nx, ny) || 1;
      const off = 0.22;
      const tgt = jawTargets[list[k]];
      const d = [tgt[0] - q[0], tgt[1] - q[1]];
      ctrl.push([q[0] + (nx / nl) * off, q[1] + (ny / nl) * off, d[0] * 0.85, d[1] * 0.85]);
    }

    // Lower-face interior on this side: drop + widen in proportion to the outline.
    CHIN_SIDE[side].forEach((i, n) => {
      const [u, v] = uv(i);
      const t = smooth01((v - vLip) / Math.max(0.05, vChin - vLip));
      const wide = (n + 1) / 4;
      addOnce(i, u * 0.25 * J * wide, E * (0.35 + 0.55 * t));
    });
  }
  // chin centre line: stretches below the lips
  for (const i of CHIN_LINE) {
    const v = uv(i)[1];
    addOnce(i, 0, E * smooth01((v - vLip) / Math.max(0.05, vChin - vLip)) * 0.95);
  }

  // ---------------- brows ----------------
  BROW[up].up.forEach((i, k) => addOnce(i, 0, -0.13 * B * ARCH[k]));
  BROW[up].lo.forEach((i, k) => addOnce(i, 0, -0.12 * B * ARCH[k]));
  const inward = (i) => -Math.sign(uv(i)[0]);
  BROW[down].up.forEach((i, k) => addOnce(i, inward(i) * 0.025 * B * (1 - k / 5), 0.035 * B * (1 - 0.3 * k / 4)));
  BROW[down].lo.forEach((i, k) => addOnce(i, inward(i) * 0.025 * B * (1 - k / 5), 0.03 * B * (1 - 0.3 * k / 4)));
  // eye lids: raised-brow eye opens a touch, the other narrows; both lower lids lift (squint)
  UPPER_LID[up].forEach((i) => addOnce(i, 0, -0.018 * B));
  UPPER_LID[down].forEach((i) => addOnce(i, 0, 0.012 * B + 0.012 * Q));
  for (const sd of ['R', 'L']) LOWER_LID[sd].forEach((i) => addOnce(i, 0, -0.022 * Q));

  // ---------------- smirk ----------------
  const mu = MOUTH[up];
  const cs = Math.sign(uv(mu.corner)[0]);
  addOnce(mu.corner, cs * 0.035 * M, -0.065 * M);
  mu.near.forEach((i) => addOnce(i, cs * 0.015 * M, -0.03 * M));
  mu.cheek.forEach((i) => addOnce(i, cs * 0.01 * M, -0.03 * M));
  const md = MOUTH[down];
  addOnce(md.corner, 0, 0.005 * M);
  md.near.forEach((i) => addOnce(i, 0, 0));

  // ---------------- pinned points ----------------
  for (const i of PINNED) addOnce(i, 0, 0);

  // ---------------- anchors: an ellipse around the head that never moves ----------------
  const { cy, rx, ry } = ANCHOR;
  const NA = 16;
  for (let k = 0; k < NA; k++) {
    const t = (k / NA) * Math.PI * 2;
    ctrl.push([Math.cos(t) * rx, cy + Math.sin(t) * ry, 0, 0]);
  }

  // ---------------- contour: the new jaw line, in face units ----------------
  const jawLine = [];
  for (const k of [3, 4, 5, 6, 7, 8, 9]) jawLine.push(jawTargets[JAW_R[k]]);
  jawLine.push([uv(152)[0], vChin + E]);
  for (const k of [9, 8, 7, 6, 5, 4, 3]) jawLine.push(jawTargets[JAW_L[k]]);
  const shadeAmt = p.contour * Math.min(1.4, I);

  // The grid lives in the face's own frame, so it only needs recomputing when the face's *shape*
  // (expression, head turn) or the settings change, not when the head merely moves or tilts.
  const frame = { O, ex, ey, s, ext: EXT };
  let field = null;
  if (cache && cache.field && cache.shadeAmt === shadeAmt && (sameCtrl(cache.ctrl, ctrl) || cache.fresh)) {
    // unchanged shape, or we recomputed on the previous frame: reuse (halves the cost while moving)
    field = cache.field;
    cache.fresh = false;
  } else {
    field = computeField(ctrl, jawLine, shadeAmt);
    if (!field) return null;
    if (cache) { cache.field = field; cache.ctrl = ctrl; cache.shadeAmt = shadeAmt; cache.fresh = true; }
  }
  return { frame, field };
}

// Extent of the grid in face units: [u0, v0, u1, v1]; covers the anchor ellipse with a margin.
const ANCHOR = { cy: 0.55, rx: 2.0, ry: 2.35 };
const EXT = [-ANCHOR.rx * 1.06, ANCHOR.cy - ANCHOR.ry * 1.06, ANCHOR.rx * 1.06, ANCHOR.cy + ANCHOR.ry * 1.06];

function sameCtrl(a, b) {
  if (!a || a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) {
    const x = a[i], y = b[i];
    if (Math.abs(x[0] - y[0]) > 0.006 || Math.abs(x[1] - y[1]) > 0.006 ||
        Math.abs(x[2] - y[2]) > 0.003 || Math.abs(x[3] - y[3]) > 0.003) return false;
  }
  return true;
}

function computeField(ctrl, jawLine, shadeAmt) {
  // Fit the inverse thin-plate spline: data sites are the *targets*, values are (source - target).
  const sites = [], vals = [], keys = new Set();
  for (const [u, v, du, dv] of ctrl) {
    const tu = u + du, tv = v + dv;
    const key = Math.round(tu * 300) + ',' + Math.round(tv * 300);
    if (keys.has(key)) continue;
    keys.add(key);
    sites.push([tu, tv]); vals.push([-du, -dv]);
  }
  const tps = fitTPS(sites, vals, 1e-4);
  if (!tps) return null;

  const { cy, rx, ry } = ANCHOR;
  const [u0, v0, u1, v1] = EXT;
  const field = new Float32Array(GRID * GRID * 4);
  for (let j = 0; j < GRID; j++) {
    const v = v0 + (v1 - v0) * (j / (GRID - 1));
    for (let i = 0; i < GRID; i++) {
      const u = u0 + (u1 - u0) * (i / (GRID - 1));
      // fade the field out at the anchor ellipse
      const r = Math.sqrt((u / rx) ** 2 + ((v - cy) / ry) ** 2);
      const win = 1 - smooth01((r - 0.9) / 0.14);
      if (win <= 0) continue;
      const o = (j * GRID + i) * 4;
      const d = evalTPS(tps, u, v);
      field[o] = d[0] * win;
      field[o + 1] = d[1] * win;
      if (shadeAmt > 0 && v > 0.3) field[o + 2] = jawShade(jawLine, u, v) * shadeAmt;
    }
  }
  return field;
}

// Soft shadow just outside (below) the new jaw line, strongest under the jaw corners and chin.
function jawShade(line, u, v) {
  let best = Infinity, below = false, along = 0;
  let acc = 0;
  const total = line.length - 1;
  for (let k = 0; k < total; k++) {
    const [ax, ay] = line[k], [bx, by] = line[k + 1];
    const vx = bx - ax, vy = by - ay;
    const L2 = vx * vx + vy * vy || 1e-6;
    const t = Math.min(1, Math.max(0, ((u - ax) * vx + (v - ay) * vy) / L2));
    const px = ax + vx * t, py = ay + vy * t;
    const d = Math.hypot(u - px, v - py);
    if (d < best) {
      best = d;
      // The line runs down the image-left side, along the chin, then up the image-right side
      // (v points down), so the outside of the jaw is where this cross product is positive.
      const cross = vx * (v - ay) - vy * (u - ax);
      below = cross > 0;
      along = (k + t) / total;
      acc = d;
    }
  }
  const sideFade = Math.sin(Math.PI * Math.min(1, Math.max(0, along))) ** 0.6; // fade near the ends
  if (below) {
    const w = 0.16;
    return 0.55 * sideFade * Math.exp(-((acc / w) ** 2)) + 0.25 * sideFade * Math.exp(-acc / 0.35);
  }
  // a thin, faint shadow just inside the jaw edge, for definition
  return 0.18 * sideFade * Math.exp(-((acc / 0.05) ** 2));
}

// ---------------- thin-plate spline ----------------
function U(r2) { return r2 > 1e-12 ? 0.5 * r2 * Math.log(r2) : 0; } // r^2 log r

function fitTPS(siteList, vals, lambda) {
  const sites = siteList;
  const n = sites.length, N = n + 3;
  const A = new Float64Array(N * N);
  const bx = new Float64Array(N), by = new Float64Array(N);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      const dx = sites[i][0] - sites[j][0], dy = sites[i][1] - sites[j][1];
      A[i * N + j] = U(dx * dx + dy * dy) + (i === j ? lambda : 0);
    }
    A[i * N + n] = 1; A[i * N + n + 1] = sites[i][0]; A[i * N + n + 2] = sites[i][1];
    A[n * N + i] = 1; A[(n + 1) * N + i] = sites[i][0]; A[(n + 2) * N + i] = sites[i][1];
    bx[i] = vals[i][0]; by[i] = vals[i][1];
  }
  if (!solve2(A, bx, by, N)) return null;
  const sx = new Float64Array(n), sy = new Float64Array(n);
  for (let i = 0; i < n; i++) { sx[i] = sites[i][0]; sy[i] = sites[i][1]; }
  return { sx, sy, wx: bx, wy: by, n };
}

function evalTPS(t, u, v) {
  const { sx, sy, wx, wy, n } = t;
  let x = wx[n] + wx[n + 1] * u + wx[n + 2] * v;
  let y = wy[n] + wy[n + 1] * u + wy[n + 2] * v;
  for (let i = 0; i < n; i++) {
    const dx = u - sx[i], dy = v - sy[i];
    const r2 = dx * dx + dy * dy;
    if (r2 > 1e-12) { const k = 0.5 * r2 * Math.log(r2); x += wx[i] * k; y += wy[i] * k; }
  }
  return [x, y];
}

// Gaussian elimination with partial pivoting, two right-hand sides, in place.
function solve2(A, b1, b2, N) {
  for (let c = 0; c < N; c++) {
    let piv = c, mx = Math.abs(A[c * N + c]);
    for (let r = c + 1; r < N; r++) { const v = Math.abs(A[r * N + c]); if (v > mx) { mx = v; piv = r; } }
    if (mx < 1e-12) return false;
    if (piv !== c) {
      for (let k = 0; k < N; k++) { const t = A[c * N + k]; A[c * N + k] = A[piv * N + k]; A[piv * N + k] = t; }
      let t = b1[c]; b1[c] = b1[piv]; b1[piv] = t;
      t = b2[c]; b2[c] = b2[piv]; b2[piv] = t;
    }
    const d = A[c * N + c];
    for (let r = c + 1; r < N; r++) {
      const f = A[r * N + c] / d;
      if (f === 0) continue;
      for (let k = c; k < N; k++) A[r * N + k] -= f * A[c * N + k];
      b1[r] -= f * b1[c]; b2[r] -= f * b2[c];
    }
  }
  for (let r = N - 1; r >= 0; r--) {
    let s1 = b1[r], s2 = b2[r];
    for (let k = r + 1; k < N; k++) { s1 -= A[r * N + k] * b1[k]; s2 -= A[r * N + k] * b2[k]; }
    b1[r] = s1 / A[r * N + r]; b2[r] = s2 / A[r * N + r];
  }
  return true;
}
