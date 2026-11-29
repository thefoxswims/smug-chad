// The "tough guy" face warp.
//
// How it works
//   1. From the tracked landmarks we build a face-aligned frame (u across the face, v down it, in
//      units of s = distance between the outer eye corners; origin between the eyes).
//   2. We decide where ~110 control points should move to. The shape was measured from a real
//      before/after of the Snapchat lens: the whole lower face becomes a box as wide as the cheeks,
//      with jaw corners below the original chin, a long chin with a broad flat bottom and a thick
//      neck; both brows are pulled into a hard arch (inner ends down, outer ends up); the upper
//      lids drop into a hooded squint; the mouth widens with one corner pulled up into a smirk.
//      Eyes, nose and forehead are pinned and a ring of anchors keeps the background still.
//   3. A thin-plate spline is fitted to the *inverse* mapping (output position -> where to read the
//      original image) and sampled on a grid in the face's own frame. The renderer reads the
//      camera image at the displaced position for every output pixel.
//   4. Two shading channels: a shadow under the new jaw line, and darker, bolder brows.
//
// Everything is in source-image pixel space; mirroring for the selfie camera happens at display time.

export const GRID = 48;

export const DEFAULT_PARAMS = {
  intensity: 1.0,
  jaw: 1.0,
  chin: 1.0,
  brow: 1.0,
  browDark: 0.6,
  smirk: 1.0,
  squint: 1.0,
  contour: 0.8,
  side: 1, // which side (as seen on screen) gets the smirk: 1 = right, -1 = left
};

export const PRESETS = {
  Subtle: { intensity: 0.55, jaw: 1, chin: 1, brow: 1, browDark: 0.4, smirk: 0.9, squint: 0.8, contour: 0.5 },
  'Tough guy': { intensity: 1, jaw: 1, chin: 1, brow: 1, browDark: 0.6, smirk: 1, squint: 1, contour: 0.8 },
  Gigachad: { intensity: 1.3, jaw: 1.1, chin: 1.2, brow: 1.15, browDark: 0.85, smirk: 1.1, squint: 1.1, contour: 1 },
};

// ---- landmark indices (MediaPipe Face Landmarker, 478 points). "R" = subject's right = image left.
// Jaw outline from the ear down to the chin, per side.
const JAW_R = [234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 152];
const JAW_L = [454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152];

// Target outline measured from the real lens (averaged over both sides).
// [half-width as a multiple of the face's half-width at the ear, vertical position]
// Vertical position: {f} = fraction of the way from ear level to the original chin,
//                    {e} = below the original chin, in units of the chin drop E.
const E_FULL = 0.37;
const TARGET = [
  [1.0, { f: 0 }],
  [1.01, { f: 0.16 }],
  [1.03, { f: 0.5 }],
  [1.06, { f: 0.8 }],
  [1.09, { e: -0.19 }],   // jaw corner (the widest point), a little above where the old chin was
  [1.0, { e: 0.22 }],
  [0.84, { e: 0.50 }],
  [0.60, { e: 0.76 }],
  [0.34, { e: 0.94 }],
  [0.0, { e: 1 }],        // new chin bottom
];

const PINNED = [
  // upper face oval + forehead
  10, 297, 389, 67, 162, 151, 109, 338,
  // nose
  168, 6, 4, 1, 2, 98, 327, 48, 278,
  // eye corners (lids handled separately)
  33, 133, 263, 362,
];

// Brows, ordered inner -> outer, upper and lower edge.
const BROW = {
  R: { up: [107, 66, 105, 63, 70], lo: [55, 65, 52, 53, 46] },
  L: { up: [336, 296, 334, 293, 300], lo: [285, 295, 282, 283, 276] },
};
// Measured brow movement (inner -> outer), scaled up a little: inner ends drop, outer ends lift.
const BROW_UP_DV = [0.032, -0.010, -0.052, -0.070, -0.066];
const BROW_LO_DV = [0.030, -0.006, -0.046, -0.060, -0.058];
const BROW_OUT_DU = [0, 0, 0.006, 0.014, 0.022];
const UPPER_LID = { R: [159, 158, 160], L: [386, 385, 387] };
const LOWER_LID = { R: [145], L: [374] };
const MOUTH = {
  R: { corner: 61, inner: 78, near: [40, 91] },
  L: { corner: 291, inner: 308, near: [270, 321] },
};
const LIP_MID = [0, 13, 14, 17, 37, 267, 84, 314];
const CHEEK = { R: [50, 205, 123, 117, 101], L: [280, 425, 352, 346, 330] };
const CHEEK_OUT = [0.0, 0.01, 0.0, 0.0, 0.0];

const smooth01 = (x) => { const t = Math.min(1, Math.max(0, x)); return t * t * (3 - 2 * t); };
const lerp = (a, b, t) => a + (b - a) * t;

/** Point at normalised arc length t along a polyline. */
function along(poly, cum, t) {
  const L = cum[cum.length - 1] * t;
  for (let i = 1; i < poly.length; i++) {
    if (L <= cum[i] || i === poly.length - 1) {
      const f = (L - cum[i - 1]) / Math.max(1e-9, cum[i] - cum[i - 1]);
      return [lerp(poly[i - 1][0], poly[i][0], f), lerp(poly[i - 1][1], poly[i][1], f)];
    }
  }
  return poly[poly.length - 1];
}
function cumLen(poly) {
  const c = [0];
  for (let i = 1; i < poly.length; i++) c.push(c[i - 1] + Math.hypot(poly[i][0] - poly[i - 1][0], poly[i][1] - poly[i - 1][1]));
  return c;
}

/**
 * @param pts    478 landmarks in pixels [{x,y}]
 * @param p      params
 * @param mirror whether the output will be shown mirrored (so "side" refers to the screen)
 * @param cache  optional object kept per tracked face; lets an unchanged face shape reuse its grid
 * @returns {frame:{O,ex,ey,s,ext}, field: Float32Array(GRID*GRID*4) of (du, dv, shade, brow) in face units}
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
  // Smirk side. Screen-right == image-right unless mirrored; subject's left (L) is image-right.
  const smirkSide = (p.side >= 0) !== !!mirror ? 'L' : 'R';

  const ctrl = [];           // [u, v, du, dv] in face units
  const seen = new Set();
  const add = (i, du, dv) => { if (seen.has(i)) return; seen.add(i); const [u, v] = uv(i); ctrl.push([u, v, du, dv]); };

  // ---------------- jaw + chin: map the outline onto the measured box shape ----------------
  const mid = (uv(168)[0] + uv(2)[0] + uv(0)[0]) / 3;           // the face's own centre line
  const vChin = uv(152)[1];
  const jawFinal = {};                                           // landmark -> final [u, v]
  const sideDisp = {};
  for (const [side, list] of [['R', JAW_R], ['L', JAW_L]]) {
    const sg = side === 'R' ? -1 : 1;
    const P = list.map(uv);
    const hwEar = Math.max(0.3, sg * (P[0][0] - mid));
    const vEar = P[0][1];
    // target polyline in (u, v)
    const T = TARGET.map(([w, pos]) => [mid + sg * w * hwEar,
      pos.f !== undefined ? lerp(vEar, vChin, pos.f) : vChin + pos.e * E_FULL]);
    const tc = cumLen(T);
    const pc = cumLen(P);
    const disp = [];
    for (let k = 0; k < list.length; k++) {
      const t = along(T, tc, pc[k] / pc[pc.length - 1]);
      // width follows "jaw", length follows "chin"
      const du = (t[0] - P[k][0]) * J, dv = (t[1] - P[k][1]) * C;
      disp.push([du, dv]);
      jawFinal[list[k]] = [P[k][0] + du, P[k][1] + dv];
      if (k < list.length - 1) add(list[k], du, dv);
    }
    sideDisp[side] = disp;

    // Points just outside the jaw follow it, so the neck thickens with the jaw.
    for (const k of [2, 4, 6, 8]) {
      const q = P[k];
      let nx = q[0] - mid, ny = q[1] - 0.45;
      const nl = Math.hypot(nx, ny) || 1; nx /= nl; ny /= nl;
      ctrl.push([q[0] + nx * 0.22, q[1] + ny * 0.22, disp[k][0] * 0.9, disp[k][1] * 0.9]);
    }
    // Neck below the new chin: wider and pushed down.
    ctrl.push([mid + sg * 0.55 * hwEar, vChin + 0.45, sg * 0.2 * hwEar * J, 0.75 * E_FULL * C]);

    // Cheeks widen with the jaw.
    CHEEK[side].forEach((i, n) => add(i, sg * CHEEK_OUT[n] * J, 0));
  }
  // chin centre: average of both sides
  {
    const dR = sideDisp.R[10], dL = sideDisp.L[10];
    const du = (dR[0] + dL[0]) / 2, dv = (dR[1] + dL[1]) / 2;
    add(152, du, dv);
    jawFinal[152] = [uv(152)[0] + du, uv(152)[1] + dv];
    // the chin's front: stretch the area between the lower lip and the chin
    const vLip = uv(17)[1];
    for (const i of [18, 200, 199, 175]) {
      const [u, v] = uv(i);
      const t = smooth01((v - vLip) / Math.max(0.05, vChin - vLip));
      add(i, (mid - u) * 0.3 * t, dv * (0.15 + 0.8 * t));
    }
  }

  // ---------------- brows: hard arch, inner ends down, outer ends up ----------------
  const browLines = [];
  for (const sd of ['R', 'L']) {
    const sg = sd === 'R' ? -1 : 1;
    const extra = sd === smirkSide ? 0.25 : 0;      // a touch higher on the smirk side
    const line = [];
    BROW[sd].up.forEach((i, k) => {
      const dv = BROW_UP_DV[k] * B * (1 + (BROW_UP_DV[k] < 0 ? extra : 0));
      add(i, sg * BROW_OUT_DU[k] * B, dv);
    });
    BROW[sd].lo.forEach((i, k) => {
      const dv = BROW_LO_DV[k] * B * (1 + (BROW_LO_DV[k] < 0 ? extra : 0));
      add(i, sg * BROW_OUT_DU[k] * B, dv);
      // final centre of the brow at this station, for darkening
      const up = uv(BROW[sd].up[k]), lo = uv(i);
      const dvu = BROW_UP_DV[k] * B * (1 + (BROW_UP_DV[k] < 0 ? extra : 0));
      line.push([(up[0] + lo[0]) / 2 + sg * BROW_OUT_DU[k] * B, (up[1] + dvu + lo[1] + dv) / 2,
        Math.max(0.02, (lo[1] - up[1]) * 0.5)]);
    });
    browLines.push(line);
  }

  // ---------------- eyes: hooded upper lids, slightly raised lower lids ----------------
  for (const sd of ['R', 'L']) {
    UPPER_LID[sd].forEach((i) => add(i, 0, 0.034 * Q));
    LOWER_LID[sd].forEach((i) => add(i, 0, -0.012 * Q));
  }

  // ---------------- mouth: wider, one corner pulled up ----------------
  for (const sd of ['R', 'L']) {
    const m = MOUTH[sd];
    const sg = sd === 'R' ? -1 : 1;
    const smirk = sd === smirkSide;
    const du = sg * (0.08 + (smirk ? 0.035 : 0)) * M;
    const dv = (smirk ? -0.11 : 0.0) * M;
    add(m.corner, du, dv);
    add(m.inner, du * 0.8, dv * 0.8);
    m.near.forEach((i) => add(i, du * 0.5, dv * 0.62));
  }
  // the lip line curves up towards the smirk corner
  const smirkLip = smirkSide === 'L' ? [267, 314] : [37, 84];
  for (const i of smirkLip) add(i, 0, -0.025 * M);
  for (const i of LIP_MID) add(i, 0, 0);

  // ---------------- pinned points ----------------
  for (const i of PINNED) add(i, 0, 0);

  // ---------------- anchors: an ellipse around the head that never moves ----------------
  const { cy, rx, ry } = ANCHOR;
  for (let k = 0; k < 16; k++) {
    const t = (k / 16) * Math.PI * 2;
    ctrl.push([Math.cos(t) * rx, cy + Math.sin(t) * ry, 0, 0]);
  }

  // ---------------- contour: the new jaw line, in face units ----------------
  const jawLine = [];
  for (const k of [3, 4, 5, 6, 7, 8, 9]) jawLine.push(jawFinal[JAW_R[k]]);
  jawLine.push(jawFinal[152]);
  for (const k of [9, 8, 7, 6, 5, 4, 3]) jawLine.push(jawFinal[JAW_L[k]]);
  // hollows under the cheekbones, between the cheekbone and the new jaw corner
  const hollows = ['R', 'L'].map((sd) => {
    const sg = sd === 'R' ? -1 : 1;
    const corner = jawFinal[(sd === 'R' ? JAW_R : JAW_L)[4]];
    const cheek = uv(sd === 'R' ? 50 : 280);
    return [lerp(cheek[0], corner[0], 0.4) - sg * 0.04, lerp(cheek[1], corner[1], 0.42), sg];
  });
  const shadeAmt = p.contour * Math.min(1.4, I);
  const browAmt = p.browDark * Math.min(1.4, I);

  // The grid lives in the face's own frame, so it only needs recomputing when the face's *shape*
  // (expression, head turn) or the settings change, not when the head merely moves or tilts.
  const frame = { O, ex, ey, s, ext: EXT };
  let field = null;
  if (cache && cache.field && cache.shadeAmt === shadeAmt && cache.browAmt === browAmt &&
      (sameCtrl(cache.ctrl, ctrl) || cache.fresh)) {
    // unchanged shape, or we recomputed on the previous frame: reuse (halves the cost while moving)
    field = cache.field;
    cache.fresh = false;
  } else {
    field = computeField(ctrl, jawLine, shadeAmt, browLines, browAmt, hollows);
    if (!field) return null;
    if (cache) Object.assign(cache, { field, ctrl, shadeAmt, browAmt, fresh: true });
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

function computeField(ctrl, jawLine, shadeAmt, browLines, browAmt, hollows) {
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
      if (shadeAmt > 0 && v > 0.3) {
        let h = 0;
        for (const [hu, hv, sg] of hollows) {
          // a soft diagonal ellipse, running down and in towards the mouth
          const du = (u - hu) * sg, dv = v - hv;
          const a = (du * 0.8 - dv * 0.6) / 0.09, b = (du * 0.6 + dv * 0.8) / 0.2;
          h = Math.max(h, 0.42 * Math.exp(-(a * a + b * b)));
        }
        field[o + 2] = Math.min(1, jawShade(jawLine, u, v) + h) * shadeAmt;
      }
      if (browAmt > 0 && v < 0.05 && v > -0.6) field[o + 3] = browShade(browLines, u, v) * browAmt;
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
    // dark right under the edge, then a long soft fall-off down the neck
    const edge = smooth01(acc / 0.025);
    return sideFade * edge * (0.6 * Math.exp(-((acc / 0.14) ** 2)) + 0.3 * Math.exp(-acc / 0.4));
  }
  // a thin, faint shadow just inside the jaw edge, for definition
  // a faint shadow just inside the edge, and nothing further in
  return 0.12 * sideFade * Math.exp(-((acc / 0.04) ** 2));
}

// Darker, bolder brows: a soft band along each (moved) brow, tapering towards the outer end.
function browShade(lines, u, v) {
  let best = 0;
  for (const line of lines) {
    for (let k = 0; k < line.length - 1; k++) {
      const [ax, ay, aw] = line[k], [bx, by, bw] = line[k + 1];
      const vx = bx - ax, vy = by - ay;
      const t = Math.min(1, Math.max(0, ((u - ax) * vx + (v - ay) * vy) / (vx * vx + vy * vy || 1e-6)));
      const d = Math.hypot(u - (ax + vx * t), v - (ay + vy * t));
      const w = lerp(aw, bw, t) * 1.25;
      const taper = 1 - 0.45 * ((k + t) / (line.length - 1));
      best = Math.max(best, taper * Math.exp(-((d / w) ** 2)));
    }
  }
  return best;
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
