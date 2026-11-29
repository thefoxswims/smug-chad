// The "tough guy / chad" face warp, expressed as a deformation of the face mesh.
//
// Every landmark is moved to a new position; the renderer then draws the camera image onto the
// moved triangles (so the face skin is stretched to fill the new, boxier outline, exactly like a
// face-lens mesh). Two extra rings of control points sit OUTSIDE the face oval:
//   ring 1 follows the face (so the jaw/chin can grow past the original outline and the neck below
//          it gets pulled wider), ring 2 is pinned in place (so the picture outside is untouched).
//
// Coordinates are in a face-aligned frame, in units of s (the outer-eye distance):
//   origin = midpoint between the eyes, u = across the face, v = down the face
//   (nose base ~ 0.5, chin ~ 1.2).

export const MAX_FACES = 3;
export const N_POINTS = 468;                 // MediaPipe landmarks
export const FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152,
  148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109];
const NO = FACE_OVAL.length;
export const RING1 = N_POINTS, RING2 = N_POINTS + NO;
export const N_VERTS = N_POINTS + 2 * NO;    // landmarks + ring 1 + ring 2

export const DEFAULT_PARAMS = {
  intensity: 1.0,
  jaw: 1.0,
  chin: 1.0,
  cheeks: 1.0,
  mouth: 1.0,
  brows: 1.0,
  eyes: 1.0,
  asym: 0.8,
  smooth: 0.65,
};

export const PRESETS = {
  Subtle: { intensity: 0.5, jaw: 1, chin: 1, cheeks: 1, mouth: 0.8, brows: 0.6, eyes: 0.8, asym: 0.5 },
  Classic: { intensity: 1, jaw: 1, chin: 1, cheeks: 1, mouth: 1, brows: 1, eyes: 1, asym: 0.8 },
  Gigachad: { intensity: 1.5, jaw: 1.1, chin: 1.2, cheeks: 1.2, mouth: 1.1, brows: 1.2, eyes: 1.1, asym: 0.9 },
};

// Landmark indices (MediaPipe Face Mesh, refined model).
const LM = {
  eyeOuterL: 33, eyeOuterR: 263,
  eyeInnerL: 133, eyeInnerR: 362,
  noseBase: 2, mouth: 13, chin: 152,
  upperLidL: 159, upperLidR: 386,
  lowerLidL: 145, lowerLidR: 374,
  mouthL: 61, mouthR: 291,
};
// Jaw outline from the ear down to the chin (left = image-left, right = image-right).
const JAW_L = [234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 152];
const JAW_R = [454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152];

// Skin-smoothing strength per vertex: 1 on the face, fading to 0 along the jaw outline and outside it.
export const SMOOTH_MASK = new Float32Array(N_VERTS);
SMOOTH_MASK.fill(1, 0, N_POINTS);
for (const i of [...JAW_L, ...JAW_R]) SMOOTH_MASK[i] = 0;

/** Triangles joining the face oval to ring 1 and ring 1 to ring 2. */
export const RING_TRIS = (() => {
  const t = [];
  for (let k = 0; k < NO; k++) {
    const k2 = (k + 1) % NO;
    const o0 = FACE_OVAL[k], o1 = FACE_OVAL[k2];
    t.push(o0, o1, RING1 + k2, o0, RING1 + k2, RING1 + k);
    t.push(RING1 + k, RING1 + k2, RING2 + k2, RING1 + k, RING2 + k2, RING2 + k);
  }
  return t;
})();

const smoothstep = (a, b, x) => {
  const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
};

/** Piecewise-linear interpolation of ys over ascending xs (clamped at the ends). */
function interp(xs, ys, x) {
  if (x <= xs[0]) return ys[0];
  for (let i = 1; i < xs.length; i++) {
    if (x <= xs[i]) {
      const t = (x - xs[i - 1]) / Math.max(1e-6, xs[i] - xs[i - 1]);
      return ys[i - 1] + (ys[i] - ys[i - 1]) * t;
    }
  }
  return ys[ys.length - 1];
}

/**
 * @param lm      landmarks (index addressable, normalised {x,y})
 * @param W,H     image size in px
 * @param p       slider params
 * @param mirror  true when the output is mirrored (selfie) so the asymmetric brow lands on the same side as the reference
 * @returns {pos, src, brow, browW, nudges, jawW, chinW} or null.  pos/src have N_VERTS points.
 */
export function computeFace(lm, W, H, p, mirror) {
  const P = (i) => [lm[i].x * W, lm[i].y * H];
  const a = P(LM.eyeOuterL), b = P(LM.eyeOuterR);
  const s = Math.hypot(b[0] - a[0], b[1] - a[1]);
  if (!(s > 8)) return null;
  const roll = Math.atan2(b[1] - a[1], b[0] - a[0]);
  const ex = [Math.cos(roll), Math.sin(roll)];
  const ey = [-Math.sin(roll), Math.cos(roll)];
  const origin = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
  const toUV = (pt) => {
    const rx = (pt[0] - origin[0]) / s, ry = (pt[1] - origin[1]) / s;
    return [rx * ex[0] + ry * ex[1], rx * ey[0] + ry * ey[1]];
  };
  const fromUV = (u, v) => [origin[0] + (u * ex[0] + v * ey[0]) * s, origin[1] + (u * ex[1] + v * ey[1]) * s];

  const I = p.intensity;
  const Gj = I * p.jaw, Gc = I * p.chin, Gk = I * p.cheeks, Gm = I * p.mouth, Gb = I * p.brows, Ge = I * p.eyes;
  const A = p.asym * (mirror ? -1 : 1);

  // ---- every landmark in the face frame ----------------------------------------
  const U = new Float32Array(N_VERTS), V = new Float32Array(N_VERTS);
  const src = new Float32Array(N_VERTS * 2);
  for (let i = 0; i < N_POINTS; i++) {
    const px = P(i);
    src[i * 2] = px[0]; src[i * 2 + 1] = px[1];
    const uv = toUV(px);
    U[i] = uv[0]; V[i] = uv[1];
  }
  const vChin = V[LM.chin];

  // Measured from a real before/after of the lens (units of s, relative to the eye line):
  //   * the mouth stays put; only the chin/jaw below it grows: chin ~0.25 s lower
  //   * the lower face keeps cheek width all the way down to broad jaw corners, then a wide, flat chin
  const vMouth = V[LM.mouth];
  const E = 0.42 * Gc;            // how far the chin drops (units of s)
  const J = 1.0 * Gj;             // 0 = natural jaw, 1 = full box jaw
  const t = (v) => Math.min(1, Math.max(0, (v - vMouth - 0.08) / (vChin - vMouth - 0.08)));   // starts just below the lips
  const drop = (v) => E * smoothstep(0, 1, t(v));

  // jaw outline width per side as a function of height (from the ear down to the chin)
  const sideProfile = (idx) => {
    const pts = idx.map((i) => [V[i], Math.abs(U[i])]).sort((m, n) => m[0] - n[0]);
    return { vs: pts.map((q) => q[0]), ws: pts.map((q) => q[1]) };
  };
  const profL = sideProfile(JAW_L), profR = sideProfile(JAW_R);
  const earL = Math.abs(U[JAW_L[0]]) * 1.12, earR = Math.abs(U[JAW_R[0]]) * 1.12;
  const widen = (u, v) => {
    const prof = u < 0 ? profL : profR, ear = u < 0 ? earL : earR;
    const target = ear * (1 - 0.55 * Math.pow(t(v), 1.5));          // wide jaw corners, flat wide chin
    const ratio = Math.min(3.2, Math.max(1, target / Math.max(0.05, interp(prof.vs, prof.ws, v))));
    return u * (1 + J * smoothstep(0, 0.35, t(v)) * (ratio - 1));
  };

  // Long chin + boxy jaw: forward map of every landmark.
  const pos = new Float32Array(N_VERTS * 2);
  for (let i = 0; i < N_POINTS; i++) {
    const q = fromUV(widen(U[i], V[i]), V[i] + drop(V[i]));
    pos[i * 2] = q[0]; pos[i * 2 + 1] = q[1];
  }

  // Local nudges: squinting lids, wide smirk (image-right corner up), cheekbones, and the real brows pulled in and down.
  const dir = (du, dv) => [(du * ex[0] + dv * ey[0]) * s, (du * ex[1] + dv * ey[1]) * s];
  const nudges = [];                                  // { c: centre px, d: displacement px, r: radius px, f: feature }
  const push = (f, centre, du, dv, r) => nudges.push({ c: centre, d: dir(du, dv), r: r * s, f });
  push('eyes', P(LM.upperLidL), 0, 0.045 * Ge, 0.11);
  push('eyes', P(LM.upperLidR), 0, 0.045 * Ge, 0.11);
  push('eyes', P(LM.lowerLidL), 0, -0.015 * Ge, 0.10);
  push('eyes', P(LM.lowerLidR), 0, -0.015 * Ge, 0.10);
  const at = (i) => [pos[i * 2], pos[i * 2 + 1]];
  push('mouth', at(LM.mouthL), -0.03 * Gm, -0.05 * Gm - 0.02 * Gm * A, 0.15);   // wider, one side lifted more
  push('mouth', at(LM.mouthR), 0.03 * Gm, -0.05 * Gm - 0.10 * Gm * A, 0.15);
  push('cheeks', P(123), -0.06 * Gk, -0.015 * Gk, 0.20);                          // cheekbones out and a touch up
  push('cheeks', P(352), 0.06 * Gk, -0.015 * Gk, 0.20);
  push('cheeks', P(116), -0.04 * Gk, 0, 0.18);
  push('cheeks', P(345), 0.04 * Gk, 0, 0.18);
  push('brows', P(107), 0.14 * Gb, 0.10 * Gb, 0.15);   // brow inner ends towards the nose bridge, lower
  push('brows', P(336), -0.14 * Gb, 0.10 * Gb, 0.15);
  push('brows', P(105), 0, 0.03 * Gb, 0.18);
  push('brows', P(334), 0, 0.03 * Gb, 0.18);
  for (let i = 0; i < N_POINTS; i++) {
    let x = pos[i * 2], y = pos[i * 2 + 1];
    for (const n of nudges) {
      const g = Math.exp(-((x - n.c[0]) ** 2 + (y - n.c[1]) ** 2) / (2 * n.r * n.r));
      x += n.d[0] * g; y += n.d[1] * g;
    }
    pos[i * 2] = x; pos[i * 2 + 1] = y;
  }
  // Eyes a touch smaller: shrink towards each eye centre.
  const eyeC = (inner, outer) => [(P(inner)[0] + P(outer)[0]) / 2, (P(inner)[1] + P(outer)[1]) / 2];
  for (const c of [eyeC(LM.eyeInnerL, LM.eyeOuterL), eyeC(LM.eyeInnerR, LM.eyeOuterR)]) {
    const r = 0.22 * s, k = 0.07 * Ge;
    for (let i = 0; i < N_POINTS; i++) {
      const x = pos[i * 2], y = pos[i * 2 + 1];
      const g = Math.exp(-((x - c[0]) ** 2 + (y - c[1]) ** 2) / (2 * r * r));
      pos[i * 2] = x - (x - c[0]) * k * g;
      pos[i * 2 + 1] = y - (y - c[1]) * k * g;
    }
  }

  // ---- outer rings: let the jaw and neck follow the new face shape ----------------
  // Ring 1 sits just outside the face oval and moves exactly like the oval point it belongs to
  // (plus a little extra width low down, which thickens the neck). Ring 2 is far outside and pinned.
  for (let k = 0; k < NO; k++) {
    const o = FACE_OVAL[k];
    const ou = U[o], ov = V[o];
    let nu = ou, nv = ov - 0.35;                      // outward from the middle of the face
    const nl = Math.hypot(nu, nv) || 1; nu /= nl; nv /= nl;
    const d1 = 0.16;
    const d2 = 0.35 + 0.85 * smoothstep(-0.3, 0.5, ov);   // reaches further out below the eyes (jaw, neck)
    const u1 = ou + nu * d1, v1 = ov + nv * d1;
    const u2 = ou + nu * d2, v2 = ov + nv * d2;
    const q1 = fromUV(u1, v1), q2 = fromUV(u2, v2);
    const r1 = RING1 + k, r2 = RING2 + k;
    U[r1] = u1; V[r1] = v1; U[r2] = u2; V[r2] = v2;
    src[r1 * 2] = q1[0]; src[r1 * 2 + 1] = q1[1];
    src[r2 * 2] = q2[0]; src[r2 * 2 + 1] = q2[1];
    // ring 1 follows its oval point, plus extra width at the bottom (thicker neck)
    const neck = 0.18 * J * smoothstep(0.55 * vChin, vChin, v1);
    const extra = dir(u1 * neck, 0);
    pos[r1 * 2] = q1[0] + (pos[o * 2] - src[o * 2]) + extra[0];
    pos[r1 * 2 + 1] = q1[1] + (pos[o * 2 + 1] - src[o * 2 + 1]) + extra[1];
    pos[r2 * 2] = q2[0]; pos[r2 * 2 + 1] = q2[1];
  }

  // Influence of the jaw and chin warps at each vertex (used by the debug view).
  const jawW = new Float32Array(N_VERTS), chinW = new Float32Array(N_VERTS);
  for (let i = 0; i < N_VERTS; i++) { jawW[i] = smoothstep(0, 0.35, t(V[i])) * (i >= RING2 ? 0 : 1); chinW[i] = smoothstep(0, 1, t(V[i])) * (i >= RING2 ? 0 : 1); }

  // ---- painted brows: dark, sharply arched, inner ends close to the nose bridge ---------
  // Shape measured from the real lens: [|u|, v] from inner end to outer end (face frame, units of s).
  const SHAPE = [[0.06, -0.10], [0.18, -0.15], [0.38, -0.245], [0.50, -0.215], [0.63, -0.15]];
  const liftR = -0.045 * A, liftL = 0.02 * A;         // arch/lift the image-right brow, drop the other
  const brow = new Float32Array(8 * 4);
  const buildBrow = (side, lift, off) => {
    const pts = SHAPE.map(([u, v]) => fromUV(side * u, v + lift));
    for (let j = 0; j < 4; j++) brow.set([pts[j][0], pts[j][1], pts[j + 1][0], pts[j + 1][1]], off + j * 4);
  };
  buildBrow(-1, liftL, 0);
  buildBrow(1, liftR, 16);

  return { pos, src, brow, browW: 0.038 * s * Math.min(1.5, p.brows) * Math.min(1, I), nudges, jawW, chinW };
}
