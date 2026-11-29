// The "tough guy / chad" face warp, expressed as a deformation of the 468-point face mesh.
//
// Every landmark is moved to a new position; the renderer then draws the camera image onto the
// moved triangles (so the face skin is stretched to fill the new, boxier outline, exactly like a
// face-lens mesh). Parts of the picture outside the mesh (hair, background, clothes) stay put.
//
// Coordinates are in a face-aligned frame, in units of s (the outer-eye distance):
//   origin = midpoint between the eyes, u = across the face, v = down the face
//   (nose base ~ 0.5, chin ~ 1.2).

export const MAX_FACES = 3;
export const N_POINTS = 468;

export const DEFAULT_PARAMS = {
  intensity: 1.0,
  jaw: 1.0,
  chin: 1.0,
  eyes: 1.0,
  smirk: 1.0,
  brows: 1.0,
  asym: 0.8,
  smooth: 0.65,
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
const JAW_L = [234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 152];  // used for the soft edge
const JAW_R = [454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152];

// Lower jaw outline vertices fade out so the new chin blends into the neck instead of ending in a hard cut.
export const FEATHER = new Float32Array(N_POINTS).fill(1);
for (const i of [...JAW_L, ...JAW_R]) FEATHER[i] = 0;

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
 * @returns {pos, src, brow, browW} or null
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
  const Gj = I * p.jaw, Gc = I * p.chin, Ge = I * p.eyes, Gs = I * p.smirk;
  const A = p.asym * (mirror ? -1 : 1);

  // ---- every landmark in the face frame ----------------------------------------
  const U = new Float32Array(N_POINTS), V = new Float32Array(N_POINTS);
  const src = new Float32Array(N_POINTS * 2);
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
  const E = 0.28 * Gc;            // how far the chin drops (units of s)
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
    const target = ear * (1 - 0.42 * Math.pow(t(v), 1.5));          // wide jaw corners, flat wide chin
    const ratio = Math.min(3.2, Math.max(1, target / Math.max(0.05, interp(prof.vs, prof.ws, v))));
    return u * (1 + J * smoothstep(0, 0.35, t(v)) * (ratio - 1));
  };

  // Long chin + boxy jaw: forward map of every landmark.
  const Uo = new Float32Array(N_POINTS), Vo = new Float32Array(N_POINTS);
  for (let i = 0; i < N_POINTS; i++) { Uo[i] = widen(U[i], V[i]); Vo[i] = V[i] + drop(V[i]); }

  // To pixels.
  const pos = new Float32Array(N_POINTS * 2);
  for (let i = 0; i < N_POINTS; i++) {
    const q = fromUV(Uo[i], Vo[i]);
    pos[i * 2] = q[0]; pos[i * 2 + 1] = q[1];
  }

  // Local nudges: squinting lids, smirk (image-right corner up), and the real brows pulled in and down.
  const dir = (du, dv) => [(du * ex[0] + dv * ey[0]) * s, (du * ex[1] + dv * ey[1]) * s];
  const nudges = [];                                  // [centre px, displacement px, radius px]
  const push = (centre, du, dv, r) => nudges.push([centre, dir(du, dv), r * s]);
  push(P(LM.upperLidL), 0, 0.045 * Ge, 0.11);
  push(P(LM.upperLidR), 0, 0.045 * Ge, 0.11);
  push(P(LM.lowerLidL), 0, -0.015 * Ge, 0.10);
  push(P(LM.lowerLidR), 0, -0.015 * Ge, 0.10);
  const at = (i) => [pos[i * 2], pos[i * 2 + 1]];
  push(at(LM.mouthL), 0.02 * Gs, -0.05 * Gs - 0.02 * Gs * A, 0.15);
  push(at(LM.mouthR), -0.02 * Gs, -0.05 * Gs - 0.10 * Gs * A, 0.15);
  push(P(107), 0.14 * Ge, 0.10 * Ge, 0.15);           // brow inner ends towards the nose bridge, lower
  push(P(336), -0.14 * Ge, 0.10 * Ge, 0.15);
  push(P(105), 0, 0.03 * Ge, 0.18);
  push(P(334), 0, 0.03 * Ge, 0.18);
  for (let i = 0; i < N_POINTS; i++) {
    let x = pos[i * 2], y = pos[i * 2 + 1];
    for (const [c, d, r] of nudges) {
      const g = Math.exp(-((x - c[0]) ** 2 + (y - c[1]) ** 2) / (2 * r * r));
      x += d[0] * g; y += d[1] * g;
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

  return { pos, src, brow, browW: 0.046 * s * p.brows };
}
