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
const JAW_L = [234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 152];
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
  const vNose = V[LM.noseBase], vChin = V[LM.chin];

  // ---- how wide the jaw outline is, per side, as a function of height ------------
  const sideProfile = (idx) => {
    const pts = idx.map((i) => [V[i], Math.abs(U[i])]).sort((m, n) => m[0] - n[0]);
    return { vs: pts.map((q) => q[0]), ws: pts.map((q) => q[1]) };
  };
  const profL = sideProfile(JAW_L), profR = sideProfile(JAW_R);
  const targetL = Math.abs(U[JAW_L[0]]) * 1.15, targetR = Math.abs(U[JAW_R[0]]) * 1.15; // a bit wider than at the ears (cheekbone width)

  const E = 0.42 * Gc;            // how far the chin drops (units of s)
  const J = 1.0 * Gj;             // 0 = natural jaw, 1 = outline as wide as the cheeks all the way down
  const narrow = 0.38 * Gs;       // mouth narrowing
  const full = 0.12 * Gs;         // fuller, pouty lips

  const widen = (u, v) => {
    const prof = u < 0 ? profL : profR;
    // outline width we aim for: as wide as the cheeks, tapering a little towards the chin (angled jaw corners)
    const target = (u < 0 ? targetL : targetR) * (1 - 0.28 * smoothstep(vNose + 0.35, vChin, v));
    const ratio = Math.min(3.2, Math.max(1, target / Math.max(0.05, interp(prof.vs, prof.ws, v))));
    const f = 1 + J * smoothstep(vNose + 0.05, vNose + 0.50, v) * (ratio - 1);
    return u * f;
  };
  const drop = (v) => E * Math.min(1, Math.max(0, (v - vNose) / (vChin - vNose)));   // linear, so the chin keeps its curve

  // Steps 1-2: long chin + boxy jaw (forward map of every landmark).
  const Uo = new Float32Array(N_POINTS), Vo = new Float32Array(N_POINTS);
  for (let i = 0; i < N_POINTS; i++) { Uo[i] = widen(U[i], V[i]); Vo[i] = V[i] + drop(V[i]); }

  // Step 3: small, pursed mouth (squeeze towards the new mouth centre, make the lips fuller).
  const Mu = Uo[LM.mouth], Mv = Vo[LM.mouth];
  for (let i = 0; i < N_POINTS; i++) {
    const du = Uo[i] - Mu, dv = Vo[i] - Mv;
    const g = Math.exp(-0.5 * ((du / 0.50) ** 2 + (dv / 0.20) ** 2));
    Uo[i] = Mu + du * (1 - narrow * g);
    Vo[i] = Mv + dv * (1 + full * g);
  }

  // To pixels.
  const pos = new Float32Array(N_POINTS * 2);
  for (let i = 0; i < N_POINTS; i++) {
    const q = fromUV(Uo[i], Vo[i]);
    pos[i * 2] = q[0]; pos[i * 2 + 1] = q[1];
  }

  // Step 4: local nudges — squinting lids, smirk, and slightly smaller eyes (Gaussian pushes).
  const dir = (du, dv) => [(du * ex[0] + dv * ey[0]) * s, (du * ex[1] + dv * ey[1]) * s];
  const nudges = [];                                  // [centre px, displacement px, radius px]
  const push = (centre, du, dv, r) => nudges.push([centre, dir(du, dv), r * s]);
  push(P(LM.upperLidL), 0, 0.055 * Ge, 0.11);
  push(P(LM.upperLidR), 0, 0.055 * Ge, 0.11);
  push(P(LM.lowerLidL), 0, -0.020 * Ge, 0.10);
  push(P(LM.lowerLidR), 0, -0.020 * Ge, 0.10);
  const at = (i) => [pos[i * 2], pos[i * 2 + 1]];
  push(at(LM.mouthL), 0.03 * Gs, -0.015 * Gs, 0.14);
  push(at(LM.mouthR), -0.03 * Gs, -0.050 * Gs, 0.14);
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
    const r = 0.22 * s, k = 0.10 * Ge;
    for (let i = 0; i < N_POINTS; i++) {
      const x = pos[i * 2], y = pos[i * 2 + 1];
      const g = Math.exp(-((x - c[0]) ** 2 + (y - c[1]) ** 2) / (2 * r * r));
      pos[i * 2] = x - (x - c[0]) * k * g;
      pos[i * 2 + 1] = y - (y - c[1]) * k * g;
    }
  }

  // ---- painted brows: dark, sharply arched, a little above the squinted lids ------
  const liftL = -0.08 * A * Ge, liftR = 0.05 * A * Ge;
  const brow = new Float32Array(8 * 4);
  const buildBrow = (innerI, outerI, lidI, lift, off) => {
    const ia = toUV(P(innerI)), ib = toUV(P(outerI)), t = toUV(P(lidI));
    const vLid = t[1] + 0.055 * Ge;
    const ext = Math.sign(ib[0] - ia[0]);
    const along = (f) => ia[0] + (ib[0] - ia[0]) * f;
    const pts = [
      [ia[0] - ext * 0.02, vLid - 0.115],
      [along(0.25), vLid - 0.165],
      [along(0.52), vLid - 0.235],
      [along(0.80), vLid - 0.225],
      [ib[0] + ext * 0.04, vLid - 0.120],
    ].map(([u, v]) => fromUV(u, v + lift));
    for (let j = 0; j < 4; j++) brow.set([pts[j][0], pts[j][1], pts[j + 1][0], pts[j + 1][1]], off + j * 4);
  };
  buildBrow(LM.eyeInnerL, LM.eyeOuterL, LM.upperLidL, liftL * 0.8, 0);
  buildBrow(LM.eyeInnerR, LM.eyeOuterR, LM.upperLidR, liftR * 0.8, 16);

  return { pos, src, brow, browW: 0.036 * s * p.brows };
}
