// Turns MediaPipe face landmarks into "liquify handles".
// Each handle = (centre x, centre y, displacement x, displacement y) in image pixels,
// plus a Gaussian radius (as a fraction of the face scale, fixed per handle slot).
//
// Face frame: ex = along the eye line (towards image-right), ey = down the face.
// All displacements are expressed in that frame and scaled by s = outer eye distance,
// so the effect adapts to face size and head roll.

// Handle layout per face (slots):
//   0..9   "blend" handles for the lower face (chin, mouth, jaw, cheeks) — blended as a weighted
//          average together with the anchors, so overlapping handles can never stack up and fold.
//   10..15 anchors (zero displacement) that pin the upper face / nose / temples in place.
//   16..25 "local" handles (eyelids, brows, mouth corners) — small additive nudges.
export const N_BLEND = 10;
export const N_ANCHOR = 6;
export const N_LOCAL = 10;
export const K = N_BLEND + N_ANCHOR + N_LOCAL; // 26 handles per face
export const MAX_FACES = 3;

// Gaussian radius (fraction of s) for each handle slot — keep in sync with shader.
export const RADII = [
  0.45, 0.50,            // 0 chin, 1 lower lip
  0.45, 0.45,            // 2,3 jaw angle L/R
  0.42, 0.42,            // 4,5 mid jaw L/R
  0.45, 0.45,            // 6,7 lower cheek L/R
  0.45, 0.45,            // 8,9 cheek/ear L/R
  0.33, 0.33, 0.33, 0.33, 0.33, 0.33, // 10..15 anchors
  0.11, 0.11,            // 16,17 upper lid L/R
  0.10, 0.10,            // 18,19 lower lid L/R
  0.16, 0.16,            // 20,21 brow inner L/R
  0.18, 0.18,            // 22,23 brow outer L/R
  0.14, 0.14,            // 24,25 mouth corners L/R
];

export const DEFAULT_PARAMS = {
  intensity: 1.0,
  jaw: 1.0,
  chin: 1.0,
  eyes: 1.0,
  smirk: 1.0,
  asym: 0.6,
  smooth: 0.35,
};

// Landmark indices (MediaPipe Face Mesh, 478-point refined model).
const LM = {
  eyeOuterL: 33, eyeOuterR: 263,
  chin: 152, lowerLip: 17,
  jawAngleL: 58, jawAngleR: 288,
  midJawL: 150, midJawR: 379,
  lowCheekL: 205, lowCheekR: 425,
  earL: 234, earR: 454,
  upperLidL: 159, upperLidR: 386,
  lowerLidL: 145, lowerLidR: 374,
  browInnerL: 107, browInnerR: 336,
  browOuterL: 46, browOuterR: 276,
  mouthL: 61, mouthR: 291,
  noseTip: 1, bridge: 168, templeL: 127, templeR: 356, cheekboneL: 50, cheekboneR: 280,
};

/** Indices we need smoothed between frames. */
export const USED_LANDMARKS = Array.from(new Set(Object.values(LM).concat([1, 168])));

/**
 * @param lm      array of {x,y} normalised landmarks (index addressable)
 * @param W,H     image size in px
 * @param p       slider params
 * @param mirror  true when output is mirrored (selfie) so asymmetry matches the reference look
 */
export function computeFace(lm, W, H, p, mirror) {
  const P = (i) => [lm[i].x * W, lm[i].y * H];
  const a = P(LM.eyeOuterL), b = P(LM.eyeOuterR);
  const dx = b[0] - a[0], dy = b[1] - a[1];
  const s = Math.hypot(dx, dy);
  if (!(s > 8)) return null;
  const ang = Math.atan2(dy, dx);
  const ex = [Math.cos(ang), Math.sin(ang)];
  const ey = [-Math.sin(ang), Math.cos(ang)];

  const I = p.intensity;
  const Gj = I * p.jaw, Gc = I * p.chin, Ge = I * p.eyes, Gs = I * p.smirk;
  const A = p.asym * (mirror ? -1 : 1);

  const out = new Float32Array(K * 4);
  const set = (k, lmIndex, u, v) => {
    const c = P(lmIndex);
    out[k * 4] = c[0];
    out[k * 4 + 1] = c[1];
    out[k * 4 + 2] = (u * ex[0] + v * ey[0]) * s;
    out[k * 4 + 3] = (u * ex[1] + v * ey[1]) * s;
  };

  // --- blended lower face -------------------------------------------------
  const B = 1.9; // overall strength of the lower-face reshaping
  set(0, LM.chin, B * (0), B * (0.40 * Gc));
  set(1, LM.lowerLip, B * (0), B * (0.17 * Gc));
  set(2, LM.jawAngleL, B * (-0.32 * Gj), B * (0.10 * Gj));
  set(3, LM.jawAngleR, B * (0.32 * Gj), B * (0.10 * Gj));
  set(4, LM.midJawL, B * (-0.24 * Gj), B * (0.14 * Gj + 0.05 * Gc));
  set(5, LM.midJawR, B * (0.24 * Gj), B * (0.14 * Gj + 0.05 * Gc));
  set(6, LM.lowCheekL, B * (-0.17 * Gj), B * (0.04 * Gj));
  set(7, LM.lowCheekR, B * (0.17 * Gj), B * (0.04 * Gj));
  set(8, LM.earL, B * (-0.08 * Gj), B * (0));
  set(9, LM.earR, B * (0.08 * Gj), B * (0));

  // --- anchors (do not move) ----------------------------------------------
  set(10, LM.noseTip, 0, 0);
  set(11, LM.bridge, 0, 0);
  set(12, LM.templeL, 0, 0);
  set(13, LM.templeR, 0, 0);
  set(14, LM.cheekboneL, 0, 0);
  set(15, LM.cheekboneR, 0, 0);

  // --- local nudges ------------------------------------------------------------
  // Squint: upper lids down, lower lids up.
  set(16, LM.upperLidL, 0, 0.065 * Ge);
  set(17, LM.upperLidR, 0, 0.065 * Ge);
  set(18, LM.lowerLidL, 0, -0.025 * Ge);
  set(19, LM.lowerLidR, 0, -0.025 * Ge);

  // Heavy angled brows; asymmetry lifts one and lowers the other.
  const liftL = -0.05 * A * Ge, liftR = 0.03 * A * Ge;
  set(20, LM.browInnerL, 0.03 * Ge, 0.095 * Ge + liftL);
  set(21, LM.browInnerR, -0.03 * Ge, 0.095 * Ge + liftR);
  set(22, LM.browOuterL, 0, 0.02 * Ge + liftL);
  set(23, LM.browOuterR, 0, 0.02 * Ge + liftR);

  // Smug little mouth: corners pulled in, one side up.
  set(24, LM.mouthL, 0.05 * Gs, -0.010 * Gs);
  set(25, LM.mouthR, -0.05 * Gs, -0.040 * Gs);

  // Face ellipse used for skin smoothing (centre between eyes, shifted down).
  const mid = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
  const centre = [mid[0] + ey[0] * 0.45 * s, mid[1] + ey[1] * 0.45 * s];

  return { handles: out, s, ellipse: [centre[0], centre[1], 0.80 * s, 1.05 * s], roll: ang };
}
