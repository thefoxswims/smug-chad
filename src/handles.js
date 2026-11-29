// Turns MediaPipe face landmarks into the parameters of the "tough guy / chad" warp.
//
// Everything is expressed in a face-aligned frame, in units of s (the outer-eye distance):
//   origin = midpoint between the eyes, u = across the face (along the eye line),
//   v = down the face, so the nose base is near v = 0.5 and the chin near v = 1.2.
//
// The warp has two kinds of parts (see renderer.js):
//   * analytic fields   — lower-face elongation (long chin), wide jaw, narrower mouth;
//   * local handles     — squinting eyes, heavy brows, smirk (small Gaussian nudges).

export const MAX_FACES = 3;

// Local handle slots (Gaussian radius = RADII[k] * s):
//   0,1 upper lids  2,3 lower lids  4,5 brow inner  6,7 brow outer  8,9 mouth corners
//   10,11 eye shrink (scale about the eye centre; z holds the strength)
export const K = 12;
export const RADII = [
  0.11, 0.11,
  0.10, 0.10,
  0.17, 0.17,
  0.19, 0.19,
  0.14, 0.14,
  0.22, 0.22,
];

export const DEFAULT_PARAMS = {
  intensity: 1.0,
  jaw: 1.0,
  chin: 1.0,
  eyes: 1.0,
  smirk: 1.0,
  brows: 1.0,
  asym: 0.8,
  smooth: 0.5,
};

// Landmark indices (MediaPipe Face Mesh, 478-point refined model).
const LM = {
  eyeOuterL: 33, eyeOuterR: 263,
  eyeInnerL: 133, eyeInnerR: 362,
  noseBase: 2, mouth: 13, chin: 152,
  upperLidL: 159, upperLidR: 386,
  lowerLidL: 145, lowerLidR: 374,
  browInnerL: 107, browInnerR: 336,
  browOuterL: 46, browOuterR: 276,
  mouthL: 61, mouthR: 291,
};

/** Indices we need smoothed between frames. */
export const USED_LANDMARKS = Array.from(new Set(Object.values(LM).concat([1, 168])));

const smoothstep = (a, b, x) => {
  const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
};

/**
 * @param lm      landmarks (index addressable, normalised {x,y})
 * @param W,H     image size in px
 * @param p       slider params
 * @param mirror  true when the output is mirrored (selfie) so the asymmetric brow ends up on the same side as the reference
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

  // pixel -> face frame, and back
  const toUV = (pt) => {
    const rx = (pt[0] - origin[0]) / s, ry = (pt[1] - origin[1]) / s;
    return [rx * ex[0] + ry * ex[1], rx * ey[0] + ry * ey[1]];
  };
  const fromUV = (u, v) => [origin[0] + (u * ex[0] + v * ey[0]) * s, origin[1] + (u * ex[1] + v * ey[1]) * s];
  const dir = (du, dv) => [(du * ex[0] + dv * ey[0]) * s, (du * ex[1] + dv * ey[1]) * s];

  const I = p.intensity;
  const Gj = I * p.jaw, Gc = I * p.chin, Ge = I * p.eyes, Gs = I * p.smirk;
  const A = p.asym * (mirror ? -1 : 1);

  // ---- analytic lower-face fields -------------------------------------------
  const vNose = toUV(P(LM.noseBase))[1];
  const vChin = toUV(P(LM.chin))[1];
  const E = 0.38 * Gc;            // how far the chin is pushed down (units of s)
  const jaw = 0.40 * Gj;          // jaw widening
  const narrow = 0.42 * Gs;       // mouth narrowing (small, pursed mouth)
  const full = 0.35 * Gs;         // lips made fuller / pouty

  // Where the mouth ends up once the lower face has been stretched (must mirror the shader).
  const stretch = (v) => E * smoothstep(vNose, vChin + E, v);
  const mouthSrc = toUV(P(LM.mouth));
  const mouthOut = [mouthSrc[0], mouthSrc[1] + stretch(mouthSrc[1])];

  // ---- local handles ---------------------------------------------------------
  const h = new Float32Array(K * 4);
  const set = (k, pt, du, dv) => {
    const d = dir(du, dv);
    h[k * 4] = pt[0]; h[k * 4 + 1] = pt[1]; h[k * 4 + 2] = d[0]; h[k * 4 + 3] = d[1];
  };

  // Squint: upper lids down, lower lids up.
  set(0, P(LM.upperLidL), 0, 0.10 * Ge);
  set(1, P(LM.upperLidR), 0, 0.10 * Ge);
  set(2, P(LM.lowerLidL), 0, -0.040 * Ge);
  set(3, P(LM.lowerLidR), 0, -0.040 * Ge);

  // Heavy, angled brows; asymmetry arches one and drops the other.
  const liftL = -0.08 * A * Ge, liftR = 0.05 * A * Ge;
  set(4, P(LM.browInnerL), 0.04 * Ge, 0.10 * Ge + liftL);
  set(5, P(LM.browInnerR), -0.04 * Ge, 0.10 * Ge + liftR);
  set(6, P(LM.browOuterL), 0, 0.03 * Ge + liftL);
  set(7, P(LM.browOuterR), 0, 0.03 * Ge + liftR);

  // Smirk: mouth corners (at their stretched positions) pulled in, one side up.
  const cornerL = toUV(P(LM.mouthL)), cornerR = toUV(P(LM.mouthR));
  set(8, fromUV(cornerL[0], cornerL[1] + stretch(cornerL[1])), 0.03 * Gs, -0.015 * Gs);
  set(9, fromUV(cornerR[0], cornerR[1] + stretch(cornerR[1])), -0.03 * Gs, -0.050 * Gs);

  // Eyes get a little smaller overall (scale about each eye centre; strength in .z).
  const eyeL = [(P(LM.eyeOuterL)[0] + P(LM.eyeInnerL)[0]) / 2, (P(LM.eyeOuterL)[1] + P(LM.eyeInnerL)[1]) / 2];
  const eyeR = [(P(LM.eyeOuterR)[0] + P(LM.eyeInnerR)[0]) / 2, (P(LM.eyeOuterR)[1] + P(LM.eyeInnerR)[1]) / 2];
  h.set([eyeL[0], eyeL[1], 0.34 * Ge, 0], 10 * 4);
  h.set([eyeR[0], eyeR[1], 0.34 * Ge, 0], 11 * 4);

  // ---- painted brows: thick, dark, sharply arched, hugging the eyes (drawn by the shader) ----
  // Placed from the eye geometry (not the natural brows) so they sit close above the squinted lids.
  const brow = new Float32Array(8 * 4);
  const buildBrow = (innerI, outerI, lidI, lift, off) => {
    const a = toUV(P(innerI)), b = toUV(P(outerI)), t = toUV(P(lidI));
    const vLid = t[1] + 0.10 * Ge;                 // upper lid after the squint
    const ext = Math.sign(b[0] - a[0]);            // direction inner -> outer along u
    const along = (f) => a[0] + (b[0] - a[0]) * f;
    const pts = [
      [a[0] - ext * 0.03, vLid - 0.060],
      [along(0.25), vLid - 0.095],
      [along(0.52), vLid - 0.150],
      [along(0.80), vLid - 0.190],
      [b[0] + ext * 0.05, vLid - 0.110],
    ].map(([u, v]) => fromUV(u, v + lift));
    for (let j = 0; j < 4; j++) brow.set([pts[j][0], pts[j][1], pts[j + 1][0], pts[j + 1][1]], off + j * 4);
  };
  buildBrow(LM.eyeInnerL, LM.eyeOuterL, LM.upperLidL, liftL * 0.8, 0);
  buildBrow(LM.eyeInnerR, LM.eyeOuterR, LM.upperLidR, liftR * 0.8, 16);
  const browW = 0.072 * s * p.brows;

  return {
    handles: h,
    brow,
    browW,
    frame: [origin[0], origin[1], s, roll],
    vparams: [vNose, vChin, E, full],
    pparams: [jaw, narrow, mouthOut[0], mouthOut[1]],
    // skin-smoothing ellipse (centre of the face, in source pixels)
    ellipse: [origin[0] + ey[0] * 0.45 * s, origin[1] + ey[1] * 0.45 * s, 0.80 * s, 1.05 * s],
    s,
    roll,
  };
}
