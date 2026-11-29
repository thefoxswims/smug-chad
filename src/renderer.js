// WebGL2 renderer: draws the image on a fine grid whose texture coordinates are
// pulled by Gaussian "liquify" handles (inverse warp), then lightly smooths skin.
import { K, MAX_FACES, RADII } from './handles.js';

const GRID = 128;

const f = (n) => (Number.isInteger(n) ? n.toFixed(1) : String(n));

const VERT = `#version 300 es
precision highp float;
in vec2 aUV;
uniform vec2 uSize;
uniform int uFaces;
uniform float uMirror;
uniform vec4 uA[${K * MAX_FACES}];     // local handles: centre.xy, displacement.xy
uniform vec4 uF[${MAX_FACES}];         // face frame: origin.xy, s, roll
uniform vec4 uV[${MAX_FACES}];         // vNose, vChin, E (chin push), unused
uniform vec4 uP[${MAX_FACES}];         // jaw widening, mouth narrowing, mouthU, mouthV (output frame)
uniform vec4 uE[${MAX_FACES}];         // skin-smoothing ellipse
const float RR[${K}] = float[${K}](${RADII.map(f).join(',')});
out vec2 vTex;
out float vMask;
out vec2 vOut;
void main() {
  vec2 p = aUV * uSize;
  vOut = p;
  vec2 d = vec2(0.0);
  for (int fi = 0; fi < ${MAX_FACES}; fi++) {
    if (fi >= uFaces) break;
    vec4 F = uF[fi];
    float s = F.z;
    vec2 ex = vec2(cos(F.w), sin(F.w));
    vec2 ey = vec2(-ex.y, ex.x);
    vec2 rel = (p - F.xy) / s;
    float u = dot(rel, ex), v = dot(rel, ey);
    vec4 V = uV[fi], P = uP[fi];
    float E = V.z;

    // 1) Long chin: push the lower face down, smoothly, fading out at the sides of the face.
    float side = 1.0 - smoothstep(0.75, 1.35, abs(u));
    float dv = E * smoothstep(V.x, V.y + E, v) * side;

    // 2) Wide jaw: widen the lower face, strongest around the chin, easing off down the neck.
    float jawBand = smoothstep(V.x + 0.2 + 0.4 * E, V.y + E - 0.1, v) * (1.0 - 0.45 * smoothstep(V.y + E + 0.3, V.y + E + 1.0, v));
    float du = u * P.x * jawBand * (1.0 - smoothstep(0.9, 1.9, abs(u)));

    // 3) Narrower mouth: squeeze horizontally about the (stretched) mouth centre.
    float gm = exp(-(pow((u - P.z) / 0.50, 2.0) + pow((v - P.w) / 0.20, 2.0)) * 0.5);
    du -= (u - P.z) * P.y * gm;
    dv -= (v - P.w) * V.w * gm;     // fuller, pouty lips (sample a smaller range = magnify)

    d += (du * ex + dv * ey) * s;

    // 4) Local handles: lids, brows, smirk (additive), and eye shrink (scale about the eye).
    for (int k = 0; k < ${K}; k++) {
      vec4 h = uA[fi * ${K} + k];
      vec2 q = p - h.xy;
      float r = RR[k] * s;
      float g = exp(-dot(q, q) / (2.0 * r * r));
      if (k < 10) d += h.zw * g;
      else d -= q * h.z * g;
    }
  }
  vec2 src = p - d;
  vTex = src / uSize;
  float m = 0.0;
  for (int fi = 0; fi < ${MAX_FACES}; fi++) {
    if (fi >= uFaces) break;
    vec4 e = uE[fi];
    float roll = uF[fi].w;
    float c = cos(-roll), sn = sin(-roll);
    vec2 q = src - e.xy;
    vec2 l = vec2(c * q.x - sn * q.y, sn * q.x + c * q.y) / e.zw;
    m = max(m, 1.0 - smoothstep(0.7, 1.05, length(l)));
  }
  vMask = m;
  gl_Position = vec4((aUV.x * 2.0 - 1.0) * uMirror, 1.0 - aUV.y * 2.0, 0.0, 1.0);
}`;

const FRAG = `#version 300 es
precision highp float;
precision highp int;
in vec2 vTex;
in float vMask;
in vec2 vOut;
uniform sampler2D uTex;
uniform vec2 uTexel;
uniform float uSmooth;
uniform int uFaces;
uniform vec4 uBr[${8 * MAX_FACES}];
uniform float uBrW[${MAX_FACES}];
out vec4 outColor;
const float RJ[5] = float[5](1.0, 1.0, 0.92, 0.78, 0.5);
void main() {
  vec3 c = texture(uTex, vTex).rgb;
  float amt = vMask * uSmooth;
  if (amt > 0.001) {
    vec3 acc = c;
    float wsum = 1.0;
    for (int i = 0; i < 8; i++) {
      float a = float(i) * 0.785398;
      vec2 o = vec2(cos(a), sin(a)) * uTexel * 2.2;
      vec3 t = texture(uTex, vTex + o).rgb;
      vec3 df = t - c;
      float w = exp(-dot(df, df) / 0.012);
      acc += t * w;
      wsum += w;
    }
    c = mix(c, acc / wsum, clamp(amt, 0.0, 1.0));
  }
  // Painted brows (capsule segments, thick at the inner end, tapering outwards).
  float brow = 0.0;
  for (int f = 0; f < ${MAX_FACES}; f++) {
    if (f >= uFaces) break;
    float th = uBrW[f];
    if (th <= 0.0) continue;
    for (int i = 0; i < 8; i++) {
      vec4 sg = uBr[f * 8 + i];
      int j = i % 4;
      vec2 pa = vOut - sg.xy, ba = sg.zw - sg.xy;
      float h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-4), 0.0, 1.0);
      float dist = length(pa - ba * h);
      float r = th * mix(RJ[j], RJ[j + 1], h);
      brow = max(brow, 1.0 - smoothstep(r * 0.55, r, dist));
    }
  }
  c = mix(c, c * 0.16 + vec3(0.032, 0.022, 0.016), brow * 0.92);
  outColor = vec4(c, 1.0);
}`;

function compile(gl, type, src) {
  const s = gl.createShader(type);
  gl.shaderSource(s, src);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
    throw new Error('Shader error: ' + gl.getShaderInfoLog(s));
  }
  return s;
}

export class Renderer {
  constructor(canvas) {
    this.canvas = canvas;
    const gl = canvas.getContext('webgl2', { alpha: false, antialias: false, premultipliedAlpha: false });
    if (!gl) throw new Error('WebGL2 is not supported on this device');
    this.gl = gl;

    const prog = gl.createProgram();
    gl.attachShader(prog, compile(gl, gl.VERTEX_SHADER, VERT));
    gl.attachShader(prog, compile(gl, gl.FRAGMENT_SHADER, FRAG));
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));
    this.prog = prog;
    gl.useProgram(prog);

    // Grid geometry.
    const verts = new Float32Array((GRID + 1) * (GRID + 1) * 2);
    let n = 0;
    for (let y = 0; y <= GRID; y++) for (let x = 0; x <= GRID; x++) { verts[n++] = x / GRID; verts[n++] = y / GRID; }
    const idx = new Uint32Array(GRID * GRID * 6);
    n = 0;
    for (let y = 0; y < GRID; y++) for (let x = 0; x < GRID; x++) {
      const i = y * (GRID + 1) + x;
      idx[n++] = i; idx[n++] = i + 1; idx[n++] = i + GRID + 1;
      idx[n++] = i + 1; idx[n++] = i + GRID + 2; idx[n++] = i + GRID + 1;
    }
    this.indexCount = idx.length;
    this.vao = gl.createVertexArray();
    gl.bindVertexArray(this.vao);
    const vb = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vb);
    gl.bufferData(gl.ARRAY_BUFFER, verts, gl.STATIC_DRAW);
    const loc = gl.getAttribLocation(prog, 'aUV');
    gl.enableVertexAttribArray(loc);
    gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
    const ib = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ib);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, idx, gl.STATIC_DRAW);

    this.tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, this.tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

    const u = (name) => gl.getUniformLocation(prog, name);
    this.u = {
      size: u('uSize'), faces: u('uFaces'), mirror: u('uMirror'), A: u('uA[0]'), F: u('uF[0]'),
      V: u('uV[0]'), P: u('uP[0]'), E: u('uE[0]'), Br: u('uBr[0]'), BrW: u('uBrW[0]'), tex: u('uTex'), texel: u('uTexel'), smooth: u('uSmooth'),
    };
    this.bufA = new Float32Array(K * MAX_FACES * 4);
    this.bufF = new Float32Array(MAX_FACES * 4);
    this.bufV = new Float32Array(MAX_FACES * 4);
    this.bufP = new Float32Array(MAX_FACES * 4);
    this.bufE = new Float32Array(MAX_FACES * 4);
    this.bufBr = new Float32Array(MAX_FACES * 8 * 4);
    this.bufBrW = new Float32Array(MAX_FACES);
  }

  /**
   * @param source  HTMLVideoElement | ImageBitmap | canvas
   * @param W,H     source pixel size
   * @param faces   array of computeFace() results
   * @param opts    { mirror, smooth }
   */
  render(source, W, H, faces, opts = {}) {
    const { gl, canvas, u } = this;
    if (canvas.width !== W || canvas.height !== H) { canvas.width = W; canvas.height = H; }
    gl.viewport(0, 0, W, H);
    gl.useProgram(this.prog);
    gl.bindVertexArray(this.vao);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, source);

    const nf = Math.min(faces.length, MAX_FACES);
    this.bufA.fill(0); this.bufF.fill(1); this.bufV.fill(0); this.bufP.fill(0); this.bufE.fill(1); this.bufBr.fill(0); this.bufBrW.fill(0);
    for (let i = 0; i < nf; i++) {
      this.bufA.set(faces[i].handles, i * K * 4);
      this.bufF.set(faces[i].frame, i * 4);
      this.bufV.set(faces[i].vparams, i * 4);
      this.bufP.set(faces[i].pparams, i * 4);
      this.bufE.set(faces[i].ellipse, i * 4);
      this.bufBr.set(faces[i].brow, i * 32);
      this.bufBrW[i] = faces[i].browW;
    }
    gl.uniform2f(u.size, W, H);
    gl.uniform1i(u.faces, nf);
    gl.uniform1f(u.mirror, opts.mirror ? -1 : 1);
    gl.uniform4fv(u.A, this.bufA);
    gl.uniform4fv(u.F, this.bufF);
    gl.uniform4fv(u.V, this.bufV);
    gl.uniform4fv(u.P, this.bufP);
    gl.uniform4fv(u.E, this.bufE);
    gl.uniform4fv(u.Br, this.bufBr);
    gl.uniform1fv(u.BrW, this.bufBrW);
    gl.uniform1i(u.tex, 0);
    gl.uniform2f(u.texel, 1 / W, 1 / H);
    gl.uniform1f(u.smooth, opts.smooth ?? 0);
    gl.disable(gl.CULL_FACE);
    gl.drawElements(gl.TRIANGLES, this.indexCount, gl.UNSIGNED_INT, 0);
  }
}
