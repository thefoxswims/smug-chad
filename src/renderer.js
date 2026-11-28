// WebGL2 renderer: draws the image on a fine grid whose texture coordinates are
// pulled by Gaussian "liquify" handles (inverse warp), then lightly smooths skin.
import { K, MAX_FACES, RADII, N_BLEND, N_ANCHOR } from './handles.js';

const GRID = 128;

const f = (n) => (Number.isInteger(n) ? n.toFixed(1) : String(n));

const VERT = `#version 300 es
precision highp float;
in vec2 aUV;
uniform vec2 uSize;
uniform int uFaces;
uniform float uMirror;
uniform vec4 uA[${K * MAX_FACES}];
uniform float uS[${MAX_FACES}];
uniform vec4 uE[${MAX_FACES}];
uniform float uRoll[${MAX_FACES}];
const float RR[${K}] = float[${K}](${RADII.map(f).join(',')});
out vec2 vTex;
out float vMask;
void main() {
  vec2 p = aUV * uSize;
  vec2 d = vec2(0.0);
  for (int fi = 0; fi < ${MAX_FACES}; fi++) {
    if (fi >= uFaces) break;
    float r0 = uS[fi];
    // Normalised blend of lower-face handles + zero-displacement anchors.
    vec2 num = vec2(0.0);
    float den = 0.15;
    for (int k = 0; k < ${N_BLEND + N_ANCHOR}; k++) {
      vec4 h = uA[fi * ${K} + k];
      vec2 q = p - h.xy;
      float r = RR[k] * r0;
      float w = exp(-dot(q, q) / (2.0 * r * r));
      num += h.zw * w;
      den += w;
    }
    d += num / den;
    // Small additive local nudges (eyes, brows, mouth corners).
    for (int k = ${N_BLEND + N_ANCHOR}; k < ${K}; k++) {
      vec4 h = uA[fi * ${K} + k];
      vec2 q = p - h.xy;
      float r = RR[k] * r0;
      d += h.zw * exp(-dot(q, q) / (2.0 * r * r));
    }
  }
  vec2 src = p - d;
  vTex = src / uSize;
  float m = 0.0;
  for (int fi = 0; fi < ${MAX_FACES}; fi++) {
    if (fi >= uFaces) break;
    vec4 e = uE[fi];
    float c = cos(-uRoll[fi]), s = sin(-uRoll[fi]);
    vec2 q = src - e.xy;
    vec2 l = vec2(c * q.x - s * q.y, s * q.x + c * q.y) / e.zw;
    m = max(m, 1.0 - smoothstep(0.7, 1.05, length(l)));
  }
  vMask = m;
  gl_Position = vec4((aUV.x * 2.0 - 1.0) * uMirror, 1.0 - aUV.y * 2.0, 0.0, 1.0);
}`;

const FRAG = `#version 300 es
precision highp float;
in vec2 vTex;
in float vMask;
uniform sampler2D uTex;
uniform vec2 uTexel;
uniform float uSmooth;
out vec4 outColor;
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
      size: u('uSize'), faces: u('uFaces'), mirror: u('uMirror'), A: u('uA[0]'), S: u('uS[0]'),
      E: u('uE[0]'), Roll: u('uRoll[0]'), tex: u('uTex'), texel: u('uTexel'), smooth: u('uSmooth'),
    };
    this.bufA = new Float32Array(K * MAX_FACES * 4);
    this.bufS = new Float32Array(MAX_FACES);
    this.bufE = new Float32Array(MAX_FACES * 4);
    this.bufR = new Float32Array(MAX_FACES);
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
    this.bufA.fill(0); this.bufS.fill(1); this.bufE.fill(1); this.bufR.fill(0);
    for (let i = 0; i < nf; i++) {
      this.bufA.set(faces[i].handles, i * K * 4);
      this.bufS[i] = faces[i].s;
      this.bufE.set(faces[i].ellipse, i * 4);
      this.bufR[i] = faces[i].roll;
    }
    gl.uniform2f(u.size, W, H);
    gl.uniform1i(u.faces, nf);
    gl.uniform1f(u.mirror, opts.mirror ? -1 : 1);
    gl.uniform4fv(u.A, this.bufA);
    gl.uniform1fv(u.S, this.bufS);
    gl.uniform4fv(u.E, this.bufE);
    gl.uniform1fv(u.Roll, this.bufR);
    gl.uniform1i(u.tex, 0);
    gl.uniform2f(u.texel, 1 / W, 1 / H);
    gl.uniform1f(u.smooth, opts.smooth ?? 0);
    gl.disable(gl.CULL_FACE);
    gl.drawElements(gl.TRIANGLES, this.indexCount, gl.UNSIGNED_INT, 0);
  }
}
