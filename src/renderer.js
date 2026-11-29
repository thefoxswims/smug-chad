// WebGL2 renderer.
//   pass 1: the camera image as-is
//   pass 2: the face mesh, drawn at the warped landmark positions but textured from the original
//           ones (so skin is stretched into the new shape), with light edge-preserving smoothing
//   pass 3: painted brows (alpha-blended capsules)
import { MAX_FACES, N_VERTS, SMOOTH_MASK, RING_TRIS } from './handles.js';
import { TRIS as BASE_TRIS } from './mesh.js';

const TRIS = new Uint16Array(BASE_TRIS.length + RING_TRIS.length);
TRIS.set(BASE_TRIS); TRIS.set(RING_TRIS, BASE_TRIS.length);

const VERT = `#version 300 es
precision highp float;
in vec2 aPos;      // where to draw (px)
in vec2 aSrc;      // where to read from (px)
in float aAlpha;   // skin-smoothing strength: 1 on the face, 0 on the jaw outline and outside it
uniform vec2 uSize;
uniform float uMirror;
out vec2 vTex;
out float vAlpha;
void main() {
  vTex = aSrc / uSize;
  vAlpha = aAlpha;
  vec2 q = aPos / uSize;
  gl_Position = vec4((q.x * 2.0 - 1.0) * uMirror, 1.0 - q.y * 2.0, 0.0, 1.0);
}`;

const FRAG = `#version 300 es
precision highp float;
in vec2 vTex;
in float vAlpha;
uniform sampler2D uTex;
uniform vec2 uTexel;
uniform float uSmooth;
out vec4 outColor;
void main() {
  vec3 c = texture(uTex, vTex).rgb;
  if (uSmooth > 0.001) {
    vec3 acc = c;
    float wsum = 1.0;
    for (int ring = 0; ring < 2; ring++) {
      float rad = ring == 0 ? 2.2 : 4.6;
      for (int i = 0; i < 8; i++) {
        float a = float(i) * 0.785398 + float(ring) * 0.39;
        vec2 o = vec2(cos(a), sin(a)) * uTexel * rad;
        vec3 t = texture(uTex, vTex + o).rgb;
        vec3 df = t - c;
        float w = exp(-dot(df, df) / 0.015);
        acc += t * w;
        wsum += w;
      }
    }
    float sm = clamp(uSmooth, 0.0, 1.0) * vAlpha;
    c = mix(c, acc / wsum, sm);
    // calmer, warmer skin: ease off blotchy redness
    float l = dot(c, vec3(0.299, 0.587, 0.114));
    c = mix(c, vec3(l) + (c - vec3(l)) * vec3(0.86, 1.0, 1.0), 0.7 * sm);
  }
  outColor = vec4(c, 1.0);
}`;

const BROW_VERT = `#version 300 es
precision highp float;
in vec2 aPos;
uniform vec2 uSize;
uniform float uMirror;
out vec2 vOut;
void main() {
  vOut = aPos * uSize;
  gl_Position = vec4((aPos.x * 2.0 - 1.0) * uMirror, 1.0 - aPos.y * 2.0, 0.0, 1.0);
}`;

const BROW_FRAG = `#version 300 es
precision highp float;
precision highp int;
in vec2 vOut;
uniform int uFaces;
uniform vec4 uBr[${8 * MAX_FACES}];
uniform float uBrW[${MAX_FACES}];
out vec4 outColor;
const float RJ[5] = float[5](1.0, 1.0, 0.92, 0.78, 0.5);
void main() {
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
      brow = max(brow, 1.0 - smoothstep(r * 0.25, r, dist));
    }
  }
  if (brow <= 0.001) discard;
  float n = fract(sin(dot(floor(vOut * 0.7), vec2(12.9898, 78.233))) * 43758.5453);
  vec3 col = vec3(0.13, 0.075, 0.045) * (0.7 + 0.6 * n);
  outColor = vec4(col, brow * 0.8);
}`;

function compile(gl, type, src) {
  const s = gl.createShader(type);
  gl.shaderSource(s, src);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error('Shader error: ' + gl.getShaderInfoLog(s));
  return s;
}
function program(gl, vs, fs) {
  const p = gl.createProgram();
  gl.attachShader(p, compile(gl, gl.VERTEX_SHADER, vs));
  gl.attachShader(p, compile(gl, gl.FRAGMENT_SHADER, fs));
  gl.bindAttribLocation(p, 0, 'aPos');
  gl.bindAttribLocation(p, 1, 'aSrc');
  gl.bindAttribLocation(p, 2, 'aAlpha');
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
  return p;
}

export class Renderer {
  constructor(canvas) {
    this.canvas = canvas;
    const gl = canvas.getContext('webgl2', { alpha: false, antialias: true, premultipliedAlpha: false });
    if (!gl) throw new Error('WebGL2 is not supported on this device');
    this.gl = gl;

    this.progMesh = program(gl, VERT, FRAG);
    this.progBrow = program(gl, BROW_VERT, BROW_FRAG);
    const um = (n) => gl.getUniformLocation(this.progMesh, n);
    this.um = { size: um('uSize'), mirror: um('uMirror'), tex: um('uTex'), texel: um('uTexel'), smooth: um('uSmooth') };
    const ub = (n) => gl.getUniformLocation(this.progBrow, n);
    this.ub = { size: ub('uSize'), mirror: ub('uMirror'), faces: ub('uFaces'), Br: ub('uBr[0]'), BrW: ub('uBrW[0]') };

    // Dynamic vertex buffer: 4 vertices of the full-screen quad, then 468 per face. 5 floats per vertex.
    this.vao = gl.createVertexArray();
    gl.bindVertexArray(this.vao);
    this.vbo = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.vbo);
    gl.bufferData(gl.ARRAY_BUFFER, (4 + N_VERTS * MAX_FACES) * 20, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 20, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 2, gl.FLOAT, false, 20, 8);
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 1, gl.FLOAT, false, 20, 16);
    this.verts = new Float32Array((4 + N_VERTS * MAX_FACES) * 5);

    // Index buffer for up to MAX_FACES faces (triangles of the mesh, offset per face).
    const idx = new Uint16Array(TRIS.length * MAX_FACES);
    for (let f = 0; f < MAX_FACES; f++) for (let i = 0; i < TRIS.length; i++) idx[f * TRIS.length + i] = 4 + f * N_VERTS + TRIS[i];
    this.ibo = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.ibo);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, idx, gl.STATIC_DRAW);

    // Unit quad for the brow pass.
    this.quadVao = gl.createVertexArray();
    gl.bindVertexArray(this.quadVao);
    const qb = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, qb);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([0, 0, 1, 0, 0, 1, 1, 1]), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);

    this.tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, this.tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

    this.bufBr = new Float32Array(MAX_FACES * 8 * 4);
    this.bufBrW = new Float32Array(MAX_FACES);
  }

  /**
   * @param source  HTMLVideoElement | canvas | ImageBitmap
   * @param W,H     source pixel size
   * @param faces   array of computeFace() results
   * @param opts    { mirror, smooth }
   */
  render(source, W, H, faces, opts = {}) {
    const { gl, canvas } = this;
    if (canvas.width !== W || canvas.height !== H) { canvas.width = W; canvas.height = H; }
    gl.viewport(0, 0, W, H);
    gl.disable(gl.CULL_FACE);
    gl.disable(gl.DEPTH_TEST);
    const mirror = opts.mirror ? -1 : 1;
    const nf = Math.min(faces.length, MAX_FACES);

    // Fill vertex data: quad first, then each face.
    const v = this.verts;
    const quad = [0, 0, W, 0, 0, H, W, H];
    for (let i = 0; i < 4; i++) { v[i * 5] = quad[i * 2]; v[i * 5 + 1] = quad[i * 2 + 1]; v[i * 5 + 2] = quad[i * 2]; v[i * 5 + 3] = quad[i * 2 + 1]; v[i * 5 + 4] = 1; }
    for (let f = 0; f < nf; f++) {
      const { pos, src } = faces[f];
      let o = (4 + f * N_VERTS) * 5;
      for (let i = 0; i < N_VERTS; i++, o += 5) {
        v[o] = pos[i * 2]; v[o + 1] = pos[i * 2 + 1]; v[o + 2] = src[i * 2]; v[o + 3] = src[i * 2 + 1]; v[o + 4] = SMOOTH_MASK[i];
      }
    }

    gl.useProgram(this.progMesh);
    gl.bindVertexArray(this.vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.vbo);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, v, 0, (4 + nf * N_VERTS) * 5);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.ibo);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, source);
    gl.uniform2f(this.um.size, W, H);
    gl.uniform1f(this.um.mirror, mirror);
    gl.uniform1i(this.um.tex, 0);
    gl.uniform2f(this.um.texel, 1 / W, 1 / H);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);

    gl.uniform1f(this.um.smooth, 0);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);                       // pass 1: untouched image
    if (nf > 0) {
      gl.uniform1f(this.um.smooth, opts.smooth ?? 0);
      gl.drawElements(gl.TRIANGLES, nf * TRIS.length, gl.UNSIGNED_SHORT, 0);   // pass 2: warped face
    }

    if (nf > 0) {                                                   // pass 3: painted brows
      this.bufBr.fill(0); this.bufBrW.fill(0);
      for (let f = 0; f < nf; f++) { this.bufBr.set(faces[f].brow, f * 32); this.bufBrW[f] = faces[f].browW; }
      gl.useProgram(this.progBrow);
      gl.bindVertexArray(this.quadVao);
      gl.uniform2f(this.ub.size, W, H);
      gl.uniform1f(this.ub.mirror, mirror);
      gl.uniform1i(this.ub.faces, nf);
      gl.uniform4fv(this.ub.Br, this.bufBr);
      gl.uniform1fv(this.ub.BrW, this.bufBrW);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      gl.disable(gl.BLEND);
    }
  }
}
