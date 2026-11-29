// WebGL2 renderer: draws the source image and, inside each face's box, reads the source at the
// position given by that face's displacement grid (a backward warp, so there are no holes),
// then darkens by the contour-shadow channel.
import { GRID } from './warp.js';
import { MAX_FACES } from './tracker.js';

const VERT = `#version 300 es
in vec2 aPos;
void main() { gl_Position = vec4(aPos, 0.0, 1.0); }`;

const FRAG = `#version 300 es
precision highp float;
uniform sampler2D uImg;
uniform sampler2D uField[${MAX_FACES}];
uniform vec4 uFrame[${MAX_FACES}];  // origin.xy (px), ex.xy (unit vector along the eyes)
uniform float uScale[${MAX_FACES}];  // px per face unit
uniform vec4 uExt;                   // grid extent in face units (u0, v0, u1, v1)
uniform int uFaces;
uniform vec2 uSize;      // output size in px (== source size)
uniform float uMirror;   // 1.0 = mirror horizontally
out vec4 outColor;

vec4 field(int i, vec2 uv) {
  // grid point k sits at uv = k/(GRID-1); convert to texel-centre coordinates
  vec2 t = (uv * ${GRID - 1}.0 + 0.5) / ${GRID}.0;
  ${Array.from({ length: MAX_FACES }, (_, i) => `if (i == ${i}) return texture(uField[${i}], t);`).join('\n  ')}
  return vec4(0.0);
}

void main() {
  vec2 p = vec2(gl_FragCoord.x, uSize.y - gl_FragCoord.y);
  if (uMirror > 0.5) p.x = uSize.x - p.x;
  vec2 src = p;
  float shade = 0.0, brow = 0.0;
  for (int i = 0; i < ${MAX_FACES}; i++) {
    if (i >= uFaces) break;
    vec2 ex = uFrame[i].zw, ey = vec2(-ex.y, ex.x);
    vec2 d = (p - uFrame[i].xy) / uScale[i];
    vec2 uv = (vec2(dot(d, ex), dot(d, ey)) - uExt.xy) / (uExt.zw - uExt.xy);
    if (uv.x < 0.0 || uv.y < 0.0 || uv.x > 1.0 || uv.y > 1.0) continue;
    vec4 f = field(i, uv);
    src += (f.x * ex + f.y * ey) * uScale[i];
    shade += f.z;
    brow += f.w;
  }
  vec3 c = texture(uImg, src / uSize).rgb;
  shade = clamp(shade, 0.0, 1.0);
  c = mix(c, c * vec3(0.50, 0.42, 0.38), shade * 0.85);
  // bolder brows: squaring darkens hair far more than the skin around it
  c = mix(c, c * c * vec3(1.0, 0.95, 0.9), clamp(brow, 0.0, 1.0) * 0.9);
  outColor = vec4(c, 1.0);
}`;

function compile(gl, type, src) {
  const s = gl.createShader(type);
  gl.shaderSource(s, src);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error('Shader: ' + gl.getShaderInfoLog(s));
  return s;
}

export class Renderer {
  constructor(canvas) {
    this.canvas = canvas;
    const gl = canvas.getContext('webgl2', { alpha: false, antialias: false, preserveDrawingBuffer: true });
    if (!gl) throw new Error('WebGL2 is not available on this device');
    this.gl = gl;
    const prog = gl.createProgram();
    gl.attachShader(prog, compile(gl, gl.VERTEX_SHADER, VERT));
    gl.attachShader(prog, compile(gl, gl.FRAGMENT_SHADER, FRAG));
    gl.bindAttribLocation(prog, 0, 'aPos');
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));
    this.prog = prog;
    gl.useProgram(prog);
    const u = (n) => gl.getUniformLocation(prog, n);
    this.u = { img: u('uImg'), frame: u('uFrame'), scale: u('uScale'), ext: u('uExt'), faces: u('uFaces'), size: u('uSize'), mirror: u('uMirror') };
    gl.uniform1i(this.u.img, 0);
    for (let i = 0; i < MAX_FACES; i++) gl.uniform1i(u(`uField[${i}]`), 1 + i);

    this.vao = gl.createVertexArray();
    gl.bindVertexArray(this.vao);
    const vb = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vb);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);

    const mkTex = () => {
      const t = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, t);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      return t;
    };
    this.imgTex = mkTex();
    this.fieldTex = [];
    for (let i = 0; i < MAX_FACES; i++) {
      const t = mkTex();
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, GRID, GRID, 0, gl.RGBA, gl.FLOAT, new Float32Array(GRID * GRID * 4));
      this.fieldTex.push(t);
    }
    this.frames = new Float32Array(4 * MAX_FACES);
    this.scales = new Float32Array(MAX_FACES);
    this.uploaded = new Array(MAX_FACES).fill(null);
  }

  /**
   * @param source  video / canvas / ImageBitmap (W x H)
   * @param faces   buildFace() results
   * @param mirror  draw mirrored (selfie camera)
   */
  render(source, W, H, faces, mirror) {
    const { gl, canvas } = this;
    if (canvas.width !== W || canvas.height !== H) { canvas.width = W; canvas.height = H; }
    gl.viewport(0, 0, W, H);
    gl.useProgram(this.prog);
    gl.bindVertexArray(this.vao);

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.imgTex);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, source);

    const n = Math.min(MAX_FACES, faces.length);
    for (let i = 0; i < n; i++) {
      gl.activeTexture(gl.TEXTURE1 + i);
      gl.bindTexture(gl.TEXTURE_2D, this.fieldTex[i]);
      const { field, frame } = faces[i];
      if (this.uploaded[i] !== field) {          // reused grids don't need re-uploading
        gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, GRID, GRID, gl.RGBA, gl.FLOAT, field);
        this.uploaded[i] = field;
      }
      this.frames.set([frame.O[0], frame.O[1], frame.ex[0], frame.ex[1]], i * 4);
      this.scales[i] = frame.s;
      if (i === 0) gl.uniform4fv(this.u.ext, frame.ext);
    }
    for (let i = n; i < MAX_FACES; i++) { gl.activeTexture(gl.TEXTURE1 + i); gl.bindTexture(gl.TEXTURE_2D, this.fieldTex[i]); }
    gl.uniform4fv(this.u.frame, this.frames);
    gl.uniform1fv(this.u.scale, this.scales);
    gl.uniform1i(this.u.faces, n);
    gl.uniform2f(this.u.size, W, H);
    gl.uniform1f(this.u.mirror, mirror ? 1 : 0);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }
}
