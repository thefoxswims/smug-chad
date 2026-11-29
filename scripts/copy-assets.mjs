// Copies the MediaPipe vision runtime (JS loader + WebAssembly) out of node_modules into
// public/mediapipe so the app serves it itself. Nothing is ever fetched from a CDN.
// The face model lives in public/models/face_landmarker.task (committed to the repo).
import { copyFileSync, mkdirSync, existsSync } from 'node:fs';

const src = 'node_modules/@mediapipe/tasks-vision/wasm';
const dst = 'public/mediapipe';
mkdirSync(dst, { recursive: true });
for (const f of ['vision_wasm_internal.js', 'vision_wasm_internal.wasm']) {
  copyFileSync(`${src}/${f}`, `${dst}/${f}`);
}
if (!existsSync('public/models/face_landmarker.task')) {
  console.error('Missing public/models/face_landmarker.task');
  process.exit(1);
}
console.log('MediaPipe runtime copied to', dst);
