// Copies the face-tracking runtime + model out of node_modules into public/,
// so the app serves everything itself and never fetches from a CDN.
import { cpSync, readdirSync, mkdirSync } from 'node:fs';
const src = 'node_modules/@mediapipe/face_mesh';
const dst = 'public/mediapipe';
mkdirSync(dst, { recursive: true });
for (const f of readdirSync(src)) {
  if (/^(README\.md|index\.d\.ts|package\.json)$/.test(f)) continue;
  cpSync(`${src}/${f}`, `${dst}/${f}`);
}
console.log('MediaPipe assets copied to', dst);
