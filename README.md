# Smug Chad

A private PWA that applies the Snapchat "Tough Guy" lens look — square jaw, long chin with a broad
flat bottom, hard-arched bold brows, hooded eyes and a smirk — live through the camera or to a photo from your phone.
Everything runs on the device: no servers, no accounts, no analytics.

## How it works

| File | What it does |
| --- | --- |
| `src/tracker.js` | MediaPipe Face Landmarker (478 points, up to 3 faces), with jitter smoothing for video |
| `src/warp.js` | Builds the effect: moves ~120 control points to a shape measured from a real before/after of the lens (jaw outline, chin, brows, lids, mouth), pins the eyes/nose/lips/forehead, fits a thin-plate spline to the *inverse* mapping and samples it on a 48×48 grid in the face's own coordinate frame, plus shading channels for the jaw shadow, cheek hollows and bolder brows |
| `src/renderer.js` | WebGL2: for every output pixel, reads the image at the displaced position (backward warp, so no holes or tearing) and applies the shadow |
| `src/main.js` | Camera / photo / gallery UI, settings sliders and presets |

Because the warp grid is in face coordinates it only has to be recomputed when the face *shape*
changes (expression, head turn), not when the head moves, which keeps the live camera smooth.

## Privacy

- The face model (`public/models/face_landmarker.task`) and the MediaPipe runtime (copied from
  `node_modules` into `public/mediapipe` at build time) are served by the app itself.
- Production builds ship a strict Content-Security-Policy: the page can only load files from its
  own origin and cannot connect anywhere else.
- Saved photos live in the browser's IndexedDB on the phone.
- After the first visit the service worker caches the app and the model, so it works offline.

## Develop

    npm install
    npm run dev        # http://localhost:5173 (localhost counts as secure for the camera)
    npm run build      # builds to dist/
    npm run preview

## Deploy

The camera needs HTTPS. Upload `dist/` to any static host (GitHub Pages, Netlify, Cloudflare Pages…),
open it in your phone's browser and choose "Add to Home Screen" / "Install app".

## Tuning

Slider ranges are in `src/main.js`; presets and defaults are at the top of `src/warp.js`.
The shape itself (how wide the jaw goes, how far the chin drops, brow arch) is in `buildFace()`.
