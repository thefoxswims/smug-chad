# Smug Chad

A private, fully on-device PWA that applies the "smug chad" face warp live in the camera
or to a photo from your phone. No servers, no accounts, no analytics.

## How privacy works
- Face tracking (MediaPipe Face Mesh + its model) is bundled in `public/mediapipe` and runs in the browser.
- Saved photos live in the browser's IndexedDB on the phone only.
- Production builds ship a strict Content-Security-Policy: the page may only load files from its own origin.
- After the first visit the service worker caches everything, so it works offline (try airplane mode).

## Deploy (needs HTTPS for the camera)
Upload the contents of `dist/` to any static host: Netlify Drop (drag the folder onto app.netlify.com/drop),
GitHub Pages, Cloudflare Pages, etc. Open the URL in Chrome on Android, then menu -> "Install app" / "Add to Home screen".

## Develop
    npm install
    npm run build      # copies the model files and builds to dist/
    npm run preview    # serve dist/ locally (localhost counts as secure for the camera)

## Tuning the look
`src/handles.js` holds the effect: `B` (overall lower-face strength), per-feature displacements and Gaussian radii.
The in-app sliders scale these live.
