# imgrectifier-web

A browser demo of [imgrectifier](https://github.com/pstwh/imgrectifier), the Python library that flattens photos of
documents. It runs the same models with [onnxruntime-web](https://onnxruntime.ai/docs/tutorials/web/), on WebGPU or
WebAssembly, and photos never leave the device.

The demo is for trying it out. The Python library is much faster and already has newer models: version 0.2.0 takes about 0.6 s
per photo on a CPU, against 4 to 8 s here on WebAssembly. It also has the text straightening and color correction steps the
browser skips.

Demo: https://pstwh.github.io/imgrectifier-web/

This is version 0.1.0 and runs the models of imgrectifier 0.1.0, downloaded from its GitHub release. The plan is to keep
improving the models and the pipeline release after release, chasing a flawless result on every photo, while it keeps running
well on a plain CPU.

| ID card | Recipe card |
|---|---|
| <img src="docs/id-card.jpg" width="420" /> | <img src="docs/recipe.jpg" width="420" /> |

## Speed

| runs on | per photo |
|---|---|
| WebGPU (RTX 3090) | 1 - 2 s |
| WebAssembly (Ryzen 9 5950X) | 4 - 8 s, or about 3 s with "Faster" |

## Run locally

```bash
npm install
npm run models
npm start
```

`npm run models` downloads the models of the release set in `js/config.js` into `models/` and checks them against their sha256.

Open the printed address. Opening `index.html` straight from the disk does not work, because browsers do not run modules and
workers from files.

## Credits

- [onnxruntime-web](https://github.com/microsoft/onnxruntime)
- [coi-serviceworker](https://github.com/gzuidhof/coi-serviceworker) by Guido Zuidhof, MIT
- [Schibsted Grotesk](https://github.com/schibsted/schibsted-grotesk), SIL Open Font License, see `assets/fonts/OFL.txt`
