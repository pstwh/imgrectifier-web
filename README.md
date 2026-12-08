# imgrectifier-web

Flatten photos of documents in the browser. It runs the [imgrectifier](https://github.com/pstwh/imgrectifier) models with
[onnxruntime-web](https://onnxruntime.ai/docs/tutorials/web/), on WebGPU or WebAssembly. Photos never leave the device.

Demo: https://pstwh.github.io/imgrectifier-web/

This is version 0.0.1, the first release. The plan is to keep improving the models and the pipeline release after release,
chasing a flawless result on every photo, while it keeps running well on a plain CPU.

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
npm start
```

Open the printed address. Opening `index.html` straight from the disk does not work, because browsers do not run modules and
workers from files.

## Credits

- [onnxruntime-web](https://github.com/microsoft/onnxruntime)
- [coi-serviceworker](https://github.com/gzuidhof/coi-serviceworker) by Guido Zuidhof, MIT
- [Schibsted Grotesk](https://github.com/schibsted/schibsted-grotesk), SIL Open Font License, see `assets/fonts/OFL.txt`
