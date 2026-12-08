import argparse
import json
from pathlib import Path

import numpy as np

import imgrectifier


def dump(path, array):
    np.ascontiguousarray(array).tofile(path)


def main():
    parser = argparse.ArgumentParser(description="Write Python reference outputs for the JavaScript parity check")
    parser.add_argument("images", nargs="+")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rectifier = imgrectifier.Rectifier(device="cpu")
    cases = []
    for index, source in enumerate(args.images):
        image = imgrectifier.load_image(source)
        name = f"case{index}"
        geometry = rectifier.geometry_estimator.estimate(image)
        refined = rectifier.mesh_refiner.refine(image, geometry.flow)
        result = rectifier.rectify(image, text_straightening=False)
        dump(out / f"{name}.rgb", image)
        dump(out / f"{name}.geometry.f32", geometry.flow)
        dump(out / f"{name}.refined.f32", refined)
        dump(out / f"{name}.result.rgb", result.image)
        cases.append({"name": name, "source": str(source), "width": image.shape[1], "height": image.shape[0],
                      "result_width": result.image.shape[1], "result_height": result.image.shape[0],
                      "geometry": geometry.info, "orientation": result.orientation, "aspect": geometry.aspect})
    (out / "cases.json").write_text(json.dumps(cases, indent=2))


if __name__ == "__main__":
    main()
