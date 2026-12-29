"""P(pneumonia) for chest x-ray files, using the exported ensemble.

    python scripts/predict.py image1.jpeg image2.png ...

needs torch, numpy, Pillow, opencv + the export/ folder from notebook 09.
Trained on paediatric xrays from ONE hospital. research model, not a diagnostic device.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps

EXPORT = Path(__file__).resolve().parent.parent / "export"


def load_image(path, size):
    with Image.open(path) as im:
        if im.format == "JPEG":
            im.draft("L", (size, size))  # same reduced-scale decode as training
        im = ImageOps.exif_transpose(im).convert("L")
        a = np.asarray(im, dtype=np.uint8)
    # same resize as src/cxr/images.py. PIL's BOX filter here gave a slightly lower AUC (0.984 vs 0.986)
    interp = cv2.INTER_AREA if min(a.shape) > size else cv2.INTER_CUBIC
    return cv2.resize(a, (size, size), interpolation=interp)


def main(files):
    if not files:
        sys.exit(__doc__)
    contract = json.loads((EXPORT / "preprocessing.json").read_text())
    models = [torch.jit.load(EXPORT / f, map_location="cpu").eval() for f in contract["model_files"]]
    size, T = contract["resize"]["size"], contract["temperature"]
    t_screen = contract["thresholds"]["screening (sensitivity 0.95 on calibration part)"]

    for f in files:
        try:
            x = torch.as_tensor(load_image(f, size))[None, None]
        except (OSError, ValueError) as err:
            print(f"{f}: could not read ({err})")
            continue
        with torch.no_grad():
            p = float(np.mean([m(x).item() for m in models]))
        p = float(np.clip(p, 1e-6, 1 - 1e-6))
        p = 1 / (1 + np.exp(-np.log(p/(1 - p)) / T))  # temperature scaling, T from nb 05
        flag = "PNEUMONIA" if p >= t_screen else "normal"
        print(f"{f}: P(pneumonia) = {p:.3f}  ->  {flag} at screening threshold {t_screen:.3f}")


if __name__ == "__main__":
    main(sys.argv[1:])
