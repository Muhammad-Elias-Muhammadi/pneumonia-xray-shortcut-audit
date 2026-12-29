from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps
from tqdm.auto import tqdm

from . import paths

CACHE_SIZE = 256
INPUT_SIZE = 224
RESIZE_MODE = "squash"  # from an earlier preprocessing probe (squash vs letterbox vs crop), not re-run here


def to_grey_array(im, draft_to=CACHE_SIZE):
    # draft() = libjpeg decodes at 1/2, 1/4 or 1/8 scale straight from the DCT coeffs.
    # way faster on the 2000px files. every split goes through the same path so it
    # shouldnt add a class difference (checked in nb 06)
    # careful: draft only works on a freshly opened, not yet decoded jpeg
    if draft_to and im.format == "JPEG":
        im.draft("L", (draft_to, draft_to))
    im = ImageOps.exif_transpose(im)
    return np.asarray(im.convert("L"), dtype=np.uint8)


def resize(img, size, mode=RESIZE_MODE):
    h, w = img.shape
    shrinking = min(h, w) > size
    interp = cv2.INTER_AREA if shrinking else cv2.INTER_CUBIC
    if mode == "squash":
        return cv2.resize(img, (size, size), interpolation=interp)
    if mode == "letterbox":
        s = size / max(h, w)
        nh, nw = max(1, round(h * s)), max(1, round(w * s))
        out = np.zeros((size, size), np.uint8)
        y0, x0 = (size - nh) // 2, (size - nw) // 2
        out[y0:y0+nh, x0:x0+nw] = cv2.resize(img, (nw, nh), interpolation=interp)
        return out
    if mode == "center_crop":
        s = size / min(h, w)
        nh, nw = max(size, round(h * s)), max(size, round(w * s))
        r = cv2.resize(img, (nw, nh), interpolation=interp)
        y0, x0 = (nh - size) // 2, (nw - size) // 2
        return r[y0:y0+size, x0:x0+size]
    raise ValueError(f"unknown resize mode {mode!r}")


def prepare(im, size=CACHE_SIZE, mode=RESIZE_MODE):
    return resize(to_grey_array(im, draft_to=size), size, mode)


def prepare_file(path, size=CACHE_SIZE, mode=RESIZE_MODE):
    with Image.open(path) as im:
        return prepare(im, size, mode)


def build_cache(rel_paths, variant="original", size=CACHE_SIZE, mode=RESIZE_MODE, workers=16):
    """All imgs of a variant as one (N, size, size) uint8 array. saved to cache/ the first time.

    row i of the cache == row i of the split file (same order as rel_paths)
    """
    paths.CACHE.mkdir(parents=True, exist_ok=True)
    out_file = paths.CACHE / f"{variant}_{size}_{mode}_{len(rel_paths)}.npy"
    if out_file.exists():
        return np.load(out_file)

    root = paths.image_root(variant)
    X = np.zeros((len(rel_paths), size, size), np.uint8)

    def load(i):
        X[i] = prepare_file(root / rel_paths[i], size, mode)

    with ThreadPoolExecutor(workers) as ex:
        list(tqdm(ex.map(load, range(len(rel_paths))), total=len(rel_paths), desc=f"cache {variant}"))
    np.save(out_file, X)
    return X
