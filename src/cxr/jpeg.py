# jpeg header stuff: quality estimate, dpi tag etc. + re-saving
import io
from pathlib import Path

import numpy as np
from PIL import Image

# Table K.1 from the JPEG spec (luminance). libjpeg scales this by quality so
# comparing a file's table to it gives back the quality setting
STD_LUMA = np.array([
    16, 11, 10, 16, 24, 40, 51, 61,
    12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77,
    24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101,
    72, 92, 95, 98, 112, 100, 103, 99,
])


def estimate_quality(luma_table):
    # inverse of libjpeg's scaling. exact for libjpeg files w/ std tables, approx otherwise.
    # pillow gives the table in zigzag order but we only use the mean ratio so order doesnt matter
    scale = np.mean(np.asarray(luma_table) / STD_LUMA) * 100
    if scale <= 100:
        return round((200 - scale) / 2, 1)
    return round(5000 / scale, 1)


def file_info(path):
    path = Path(path)
    with Image.open(path) as im:
        tables = getattr(im, "quantization", None) or {}
        return {
            "width": im.width,
            "height": im.height,
            "mode": im.mode,
            "bytes": path.stat().st_size,
            "bytes_per_pixel": path.stat().st_size / (im.width * im.height),
            "jpeg_quality": estimate_quality(tables[0]) if 0 in tables else np.nan,
            "n_qtables": len(tables),
            "has_dpi": "dpi" in im.info,
            "has_jfif": "jfif" in im.info,
            "progressive": bool(im.info.get("progressive", 0)),
        }


def reencode(img, quality):
    # grey copy saved at `quality`, no dpi/exif, then opened again (lazy, like a file on disk)
    buf = io.BytesIO()
    img.convert("L").save(buf, "JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf)


def reencode_file(src, dst, quality):
    dst.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as im:
        im.convert("L").save(dst, "JPEG", quality=quality)
