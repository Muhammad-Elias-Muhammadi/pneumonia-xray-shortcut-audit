"""Re-save every image as grey JPEG at one quality, no dpi / metadata.

    python scripts/make_variant.py --quality 75

-> data/variants/uniform_q75/chest_xray/... (same file names)
q75 is what most of the pneumonia files and all the test normals already are, so in
practice this mostly changes the 1340 train normals (saved at 88-95)
"""
import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cxr import data, paths  # noqa: E402
from cxr.jpeg import reencode_file  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quality", type=int, default=75)
    args = ap.parse_args()

    name = f"uniform_q{args.quality}"
    src_root, dst_root = paths.DATA, paths.VARIANTS / name
    rels = data.load_splits()["rel"].tolist()

    def work(rel):
        dst = dst_root / rel
        if not dst.exists():  # so it can be restarted
            reencode_file(src_root / rel, dst, args.quality)

    with ThreadPoolExecutor(16) as ex:
        list(tqdm(ex.map(work, rels), total=len(rels), desc=name))
    print(f"{len(rels)} images in {dst_root}")


if __name__ == "__main__":
    main()
