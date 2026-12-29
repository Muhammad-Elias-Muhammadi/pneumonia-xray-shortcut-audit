import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

# imgs aren't in the repo (too big). set CXR_DATA to the folder holding chest_xray/
# or just drop it in data/
DATA = Path(os.environ.get("CXR_DATA", REPO / "data"))
VARIANTS = DATA / "variants"
CACHE = REPO / "cache"
RUNS = REPO / "runs"
RESULTS = REPO / "results"
FIGURES = REPO / "figures"
SPLITS_CSV = REPO / "splits" / "split_assignment.csv"


def image_root(variant="original"):
    # original files, or one of the re-saved copies under data/variants/
    if variant == "original":
        return DATA
    return VARIANTS / variant
