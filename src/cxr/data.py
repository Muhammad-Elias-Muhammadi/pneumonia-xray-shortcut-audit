import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import paths

CLASSES = ["NORMAL", "PNEUMONIA"]

# person123_bacteria_456.jpeg / person123_virus_789.jpeg
PNEUMONIA_NAME = re.compile(r"person(\d+)_(bacteria|virus)_\d+", re.I)
# IM-0115-0001.jpeg and NORMAL2-IM-1427-0001.jpeg
NORMAL_NAME = re.compile(r"^(NORMAL2-)?IM-(\d{4})-\d{4}(?:-\d{4})?", re.I)


def parse_name(filename):
    # -> (patient id, subtype). None if the name doesn't match either pattern
    stem = Path(filename).stem
    m = PNEUMONIA_NAME.search(stem)
    if m:
        return f"person{int(m.group(1))}", m.group(2).lower()
    m = NORMAL_NAME.search(stem)
    if m:
        prefix = "N2-" if m.group(1) else ""
        return f"{prefix}IM-{m.group(2)}", "normal"
    return None, "unknown"


def scan(root):
    """One row per image under root/chest_xray/{train,val,test}/{NORMAL,PNEUMONIA}"""
    rows = []
    for path in sorted((root / "chest_xray").glob("*/*/*.jpeg")):
        folder, label = path.parts[-3], path.parts[-2]
        if label not in CLASSES:  # skip anything that isnt NORMAL/PNEUMONIA
            continue
        patient, subtype = parse_name(path.name)
        rows.append({
            "rel": path.relative_to(root).as_posix(),
            "folder": folder,
            "label": label,
            "y": CLASSES.index(label),
            "patient": patient,
            "subtype": subtype,
        })
    return pd.DataFrame(rows)


def md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def load_splits():
    # the patient grouped split from the paper. cols: rel, split, group (+ label, y added here)
    # NB "test" in the csv = the evaluation part in the paper. kept the old name so
    # the file didnt have to be regenerated
    s = pd.read_csv(paths.SPLITS_CSV)
    s["label"] = s["rel"].str.split("/").str[2]
    s["y"] = (s["label"] == "PNEUMONIA").astype(int)
    s["patient"] = [parse_name(r)[0] for r in s["rel"]]
    s["subtype"] = [parse_name(r)[1] for r in s["rel"]]
    return s


def split_index(splits):
    return {name: np.flatnonzero(splits["split"].to_numpy() == name)
            for name in ["train", "val", "test_calibration", "test"]}
