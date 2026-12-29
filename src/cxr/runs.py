import json

import pandas as pd
import torch

from . import paths
from .models import build

LABELS = {
    "small_cnn": "Small CNN (scratch)",
    "resnet18_scratch": "ResNet-18 (scratch)",
    "resnet18": "ResNet-18 (ImageNet)",
    "densenet121": "DenseNet-121 (ImageNet)",
    "efficientnet_b0": "EfficientNet-B0 (ImageNet)",
    "convnext_tiny": "ConvNeXt-Tiny (ImageNet)",
    "convnext_tiny_tuned": "ConvNeXt-Tiny (Optuna-tuned)",
}


def finished(complete_only=True):
    # one row per finished run (variant, model, seed, dir)
    # complete_only: keep a (variant, seed) only when all 7 nets are done -> lets the
    # notebooks run while training is still going
    rows = []
    for f in sorted(paths.RUNS.glob("*/*/seed*/run.json")):
        info = json.loads(f.read_text())
        rows.append({**info, "dir": f.parent})
    runs = pd.DataFrame(rows)
    if complete_only and len(runs):
        n = runs.groupby(["variant", "seed"])["model"].transform("nunique")
        runs = runs[n == len(LABELS)]
    return runs.reset_index(drop=True)


def variants():
    return sorted(finished()["variant"].unique(), key=lambda v: v != "original")


def predictions(variant=None):
    # long format, one row per (run, image). ~400k rows for all 70 runs
    frames = []
    for _, r in finished().iterrows():
        if variant and r["variant"] != variant:
            continue
        p = pd.read_csv(r["dir"] / "predictions.csv")
        p["variant"], p["model"], p["seed"] = r["variant"], r["model"], r["seed"]
        frames.append(p)
    return pd.concat(frames, ignore_index=True)


def load_model(variant, model, seed, device="cuda"):
    ckpt = torch.load(paths.RUNS / variant / model / f"seed{seed}" / "model.pt", map_location="cpu")
    net = build(ckpt["config"])
    net.load_state_dict(ckpt["state_dict"])
    return net.to(device).eval()
