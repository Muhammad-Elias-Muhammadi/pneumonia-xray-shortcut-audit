"""Train one net on one data variant w/ one seed.

    python scripts/train.py --model small_cnn --variant original --seed 0

writes runs/<variant>/<model>/seed<k>/ : weights, history, predictions on every split
(centre view + 3 view TTA avg)
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cxr import data, images, paths  # noqa: E402
from cxr.models import SmallCNN, TransferNet  # noqa: E402
from cxr.training import DEVICE, TTA_VIEWS, freeze_backbone, predict, seed_everything, train  # noqa: E402

# lrs were originally tuned for batch 64 and scaled by sqrt(batch/64) for batch 128.
# keeping that here so the numbers line up with the first runs
SQRT2 = math.sqrt(2)
BACKBONE_LR = {"resnet18": 2e-4, "densenet121": 2e-4, "efficientnet_b0": 2e-4, "convnext_tiny": 1e-4}

# from the optuna search (16 trials, on val). not re-run
TUNED = {"backbone_lr": 1.9031e-4, "head_mult": 5.0, "weight_decay": 2.2296e-4, "dropout": 0.3315,
         "label_smoothing": 0.2, "aug_strength": 1.5, "batch_size": 96}

MODELS = ["small_cnn", "resnet18_scratch", "resnet18", "densenet121", "efficientnet_b0",
          "convnext_tiny", "convnext_tiny_tuned"]


def fit(name, X, y, idx, seed):
    tr, va = idx["train"], idx["val"]
    if name == "small_cnn":
        model = SmallCNN()
        hist = train(model, X, y, tr, va, epochs=30, lr=1e-3 * SQRT2, seed=seed)
        return model, hist

    if name == "resnet18_scratch":
        model = TransferNet("resnet18", pretrained=False)
        hist = train(model, X, y, tr, va, epochs=30, lr=1e-3 * SQRT2, seed=seed)
        return model, hist

    if name == "convnext_tiny_tuned":
        t = TUNED
        model = TransferNet("convnext_tiny", pretrained=True, dropout=t["dropout"])
        hist = train(model, X, y, tr, va, epochs=25, patience=8, seed=seed,
                     lr=t["backbone_lr"] * t["head_mult"], backbone_lr=t["backbone_lr"],
                     weight_decay=t["weight_decay"], label_smoothing=t["label_smoothing"],
                     aug_strength=t["aug_strength"], batch_size=t["batch_size"])
        return model, hist

    # imagenet models: 3 ep head only (backbone frozen), then up to 15 ep on everything
    model = TransferNet(name, pretrained=True)
    freeze_backbone(model, True)
    print(" stage 1: head only")
    h1 = train(model, X, y, tr, va, epochs=3, patience=3, lr=1e-3 * SQRT2, warmup_epochs=0.3, seed=seed)
    freeze_backbone(model, False)
    print(" stage 2: whole network")
    blr = BACKBONE_LR[name] * SQRT2
    h2 = train(model, X, y, tr, va, epochs=15, lr=blr * 10, backbone_lr=blr, seed=seed + 1000)
    for h in h2:
        h["epoch"] += len(h1)
    return model, [dict(h, stage="head") for h in h1] + [dict(h, stage="full") for h in h2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=MODELS)
    ap.add_argument("--variant", default="original")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out = paths.RUNS / args.variant / args.model / f"seed{args.seed}"
    if (out / "predictions.csv").exists():
        print(f"{out} is done already, skipping")
        return
    out.mkdir(parents=True, exist_ok=True)

    splits = data.load_splits()
    idx = data.split_index(splits)
    y = splits["y"].to_numpy().copy()
    X_np = images.build_cache(splits["rel"].tolist(), args.variant)
    X = torch.from_numpy(X_np).unsqueeze(1).to(DEVICE)  # ~380MB as uint8, whole thing lives on the gpu

    print(f"{args.model} | {args.variant} | seed {args.seed}")
    seed_everything(args.seed)
    t0 = time.time()
    model, history = fit(args.model, X, y, idx, args.seed)
    minutes = (time.time() - t0) / 60

    all_rows = np.arange(len(y))
    preds = splits[["rel", "split", "group", "y"]].copy()
    preds["p_center"] = predict(model, X, all_rows)
    preds["p_tta"] = predict(model, X, all_rows, views=TTA_VIEWS)
    preds.to_csv(out / "predictions.csv", index=False)
    pd.DataFrame(history).to_csv(out / "history.csv", index=False)
    torch.save({"config": model.config, "state_dict": {k: v.float().cpu() for k, v in model.state_dict().items()}},
               out / "model.pt")
    (out / "run.json").write_text(json.dumps({
        "model": args.model, "variant": args.variant, "seed": args.seed, "minutes": round(minutes, 2),
        "epochs_run": len(history), "best_val_auc": max(h["val_auc"] for h in history),
        "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }, indent=2))
    print(f"done in {minutes:.1f} min")


if __name__ == "__main__":
    main()
