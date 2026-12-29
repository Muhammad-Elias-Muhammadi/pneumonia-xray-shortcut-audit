#!/usr/bin/env bash
# all the training runs for the paper. finished runs get skipped so its safe to restart.
# ~45 min of training in total on one RTX PRO 6000 (not counting the image cache)
set -e
cd "$(dirname "$0")/.."
PY=${PY:-.venv/Scripts/python.exe}
for variant in original uniform_q75; do
  for seed in 0 1 2 3 4; do
    for model in small_cnn resnet18_scratch resnet18 densenet121 efficientnet_b0 convnext_tiny convnext_tiny_tuned; do
      "$PY" scripts/train.py --model "$model" --variant "$variant" --seed "$seed"
    done
  done
done
