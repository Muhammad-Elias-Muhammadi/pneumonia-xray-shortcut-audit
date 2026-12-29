# Beyond Saturated Validation: Auditing File Format Shortcuts and External Transfer Gaps in Paediatric Pneumonia Classifiers

Code + notebooks for the paper *Beyond Saturated Validation: Auditing File Format Shortcuts and
External Transfer Gaps in Paediatric Pneumonia Classifiers* ([PDF](paper/main.pdf)). The model is an
ensemble of 3 CNNs trained on the Kermany et al. (2018) paediatric chest x-rays, eval AUC 0.986.
Most of this repo is about how much that number can actually be trusted.

<p align="center">
  <img src="assets/demo.gif" width="860" alt="Screen recording of the demo app: three held-out X-rays are analysed; the first is a pneumonia caught at P=0.982, the second a pneumonia the model misses (P=0.468), the third a normal X-ray it flags by mistake (P=0.810), each with an occlusion map">
</p>

Recorded from the demo app ([`demo.mp4`](assets/demo.mp4)) running locally. Three images from the
held-out evaluation part of the test split: one it gets right, a pneumonia it misses (0.468, the
threshold is 0.706; the paper has 0.708, from the bfloat16 outputs before export) and a normal it flags (0.810). The heat map greys out 64 patches one at a
time and shows where that moves the score the most. Try it yourself on the
[Hugging Face Space](https://huggingface.co/spaces/perceptrons-lab/Pneumonia-Xray-demo); weights and
model card are at [perceptrons-lab/Pneumonia-Xray-ensemble](https://huggingface.co/perceptrons-lab/Pneumonia-Xray-ensemble).

> Research code. Not a medical device. Trained on one hospital's data, and it did badly on the one
> external set I tried (see below).

## What the audit found

- The files give the label away in the training pool. Every normal training image was saved at
  JPEG quality 88-95 with a DPI tag, almost every pneumonia image at ~75 without one. A model that
  only sees file metadata gets AUC 0.9996 there. In the test split the pattern is gone.
- But the networks barely use it. Re-saving an image at the other class's quality moves the
  predicted probability by ~0.001 -- after the resize to 256 px the two versions of an image differ
  by about a quarter of a grey level.
- It isn't really in their features either. From one image's penultimate features a linear probe
  can't tell which quality the file was saved at (AUC 0.52 at best). On the log-odds scale the swap
  moves a normal by +0.03, and the two classes sit about 4 apart.
- Image size is the one that still matters, just not the way I expected. Normal test images are
  bigger than pneumonia ones. The networks don't read the size (shrinking a normal to pneumonia size
  makes it look *more* normal), but all 70 runs lose about 8 points of AUC on normals that are
  size-matched to pneumonia images. Size marks a harder group of normal films, and part of the
  0.986 comes from the easy big ones. Notebook 10.
- Validation can't rank the models: all 7 networks get 0.995-0.999 on val and 0.92-0.97 on test,
  and the seed alone moves one network's test AUC by up to 7.6 points (9.7 on the
  re-encoded files).
- Screening thresholds need a margin. A threshold set for 95% sensitivity on 310 images hit that
  target on the next 308 in only 3 of 10 ensembles. Asking the lower Wilson bound to reach 95% hit
  it in all 10.
- On kids' x-rays from Vietnam (VinDr-PCXR, 1,077 images) the ensemble drops to AUC 0.722 and its
  screening threshold finds 1 of 170 pneumonia cases. Kermany test AUC also doesn't tell you which
  model does better there (Spearman -0.45 over 35 runs on the original files, 0.07 on re-encoded
  ones; only 7 architectures, so don't read much into the minus sign).

## Layout

```
src/cxr/        data, JPEG inspection, preprocessing, models, training loop, statistics, explanations
scripts/        train.py (one run), run_all.sh (all 70), make_variant.py, predict.py, paper_figures.py
notebooks/      01-10, executed, outputs kept
splits/         the patient-grouped split used everywhere
results/        CSV/JSON behind every table in the paper
figures/        every figure the notebooks save (scripts/paper_figures.py draws the paper's versions)
export/         preprocessing.json + label map (the .pt/.onnx weights are on Hugging Face, too big for git)
paper/          main.tex, figures, main.pdf
assets/         demo.gif / demo.mp4
```

| notebook | what it does |
|---|---|
| 01_data_audit | duplicates, patients, image sizes, JPEG quality tables, DPI tags |
| 02_splits_and_metadata | the split, a metadata-only baseline, patient leakage check |
| 03_classical_models | 15 classical models on HOG/LBP/histogram or DenseNet-121 features |
| 04_training_results | 7 networks x 5 seeds x 2 data variants: spread, validation vs test |
| 05_ensemble_and_thresholds | ensembles, patient-level CIs, DeLong, calibration, thresholds, conformal sets |
| 06_shortcut_tests | compression swap, preprocessing attenuation, border vs centre masking |
| 07_robustness_and_explanations | corruptions, occlusion and Grad-CAM, faithfulness against controls |
| 08_external_test | VinDr-PCXR external test: all 70 runs, recalibration, DICOM conversion check |
| 09_export | TorchScript and ONNX export, distillation |
| 10_extra_checks | swap test on log-odds, image size (matched subset, shrinking/stretching), linear probes for JPEG quality |

## Reproducing

Python 3.11 + a CUDA GPU. Install torch for your CUDA version first, then the rest:

```bash
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

Get the data: Kermany et al., Mendeley Data v3,
[doi:10.17632/rscbjbr9sj.3](https://data.mendeley.com/datasets/rscbjbr9sj/3) (CC BY 4.0). The site
needs a browser for the download. Unzip so that `data/chest_xray/{train,val,test}` exists, or set
`CXR_DATA` to wherever it is.

```bash
python scripts/make_variant.py --quality 75     # the re-encoded copy of every file
bash scripts/run_all.sh                          # 70 training runs, 44 GPU-minutes on an RTX PRO 6000
jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
```

`run_all.sh` skips finished runs so it's fine to restart it. Same seed gives close but not bit
identical results (`grid_sample`'s backward pass in the augmentation has no deterministic CUDA
kernel).

## Using the model

```bash
python scripts/predict.py some_xray.jpeg another.png
```

Needs torch, numpy, Pillow, opencv and the `export/` folder with the 3 `.torchscript.pt` files
(run notebook 09, or download them from the Hugging Face repo into `export/`). Prints the calibrated probability of
pneumonia and the call at the screening threshold. Preprocessing, temperature and thresholds are in
`export/preprocessing.json`.

## External test

`notebooks/08_external_test.ipynb` evaluates on VinDr-PCXR (PhysioNet, credentialed access,
doi:10.13026/k8qc-na36). Set `CXR_VINDR` to the folder with `test/` and `image_labels_test.csv`
(the PhysioNet download folder works as is), or put them in `data/vindr_pcxr/`. It checks every
file against PhysioNet's `SHA256SUMS.txt` and drops damaged ones. No VinDr images are in this repo
or in the notebook outputs (restricted licence), only aggregate numbers.

## Licence

Code: MIT. Figures and text: CC BY 4.0. The dataset is not included; the few X-rays shown in
the figures, notebooks and demo recording are from Kermany et al. (2018), CC BY 4.0.
