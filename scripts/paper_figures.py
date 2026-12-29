"""Draw the ten figures of the paper from the saved results (PNG at 400 dpi and PDF).

python scripts/paper_figures.py OUT_DIR [figure numbers]

Figures 6 and 10 need the per-run predictions and weights in runs/; the others only read results/.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from cxr import data, paths, runs, stats

WIDTH = 6.3  # inches, the text width of the paper, so font sizes below are the printed sizes
VARIANTS = ["original", "uniform_q75"]
VARIANT_NAMES = {"original": "original files", "uniform_q75": "re-encoded files"}
VARIANT_COLOURS = {"original": "#c2410c", "uniform_q75": "#2a78d6"}
GREY = "#666666"

MODELS = list(runs.LABELS)
NET_NAMES = {"small_cnn": "Small CNN,\nscratch", "resnet18_scratch": "ResNet-18,\nscratch",
             "resnet18": "ResNet-18,\nImageNet", "densenet121": "DenseNet-121,\nImageNet",
             "efficientnet_b0": "EfficientNet-B0,\nImageNet", "convnext_tiny": "ConvNeXt-T,\nImageNet",
             "convnext_tiny_tuned": "ConvNeXt-T,\ntuned"}
NET_COLOURS = dict(zip(MODELS, ["#257de0", "#f47230", "#00a37f", "#d99400", "#d6538a", "#191919", "#6a4ce2"]))
NET_MARKERS = dict(zip(MODELS, ["o", "s", "^", "D", "v", "P", "X"]))

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5,
                     "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "legend.frameon": False,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.7,
                     "pdf.fonttype": 42, "axes.axisbelow": True})


def save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=400, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def panel(ax, letter, title=""):
    ax.set_title(f"({letter}) {title}".strip(), loc="left")


def grouped_bars(ax, table, value, err_width=0.8):
    for k, v in enumerate(VARIANTS):
        g = table[table["trained on"] == v].groupby("model")[value]
        ax.barh(np.arange(len(MODELS)) + (k - 0.5) * 0.38, g.mean().reindex(MODELS), 0.36,
                xerr=g.std().reindex(MODELS), color=VARIANT_COLOURS[v],
                error_kw={"lw": err_width, "ecolor": "#191919"}, label=f"trained on {VARIANT_NAMES[v]}")


def compression_shift(out):
    audit = pd.read_csv(paths.RESULTS / "file_audit.csv")
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.3), sharey=True, layout="constrained")
    bins = np.linspace(0, 0.45, 60)
    for ax, folders, letter, title in [(axes[0], ["train", "val"], "a", "train and val folders"),
                                       (axes[1], ["test"], "b", "test folder")]:
        part = audit[audit["folder"].isin(folders)]
        for label, colour in [("NORMAL", "#2a78d6"), ("PNEUMONIA", "#c2410c")]:
            values = part.loc[part["label"] == label, "bytes_per_pixel"]
            ax.hist(values, bins=bins, density=True, color=colour, alpha=0.35)
            ax.hist(values, bins=bins, density=True, color=colour, histtype="step", lw=1.1, label=label.lower())
        panel(ax, letter, title)
        ax.set_xlabel("JPEG bytes per pixel")
    axes[0].set_ylabel("density")
    axes[1].legend(loc="upper right")
    save(fig, out, "compression_shift")


def compression_swap(out):
    shifts = pd.read_csv(paths.RESULTS / "compression_swap.csv")
    shifts["thousandths"] = 1000 * shifts["shift (swap)"]
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 3.5), sharex=True, sharey=True, layout="constrained")
    titles = ["validation normal,\n     quality 95 to 75", "validation pneumonia,\n     quality 75 to 95",
              "evaluation normal,\n     quality 75 to 95"]
    names = [t for t in shifts["test"].unique()]
    assert [n.split(":")[0] for n in names] == ["val normal", "val pneumonia", "eval normal"], names
    for ax, name, letter, title in zip(axes, names, "abc", titles):
        grouped_bars(ax, shifts[shifts["test"] == name], "thousandths")
        ax.axvline(0, color="#191919", lw=0.7)
        panel(ax, letter, title)
    axes[0].set_yticks(range(len(MODELS)), [NET_NAMES[m] for m in MODELS])
    axes[0].invert_yaxis()
    fig.supxlabel("mean change in P(pneumonia), in thousandths", fontsize=8)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=2)
    save(fig, out, "compression_swap")


def quality_probe(out):
    probes = pd.read_csv(paths.RESULTS / "quality_probe.csv")
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.4), layout="constrained")
    ax = axes[0]
    grouped_bars(ax, probes, "paired acc")
    for k, v in enumerate(VARIANTS):
        auc = probes[probes["trained on"] == v].groupby("model")["single-image AUC"].mean().reindex(MODELS)
        ax.plot(auc, np.arange(len(MODELS)) + (k - 0.5) * 0.38, "o", color="black", mec="white", mew=0.6, ms=4.5,
                label="AUC of single-image probe" if k == 0 else None)
    ax.axvline(0.5, color=GREY, lw=0.8, ls="--")
    ax.set_xlim(0, 0.9)
    ax.set_yticks(range(len(MODELS)), [NET_NAMES[m] for m in MODELS])
    ax.invert_yaxis()
    ax.set_xlabel("accuracy of the paired probe (dashed: chance)")
    panel(ax, "a")
    for v in VARIANTS:
        g = probes[probes["trained on"] == v]
        axes[1].scatter(g["cos(class diff, w)"], g["cos(delta, w)"], s=20, color=VARIANT_COLOURS[v],
                        marker="o" if v == "original" else "s", edgecolor="white", lw=0.5)
    axes[1].axhline(0, color="#191919", lw=0.7)
    axes[1].set_xlabel("cos(class difference, classifier direction)")
    axes[1].set_ylabel("cos(quality change, classifier direction)")
    panel(axes[1], "b")
    fig.legend(*ax.get_legend_handles_labels(), loc="outside upper center", ncols=3)
    save(fig, out, "quality_probe")


def reencode_effect(out):
    per_run = pd.read_csv(paths.RESULTS / "network_auc_per_run.csv").set_index(["variant", "model", "seed"])
    change = 100 * (per_run.loc["uniform_q75", ["val", "eval"]] - per_run.loc["original", ["val", "eval"]])
    mean, sd = change.groupby("model").mean().reindex(MODELS), change.groupby("model").std().reindex(MODELS)
    fig, ax = plt.subplots(figsize=(WIDTH, 2.7), layout="constrained")
    x = np.arange(len(MODELS))
    for k, (col, colour, name) in enumerate([("val", "#8a8a8a", "validation"), ("eval", "#2a78d6", "evaluation part")]):
        ax.bar(x + (k - 0.5) * 0.38, mean[col], 0.36, yerr=sd[col], color=colour, label=name,
               error_kw={"lw": 0.8, "ecolor": "#191919"})
    ax.axhline(0, color="#191919", lw=0.7)
    ax.set_xticks(x, [NET_NAMES[m] for m in MODELS], fontsize=6.6)
    ax.set_ylabel("AUC change (points),\nre-encoded minus original")
    fig.legend(*ax.get_legend_handles_labels(), loc="outside upper center", ncols=2)
    save(fig, out, "reencode_effect")


def network_panels(table, x, y, xlabel, ylabel, height):
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, height), sharex=True, sharey=True, layout="constrained")
    for ax, v, letter in zip(axes, VARIANTS, "ab"):
        for m in MODELS:
            g = table[(table["variant"] == v) & (table["model"] == m)]
            ax.scatter(g[x], g[y], s=24, color=NET_COLOURS[m], marker=NET_MARKERS[m], edgecolor="white", lw=0.4,
                       label=NET_NAMES[m].replace("\n", " "), zorder=3)
        panel(ax, letter, VARIANT_NAMES[v])
        ax.set_xlabel(xlabel)
    axes[0].set_ylabel(ylabel)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=4, handletextpad=0.2)
    return fig, axes


def val_vs_test(out):
    table = pd.read_csv(paths.RESULTS / "network_auc_per_run.csv")
    fig, axes = network_panels(table, "val", "eval", "validation AUC", "evaluation-part AUC", 3.3)
    for ax in axes:
        ax.plot([0.9932, 1], [0.9932, 1], ls="--", lw=0.9, color=GREY)
        ax.set_xlim(0.993, 1.0)
        ax.set_xticks([0.994, 0.996, 0.998, 1.0])
        ax.set_ylim(0.87, 1.003)
    save(fig, out, "val_vs_test_networks")


def external(out):
    table = pd.read_csv(paths.RESULTS / "external_vindr_per_run.csv")
    fig, _ = network_panels(table, "eval", "vindr", "Kermany evaluation-part AUC", "VinDr-PCXR AUC", 3.3)
    save(fig, out, "external_vs_internal_runs")


def seed0_scores():
    preds = runs.predictions("original")
    preds = preds[preds["seed"] == 0]
    info = preds[preds["model"] == "small_cnn"][["rel", "split", "y"]].reset_index(drop=True)
    ens = pd.read_csv(paths.RESULTS / "ensembles_per_seed.csv").query("variant == 'original' and seed == 0")
    members = ens["members"].iloc[0].split(", ")
    centre = preds.pivot(index="rel", columns="model", values="p_center").loc[info["rel"]]
    tta = preds.pivot(index="rel", columns="model", values="p_tta").loc[info["rel"]]
    return info, centre, tta[members].mean(axis=1).to_numpy(), members


def roc_pr(out):
    info, centre, p, _ = seed0_scores()
    ev = (info["split"] == "test").to_numpy()
    y = info["y"].to_numpy()[ev]
    curves = [("ensemble", p[ev], "#191919", "-", 1.8)]
    for m, ls in [("small_cnn", "-"), ("resnet18", "--"), ("efficientnet_b0", "-.")]:
        curves.append((NET_NAMES[m].replace("\n", " "), centre[m].to_numpy()[ev], NET_COLOURS[m], ls, 1.1))
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.0), layout="constrained")
    for name, s, colour, ls, lw in curves:
        auc, ap = roc_auc_score(y, s), average_precision_score(y, s)
        print(f"fig 6  {name}: AUC {auc:.4f}  AP {ap:.4f}")
        fpr, tpr, _ = roc_curve(y, s)
        axes[0].plot(fpr, tpr, color=colour, ls=ls, lw=lw, label=f"{name}, AUC {auc:.3f}")
        prec, rec, _ = precision_recall_curve(y, s)
        axes[1].plot(rec, prec, color=colour, ls=ls, lw=lw, label=f"{name}, AP {ap:.3f}")
    axes[0].plot([0, 1], [0, 1], ls=":", color=GREY, lw=0.8)
    axes[1].axhline(y.mean(), ls=":", color=GREY, lw=0.8)
    axes[1].text(0.0, y.mean() + 0.006, "prevalence", color=GREY, fontsize=7)
    axes[1].set_ylim(0.6, 1.01)
    axes[0].set(xlabel="1 - specificity", ylabel="sensitivity")
    axes[1].set(xlabel="recall", ylabel="precision")
    panel(axes[0], "a", "ROC")
    panel(axes[1], "b", "precision-recall")
    axes[0].legend(loc="lower right", frameon=True, framealpha=1, edgecolor="none")
    axes[1].legend(loc="lower left", bbox_to_anchor=(0, 0.12))
    save(fig, out, "roc_pr_curves")


def border_vs_centre(out):
    masking = pd.read_csv(paths.RESULTS / "border_vs_centre.csv")
    fig, ax = plt.subplots(figsize=(4.4, 2.9), layout="constrained")
    for v in VARIANTS:
        m = masking[masking["trained on"] == v]
        none = m.loc[m["masked"] == "nothing", "AUC"].iloc[0]
        for kind, style in [("border hidden", "-o"), ("centre hidden", "--s")]:
            k = m[m["masked"] == kind]
            ax.plot([0, *k["area hidden (%)"]], [none, *k["AUC"]], style, color=VARIANT_COLOURS[v], lw=1.3, ms=4.5,
                    label=f"{kind}, {VARIANT_NAMES[v]}")
    ax.set_xlabel("share of the image hidden (%)")
    ax.set_ylabel("evaluation AUC")
    ax.legend(loc="lower left")
    save(fig, out, "border_vs_centre")


def size_confound(out):
    matched = pd.read_csv(paths.RESULTS / "size_matched_auc.csv")
    within = pd.read_csv(paths.RESULTS / "size_within_class.csv").query("feature == 'log area'")
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.9), layout="constrained")
    ticks, names = [], []
    for k, v in enumerate(VARIANTS):
        style = {"color": VARIANT_COLOURS[v], "marker": "o" if v == "original" else "s", "edgecolor": "white", "lw": 0.4}
        g = matched[matched["trained on"] == v]
        axes[0].scatter(g["AUC random subsets"], g["AUC matched"], s=20, label=f"trained on {VARIANT_NAMES[v]}", **style)
        for c, cls in enumerate(["normal", "pneumonia"]):
            rho = within[(within["trained on"] == v) & (within["class"] == cls)]["rho"]
            jitter = np.random.default_rng(0).uniform(-0.2, 0.2, len(rho))
            axes[1].scatter(2.4 * c + k + jitter, rho, s=15, **style)
    axes[0].plot([0.86, 1], [0.86, 1], ls="--", lw=0.9, color=GREY)
    axes[0].set(xlim=(0.86, 1), ylim=(0.69, 1.005), xlabel="AUC, random subsets of the same size",
                ylabel="AUC, size-matched subset")
    axes[1].axhline(0, color="#191919", lw=0.7)
    axes[1].set_xticks([0.5, 2.9], ["normal images", "pneumonia images"])
    axes[1].set_ylabel("Spearman rho, log-odds and log area")
    panel(axes[0], "a")
    panel(axes[1], "b")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=2)
    save(fig, out, "size_confound")


def occlusion_examples(out):
    from cxr import explain, images
    from cxr.training import DEVICE

    info, _, p, members = seed0_scores()
    splits = data.load_splits()
    assert splits["rel"].tolist() == info["rel"].tolist()
    cal, ev = (info["split"] == "test_calibration").to_numpy(), (info["split"] == "test").to_numpy()
    y = info["y"].to_numpy()
    T = stats.fit_temperature(y[cal], p[cal])
    p_ev, y_ev = stats.apply_temperature(p[ev], T), y[ev]
    t = float(pd.read_json(paths.RESULTS / "final_model_summary.json", typ="series")["screening threshold"])
    pred = p_ev >= t
    outcome = np.where(pred & (y_ev == 1), "TP", np.where(~pred & (y_ev == 0), "TN", np.where(pred, "FP", "FN")))
    rng = np.random.default_rng(7)
    picks = []
    for kind, n in [("TN", 2), ("TP", 3), ("FN", 1), ("FP", 1)]:
        picks += list(rng.choice(np.flatnonzero(outcome == kind), n, replace=False))
    print("fig 10", dict(zip(*np.unique(outcome, return_counts=True))), [f"{outcome[i]} {p_ev[i]:.2f}" for i in picks])

    X = images.build_cache(splits["rel"].tolist(), "original")[ev]
    nets = [runs.load_model("original", m, 0, DEVICE) for m in members]
    names = {"TN": "true negative", "TP": "true positive", "FN": "missed case", "FP": "false alarm"}
    fig, axes = plt.subplots(2, len(picks), figsize=(WIDTH, 2.15), layout="constrained")
    for col, i in enumerate(picks):
        _, heat = explain.occlusion(nets, X[i])
        img = X[i][16:240, 16:240]
        axes[0, col].imshow(img, cmap="gray")
        axes[0, col].set_title(f"{names[outcome[i]]}\np = {p_ev[i]:.2f}", fontsize=6.8)
        axes[1, col].imshow(img, cmap="gray")
        axes[1, col].imshow(heat, cmap="inferno", alpha=0.55)
    for ax in axes.ravel():
        ax.axis("off")
    fig.get_layout_engine().set(w_pad=0.01, h_pad=0.01, wspace=0.02, hspace=0.02)
    save(fig, out, "occlusion_examples")


FIGURES = [compression_shift, compression_swap, quality_probe, reencode_effect, val_vs_test, roc_pr,
           border_vs_centre, size_confound, external, occlusion_examples]

if __name__ == "__main__":
    out_dir = Path(sys.argv[1])
    out_dir.mkdir(parents=True, exist_ok=True)
    wanted = [int(a) for a in sys.argv[2:]] or range(1, len(FIGURES) + 1)
    for number in wanted:
        FIGURES[number - 1](out_dir)
        print("figure", number, "done")
