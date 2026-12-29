import numpy as np
from scipy import stats
from scipy.optimize import minimize_scalar
from sklearn.metrics import roc_auc_score


def patient_bootstrap(y, p, groups, metric=roc_auc_score, n=2000, seed=0):
    """Percentile CI resampling patients, not images.

    39/213 patients in the eval part have >1 image. resampling images treats them
    as independent -> CIs too narrow. (in practice the difference turned out small here)
    """
    y, p, groups = np.asarray(y), np.asarray(p), np.asarray(groups)
    uniq, inverse = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inverse == g) for g in range(len(uniq))]
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        pick = rng.integers(0, len(uniq), len(uniq))
        rows = np.concatenate([members[g] for g in pick])
        if y[rows].min() != y[rows].max():  # skip the (very rare) one-class resample
            vals.append(metric(y[rows], p[rows]))
    return metric(y, p), np.percentile(vals, 2.5), np.percentile(vals, 97.5)


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    phat = k / n
    centre = (phat + z * z / (2 * n)) / (1 + z * z / n)
    half = z*np.sqrt(phat*(1 - phat)/n + z*z/(4*n*n)) / (1 + z*z/n)
    return centre - half, centre + half


def _midrank(x):
    order = np.argsort(x)
    xs = x[order]
    ranks = np.zeros(len(x))
    i = 0
    while i < len(x):
        j = i
        while j < len(x) and xs[j] == xs[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(len(x))
    out[order] = ranks
    return out


def delong(y, p1, p2):
    # two sided p for AUC(p1) == AUC(p2), same images. DeLong 1988, fast algo from Sun & Xu 2014
    y = np.asarray(y).astype(bool)
    preds = np.vstack([p1, p2])
    pos, neg = preds[:, y], preds[:, ~y]
    m, n = pos.shape[1], neg.shape[1]
    tx = np.array([_midrank(r) for r in pos])
    ty = np.array([_midrank(r) for r in neg])
    tz = np.array([_midrank(r) for r in np.hstack([pos, neg])])
    aucs = tz[:, :m].sum(1) / (m * n) - (m + 1) / (2 * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1 - (tz[:, m:] - ty) / m
    cov = np.cov(v01) / m + np.cov(v10) / n
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    z = (aucs[0] - aucs[1]) / np.sqrt(var)
    return aucs, 2 * stats.norm.sf(abs(z))


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty(len(p))
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def ece(y, p, bins=15):
    # ECE on the predicted-class prob, 15 equal width bins over [0.5, 1]
    y, p = np.asarray(y), np.asarray(p)
    conf = np.maximum(p, 1 - p)
    correct = (p >= 0.5) == (y == 1)
    edges = np.linspace(0.5, 1.0, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return total


def logit(p, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def fit_temperature(y, p):
    z = logit(p)

    def nll(t):
        q = 1 / (1 + np.exp(-z / t))
        return -np.mean(y * np.log(q + 1e-12) + (1 - y) * np.log(1 - q + 1e-12))

    return minimize_scalar(nll, bounds=(0.05, 10), method="bounded").x


def apply_temperature(p, t):
    return 1 / (1 + np.exp(-logit(p) / t))


def threshold_for_sensitivity(y, p, target):
    # highest t that still flags >= target of positives
    pos = np.sort(np.asarray(p)[np.asarray(y) == 1])
    k = int(np.floor((1 - target) * len(pos)))
    return pos[k]


def threshold_for_specificity(y, p, target):
    # lowest t that keeps >= target of negatives below it
    neg = np.sort(np.asarray(p)[np.asarray(y) == 0])
    k = int(np.ceil(target * len(neg))) - 1
    return np.nextafter(neg[min(k, len(neg) - 1)], 1)


def youden(y, p):
    best, best_t = -1, 0.5
    for t in np.unique(p):
        pred = p >= t
        j = pred[y == 1].mean() + (~pred[y == 0]).mean() - 1
        if j > best:
            best, best_t = j, t
    return best_t


def at_threshold(y, p, t):
    y, pred = np.asarray(y), np.asarray(p) >= t
    tp, fn = int((pred & (y == 1)).sum()), int((~pred & (y == 1)).sum())
    tn, fp = int((~pred & (y == 0)).sum()), int((pred & (y == 0)).sum())
    return {"threshold": t, "sensitivity": tp / (tp + fn), "specificity": tn / (tn + fp),
            "sens_ci": wilson(tp, tp + fn), "spec_ci": wilson(tn, tn + fp),
            "TP": tp, "FN": fn, "TN": tn, "FP": fp}


def conformal_thresholds(y, p, alpha=0.05):
    # class-conditional LAC (Sadinle et al 2019): per class, the cutoff keeping 1-alpha
    # of that class's calibration imgs in their own set
    y, p = np.asarray(y), np.asarray(p)
    probs = np.stack([1 - p, p], 1)
    cut = {}
    for c in (0, 1):
        s = 1 - probs[y == c, c]
        n = len(s)
        q = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
        cut[c] = np.quantile(s, q, method="higher")
    return cut


def conformal_sets(p, cut):
    probs = np.stack([1 - np.asarray(p), np.asarray(p)], 1)
    return np.stack([1 - probs[:, c] <= cut[c] for c in (0, 1)], 1)
