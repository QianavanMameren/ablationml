"""Feature importance as in van Dasselaar's thesis (section 3.2.5): the ROC AUC of every
single feature for STD vs NO-STD.

The AUC is direction-free: a feature that is LOWER for STD (e.g. WSI, CLmean) is as
useful as one that is higher, so AUC = max(AUC, 1 - AUC), range 0.5 (useless) - 1.
Thesis cut-offs: 0.5-0.7 poor, 0.7-0.8 acceptable, 0.8-0.9 excellent, > 0.9 outstanding.
"""

import matplotlib

matplotlib.use("Agg")   # save figures without opening a window
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import rankdata

AUC_THRESHOLD = 0.70    # Joanne's pre-selection threshold


def feature_auc(features, y):
    """ROC AUC (direction-free) of every column of features (n_points, n_features)."""
    y = np.asarray(y).astype(bool)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return np.full(features.shape[1], np.nan)
    ranks = rankdata(features, axis=0)                       # ties get average ranks
    auc = (ranks[y].sum(axis=0) - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    return np.maximum(auc, 1 - auc)


def top_k_features(features, y, k=18):
    """Indices of the k features with the highest AUC (best first) and all AUCs."""
    auc = feature_auc(features, y)
    order = np.argsort(-np.nan_to_num(auc, nan=0.0), kind="stable")
    return order[:k], auc


def minmax_fit(features):
    """Min-max normalisation to [0, 1] as in the thesis; fit on training data only."""
    lo, hi = features.min(axis=0), features.max(axis=0)
    return lo, np.where(hi > lo, hi - lo, 1.0)


def minmax_apply(features, params):
    lo, span = params
    return (features - lo) / span


def plot_importance_curves(auc_per_extractor, path, k_mark=18, threshold=AUC_THRESHOLD, title=None):
    """x: features ranked from most to least important, y: their ROC AUC. One line per
    extractor, so you see how many features are relevant and where they drop off."""
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for name, auc in auc_per_extractor.items():
        auc_sorted = np.sort(np.nan_to_num(auc, nan=0.5))[::-1]
        ranks = np.arange(1, len(auc_sorted) + 1)
        n_above = int((auc_sorted > threshold).sum())
        ax.plot(ranks, auc_sorted, marker="o" if len(auc_sorted) <= 30 else None, markersize=3,
                linewidth=1.8, label=f"{name} ({len(auc_sorted)} features, {n_above} > {threshold:.2f})")
    ax.axhline(threshold, color="grey", linestyle="--", linewidth=1)
    ax.text(1.02, threshold, f" AUC {threshold:.2f}", va="bottom", color="grey", fontsize=9)
    ax.axvline(k_mark, color="grey", linestyle=":", linewidth=1)
    ax.text(k_mark, 0.505, f" top {k_mark}", color="grey", fontsize=9)
    ax.set_xscale("log")
    ax.set_xlabel("Number of features (ranked by importance, log scale)")
    ax.set_ylabel("Importance: ROC AUC of the feature (STD vs NO-STD)")
    ax.set_ylim(0.5, 1.0)
    ax.set_title(title or "Feature importance per extractor")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=9, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path
