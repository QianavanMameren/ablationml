"""Feature selection for the main analysis: the top 18 features by ROC AUC.

The AUC per feature is computed as in van Dasselaar's thesis (section 3.2.5): the ROC AUC
of every single feature for STD vs NO-STD, direction-free. A feature that is LOWER for STD
(e.g. WSI, CL_mean) is as useful as one that is higher, so AUC = max(AUC, 1 - AUC), range
0.5 (useless) - 1. Thesis cut-offs: 0.5-0.7 poor, 0.7-0.8 acceptable, 0.8-0.9 excellent,
> 0.9 outstanding.

The selection uses the labels, so it must be fitted on the TRAINING patients of a fold only
(data/export.py does that per fold).
"""

import numpy as np
from scipy.stats import rankdata

N_SELECTED = 18     # the same number of inputs as Joanne's 18 handcrafted features


def feature_auc(features, y):
    """Direction-free ROC AUC of every column of features (n_points, n_features)."""
    features = np.asarray(features, dtype=float)
    y = np.asarray(y).astype(bool)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return np.full(features.shape[1], np.nan)
    ranks = rankdata(features, axis=0)                       # ties get average ranks
    auc = (ranks[y].sum(axis=0) - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    return np.maximum(auc, 1 - auc)


def top_k_features(features, y, k=N_SELECTED):
    """Indices of the k features with the highest AUC (in their ORIGINAL column order, so a
    set of k or fewer features keeps its order) and the AUC of every feature."""
    auc = feature_auc(features, y)
    best_first = np.argsort(-np.nan_to_num(auc, nan=0.0), kind="stable")
    return np.sort(best_first[:k]), auc
