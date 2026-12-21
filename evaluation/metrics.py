"""Quick, model-independent check of how much STD information a feature vector holds.

A linear probe (logistic regression) is trained on the features of the training
patients and tested on the held-out patient. This is NOT the final classifier
(that is LAB-GATr); it only makes the four feature extractors comparable on the
same footing before they go into LAB-GATr.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, f1_score,
                             roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def linear_probe(features_train, y_train, features_test, seed=0):
    """Return P(STD) for the test points."""
    if len(np.unique(y_train)) < 2:
        return np.full(len(features_test), float(np.mean(y_train)))
    probe = make_pipeline(StandardScaler(),
                          LogisticRegression(class_weight="balanced", max_iter=2000, random_state=seed))
    probe.fit(features_train, y_train)
    return probe.predict_proba(features_test)[:, 1]


def binary_metrics(y_true, p_std, threshold=0.5):
    """AUROC and AUPRC are undefined (NaN) when the test patient has only one class."""
    y_true = np.asarray(y_true)
    y_pred = (np.asarray(p_std) >= threshold).astype(int)
    both = len(np.unique(y_true)) == 2
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    return {
        "n_points": len(y_true),
        "n_std": int(y_true.sum()),
        "AUROC": roc_auc_score(y_true, p_std) if both else np.nan,
        "AUPRC": average_precision_score(y_true, p_std) if both else np.nan,
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred) if both else np.nan,
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "sensitivity": tp / max(int((y_true == 1).sum()), 1),
        "specificity": tn / max(int((y_true == 0).sum()), 1),
    }
