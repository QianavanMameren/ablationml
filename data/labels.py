"""Binary STD labels: CFAE points are STD (1), all other points are NO-STD (0).

Same rule as van Dasselaar's code: the label contains "cfae" (any case: CFAE1, cfae2, ...).
"""

import numpy as np
import pandas as pd


def make_std_labels(meta, std_text="cfae"):
    """Return y (n,) with 1 = STD (label contains 'cfae'), 0 = NO-STD (everything else)."""
    labels = meta["Label"].astype("string").str.lower().fillna("")
    return labels.str.contains(std_text, regex=False).to_numpy(dtype=np.int64)


def label_summary(meta, y):
    """Number of points and STD points per patient."""
    return (pd.DataFrame({"Patient_ID": meta["Patient_ID"].to_numpy(), "STD": y})
            .groupby("Patient_ID")["STD"].agg(points="size", std_points="sum"))
