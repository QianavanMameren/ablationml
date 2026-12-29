"""Binary STD labels: CFAE points are STD (1), all other points are NO-STD (0).

Same rule as van Dasselaar's labels: the label contains "cfae" (any case: CFAE1, cfae2,
"CFAE 2", ...) or the typo "cfea" (58 points labelled "CFEA" in map 012 2-LA, which she
counted as STD). Checked against all her LAB-GATr input labels on 29-12-2026: identical.
All other labels (None, Scar, Volta, succes, Pacing Site, ...) are NO-STD.
"""

import numpy as np
import pandas as pd

STD_TEXTS = ("cfae", "cfea")


def make_std_labels(meta, std_texts=STD_TEXTS):
    """Return y (n,) with 1 = STD (label contains one of std_texts), 0 = NO-STD (everything else)."""
    labels = meta["Label"].astype("string").str.lower().fillna("")
    is_std = np.zeros(len(labels), dtype=bool)
    for text in std_texts:
        is_std |= labels.str.contains(text, regex=False).to_numpy(dtype=bool)
    return is_std.astype(np.int64)


def label_summary(meta, y):
    """Number of points and STD points per patient."""
    return (pd.DataFrame({"Patient_ID": meta["Patient_ID"].to_numpy(), "STD": y})
            .groupby("Patient_ID")["STD"].agg(points="size", std_points="sum"))
