"""Export van Dasselaar's exact map split (run this ON KUBEFLOW, in the same environment
and on the same data folder as her 02_LABGATR_CV notebook).

Her split depends on the order in which os.listdir() returns the map files, so it can only
be reproduced exactly where she ran it. This script repeats her code (cells 8 and 16 of
02_LABGATR_CV.ipynb and the StratifiedKFold of cell 21) and writes which map is a test map
and which CV fold every other map is in.

Usage:  python export_joanne_split_kubeflow.py <her LAB-GATr input folder> <output.csv>
Then copy the CSV next to the project and set SPLIT_FILE in main.py to it.
"""

import os
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import KBinsDiscretizer

root_dir, out_csv = sys.argv[1], sys.argv[2]

# Same file order and same per-map STD count as her PointCloudDataset
files = [os.path.join(root_dir, f) for f in os.listdir(root_dir) if f.endswith(".csv")]
rows = []
for file_path in files:
    df = pd.read_csv(file_path)
    map_name = df["Map"].iloc[0]
    df = df.drop(columns=["Map"]).dropna()
    rows.append({"Patient_ID": df["Patient_ID"].iloc[0], "Map": map_name, "File": os.path.basename(file_path),
                 "N_points": len(df), "N_STD": int(df["Label"].sum())})
maps = pd.DataFrame(rows)

# Her split (random_state=42 everywhere)
targets = maps["N_STD"].to_numpy()
bins = KBinsDiscretizer(n_bins=10, encode="ordinal", strategy="quantile") \
    .fit_transform(targets.reshape(-1, 1)).astype(int).flatten()
train_val_idx, test_idx = train_test_split(np.arange(len(maps)), test_size=20, stratify=bins, random_state=42)

maps["Split"], maps["Fold"] = "trainval", 0
maps.loc[test_idx, "Split"] = "test"
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for fold, (_, val_idx) in enumerate(skf.split(train_val_idx, bins[train_val_idx]), 1):
    maps.loc[train_val_idx[val_idx], "Fold"] = fold

maps.to_csv(out_csv, index=False)
print(maps.groupby(["Split", "Fold"]).agg(maps=("File", "size"), points=("N_points", "sum"), std=("N_STD", "sum")))
