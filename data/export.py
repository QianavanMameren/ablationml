"""Saving the feature vectors on the external hard drive.

Everything of one run goes into RESULT_DIR/<DD-MM-YYYY>_<input name>/ ("/" is not
allowed in Windows file names, so the date uses dashes). Two results are written from
the same per-EGM table:

    features.xlsx                    all EGMs of all maps, one row per EGM, features NOT normalised
    LABGATR_INPUT/df_<patient>_<map>.csv   one CSV per map, in Joanne's LAB-GATr format, features
                                     min-max normalised on the training EGMs of the fold
    minmax_parameters.csv            the training min/max used for that fold

Columns of the per-EGM table (features.xlsx):
    all raw CARTO columns except the EGM samples, unchanged (incl. the original Label text),
    + STD (0/1), Split, Fold, F_1 ... F_d
The LAB-GATr CSVs have Joanne's fixed layout:
    Patient_ID, Map, Point_ID, Label (0/1), Position_X/Y/Z, Orientation_X/Y/Z, F_1 ... F_d
"""

import os
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from data.splits import map_file_name

POSITIONS = ["Position_X", "Position_Y", "Position_Z"]
ORIENTATIONS = ["Orientation_X", "Orientation_Y", "Orientation_Z"]


def run_dir(result_dir, data_path):
    """Folder for the results of this run: <result_dir>/<DD-MM-YYYY>_<input name>/."""
    path = Path(result_dir) / f"{datetime.now():%d-%m-%Y}_{Path(data_path).stem}"
    os.makedirs(path, exist_ok=True)
    return path


def per_egm_table(meta, y, split, fold, features):
    """One row per EGM: all raw CARTO columns except the EGM samples (unchanged) +
    STD label (0/1) + Split + Fold + feature vector F_1 ... F_d."""
    table = meta.reset_index(drop=True).copy()
    table["STD"] = np.asarray(y, dtype=int)
    table["Split"], table["Fold"] = np.asarray(split), np.asarray(fold)
    names = [f"F_{i + 1}" for i in range(features.shape[1])]
    return pd.concat([table, pd.DataFrame(features, columns=names)], axis=1)


def save_excel(table, path):
    """Result 1: all EGMs of all maps in one Excel file."""
    os.makedirs(Path(path).parent, exist_ok=True)
    table.to_excel(path, index=False)
    return path


def minmax_fit(features_train):
    """Feature-wise min and range on the training EGMs. Zero-range safeguard: a feature that
    is constant in the training data gets range 1 (no division by zero)."""
    lo, hi = features_train.min(axis=0), features_train.max(axis=0)
    return lo, hi, np.where(hi > lo, hi - lo, 1.0)


def save_labgatr_csvs(table, out_dir, train_mask):
    """Result 2: one CSV per map in Joanne's LAB-GATr format, built from the per-EGM table.
    Her PointCloudDataset drops 'Map' and then reads label = column 2, positions 3:6,
    orientations 6:9, features 9:, so only these columns are written, in this order.

    The features are min-max normalised per feature with the min/max of the TRAINING EGMs
    only (train_mask), applied unchanged to all EGMs; validation/test values may fall
    outside [0, 1] (no clipping). The parameters are saved next to the folder as
    minmax_parameters.csv (not inside it: LAB-GATr reads every CSV in its input folder)."""
    os.makedirs(out_dir, exist_ok=True)
    labgatr = table[["Patient_ID", "Map", "Point_ID"]].copy()
    labgatr["Label"] = table["STD"]
    for col in POSITIONS + ORIENTATIONS:
        # The synthetic test data has no surface normals: written as 0 (real data has them)
        labgatr[col] = table[col].to_numpy(dtype=float) if col in table else 0.0

    feature_cols = [c for c in table.columns if re.fullmatch(r"F_\d+", str(c))]
    features = table[feature_cols].to_numpy(dtype=float)
    lo, hi, scale = minmax_fit(features[np.asarray(train_mask, dtype=bool)])
    normalised = pd.DataFrame((features - lo) / scale, columns=feature_cols)
    labgatr = pd.concat([labgatr, normalised], axis=1)

    for (patient, map_name), part in labgatr.groupby(["Patient_ID", "Map"], sort=False):
        part.to_csv(Path(out_dir) / map_file_name(patient, map_name), index=False)
    pd.DataFrame({"feature": feature_cols, "train_min": lo, "train_max": hi, "constant": hi == lo}) \
        .to_csv(Path(out_dir).parent / "minmax_parameters.csv", index=False)
    return out_dir
