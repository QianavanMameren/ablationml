"""Saving the feature vectors on the external hard drive.

Two results are written from the same per-EGM table (one row per EGM):

1. Excel, NOT normalised, full feature vector, one file per map:
       <model>/EXCEL/df_<patient>_<map>.xlsx              (frozen models: one set)
       <model>/fold<k>/EXCEL/df_<patient>_<map>.xlsx      (trained models: one set per fold)
   Columns: all raw CARTO columns except the EGM samples (unchanged, Label as the original
   text) + STD (0/1) + Split + Fold + the features.

2. LAB-GATr input per fold, in Joanne's CSV layout, min-max normalised:
       <fold dir>/LABGATR_INPUT/df_<patient>_<map>.csv       top 18 features (main analysis)
       <fold dir>/LABGATR_INPUT_FULL/df_<patient>_<map>.csv  full vector (side track)
       <fold dir>/selected_features.csv                      AUC + rank of every feature
       <fold dir>/minmax_parameters.csv                      training min/max of every feature
   The two .csv files with parameters are written NEXT TO the input folders, not inside:
   LAB-GATr reads every CSV in its input folder.

   Both the top-18 selection (direction-free ROC AUC) and the min-max are fitted on the
   TRAINING EGMs of the fold only and applied unchanged to validation and test; validation
   and test values may fall outside [0, 1] (no clipping). With 18 features or fewer (e.g.
   Joanne's handcrafted features) all are selected and LABGATR_INPUT_FULL is not written.

   CSV layout (her PointCloudDataset drops 'Map' and reads label = column 2, positions 3:6,
   orientations 6:9, features 9:):
       Patient_ID, Map, Point_ID, Label (0/1), Position_X/Y/Z, Orientation_X/Y/Z, features
"""

import os
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from data.cohort import ORIENTATIONS, POSITIONS
from data.splits import map_file_name
from evaluation.feature_selection import N_SELECTED, top_k_features


def run_dir(result_dir, data_path):
    """Folder for the results of this run: <result_dir>/<DD-MM-YYYY>_<input name>/."""
    path = Path(result_dir) / f"{datetime.now():%d-%m-%Y}_{Path(data_path).stem}"
    os.makedirs(path, exist_ok=True)
    return path


def per_egm_table(meta, y, split, fold, features, feature_names=None):
    """One row per EGM: all raw CARTO columns except the EGM samples (unchanged) +
    STD label (0/1) + Split + Fold + feature vector (default names F_1 ... F_d)."""
    table = meta.reset_index(drop=True).copy()
    table["STD"] = np.asarray(y, dtype=int)
    table["Split"], table["Fold"] = np.asarray(split), np.asarray(fold)
    names = feature_names or [f"F_{i + 1}" for i in range(features.shape[1])]
    return pd.concat([table, pd.DataFrame(np.asarray(features), columns=names)], axis=1)


def feature_columns(table):
    """The learned feature columns F_1 ... F_d of a per-EGM table."""
    return [c for c in table.columns if re.fullmatch(r"F_\d+", str(c))]


def _per_map(table):
    """Groups of the table per map, with the map's file name df_<patient>_<map>.
    Map_file (the map name in Joanne's file names, data/cohort.py) is used if present."""
    map_col = "Map_file" if "Map_file" in table else "Map"
    for (patient, map_name), part in table.groupby(["Patient_ID", map_col], sort=False):
        yield Path(map_file_name(patient, map_name)).stem, part


def save_excel_per_map(table, out_dir):
    """Result 1: one un-normalised Excel file per map with the full feature vector."""
    os.makedirs(out_dir, exist_ok=True)
    for stem, part in _per_map(table):
        part.to_excel(Path(out_dir) / f"{stem}.xlsx", index=False)
    return out_dir


def minmax_fit(features_train):
    """Feature-wise min and range on the training EGMs. Zero-range safeguard: a feature that
    is constant in the training data gets range 1 (no division by zero)."""
    lo, hi = features_train.min(axis=0), features_train.max(axis=0)
    return lo, hi, np.where(hi > lo, hi - lo, 1.0)


def _write_labgatr_csvs(table, normalised, out_dir):
    """One CSV per map in Joanne's layout with the given (normalised) feature columns."""
    os.makedirs(out_dir, exist_ok=True)
    labgatr = table[["Patient_ID", "Map", "Point_ID"]].copy()
    labgatr["Label"] = table["STD"].to_numpy(dtype=int)
    for col in POSITIONS + ORIENTATIONS:
        # Synthetic test data has no surface normals: written as 0 (the real cohort has them)
        labgatr[col] = table[col].to_numpy(dtype=float) if col in table else 0.0
    labgatr = pd.concat([labgatr.reset_index(drop=True), normalised.reset_index(drop=True)], axis=1)
    if "Map_file" in table:
        labgatr["Map_file"] = table["Map_file"].to_numpy()
    for stem, part in _per_map(labgatr):
        part.drop(columns="Map_file", errors="ignore").to_csv(Path(out_dir) / f"{stem}.csv", index=False)
    return out_dir


def save_labgatr_fold(table, fold_dir, train_mask, feature_cols=None, k=N_SELECTED):
    """Result 2 for one fold (see the module docstring). Returns the selected feature names.

    table      : per-EGM table of all maps LAB-GATr gets in this fold (train, val and test)
    train_mask : True for the EGMs of the training patients of this fold
    """
    fold_dir = Path(fold_dir)
    feature_cols = feature_cols or feature_columns(table)
    train_mask = np.asarray(train_mask, dtype=bool)
    features = table[feature_cols].to_numpy(dtype=float)
    y_train = table["STD"].to_numpy(dtype=int)[train_mask]

    # Top k by direction-free ROC AUC on the training EGMs (original column order kept)
    selected, auc = top_k_features(features[train_mask], y_train, k)
    rank = np.empty(len(feature_cols), dtype=int)
    rank[np.argsort(-np.nan_to_num(auc, nan=0.0), kind="stable")] = np.arange(1, len(feature_cols) + 1)
    is_selected = np.isin(np.arange(len(feature_cols)), selected)

    # Min-max on the training EGMs, applied unchanged to all EGMs
    lo, hi, scale = minmax_fit(features[train_mask])
    normalised = pd.DataFrame((features - lo) / scale, columns=feature_cols)

    _write_labgatr_csvs(table, normalised.iloc[:, selected], fold_dir / "LABGATR_INPUT")
    if len(feature_cols) > k:
        _write_labgatr_csvs(table, normalised, fold_dir / "LABGATR_INPUT_FULL")

    pd.DataFrame({"feature": feature_cols, "auc": auc, "rank": rank, "selected": is_selected}) \
        .to_csv(fold_dir / "selected_features.csv", index=False)
    pd.DataFrame({"feature": feature_cols, "train_min": lo, "train_max": hi, "constant": hi == lo}) \
        .to_csv(fold_dir / "minmax_parameters.csv", index=False)
    return [feature_cols[i] for i in selected]
