"""Saving results on the external hard drive.

Everything of one run goes into RESULT_DIR/<DD-MM-YYYY>_<input name>/ ("/" is not
allowed in Windows file names, so the date uses dashes):

    split_maps.csv                      which map is test / in which CV fold
    LABGATR_INPUT/<extractor>_top18/    one CSV per map, in exactly Joanne's LAB-GATr format
    features/<extractor>_all_features.npz   all features per point (for later analyses)
    feature_importance.xlsx             ROC AUC of every feature, per extractor
    feature_importance.png              the importance plot
    comparison.xlsx                     quick linear-probe check on the test maps
"""

import os
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from data.splits import map_file_name

POSITIONS = ["Position_X", "Position_Y", "Position_Z"]
ORIENTATIONS = ["Orientation_X", "Orientation_Y", "Orientation_Z"]


def run_dir(result_dir, data_path):
    path = Path(result_dir) / f"{datetime.now():%d-%m-%Y}_{Path(data_path).stem}"
    os.makedirs(path, exist_ok=True)
    return path


def export_labgatr_maps(out_dir, meta, y, features, feature_names):
    """Write one CSV per map with columns
        Patient_ID, Map, Point_ID, Label (0/1), Position_X/Y/Z, Orientation_X/Y/Z, <features>
    = the layout Joanne's PointCloudDataset reads (after dropping 'Map': label = column 2,
    positions 3:6, orientations 6:9, features 9:9+n_features)."""
    os.makedirs(out_dir, exist_ok=True)
    meta = meta.reset_index(drop=True)
    table = meta[["Patient_ID", "Map", "Point_ID"]].copy()
    table["Label"] = np.asarray(y, dtype=int)
    for col in POSITIONS + ORIENTATIONS:
        # The synthetic test data has no surface normals: written as 0 (real data has them)
        table[col] = meta[col].to_numpy(dtype=float) if col in meta else 0.0
    table = pd.concat([table, pd.DataFrame(features, columns=feature_names)], axis=1)
    for (patient, map_name), part in table.groupby(["Patient_ID", "Map"], sort=False):
        part.to_csv(Path(out_dir) / map_file_name(patient, map_name), index=False)
    return out_dir


def save_all_features(path, meta, y, features, feature_names, split, fold):
    meta = meta.reset_index(drop=True)
    np.savez_compressed(
        path, features=np.asarray(features, dtype=np.float32), feature_names=np.asarray(feature_names),
        std_label=np.asarray(y, dtype=np.int64), split=np.asarray(split), fold=np.asarray(fold),
        positions=meta[POSITIONS].to_numpy(dtype=np.float32),
        patient_id=meta["Patient_ID"].astype(str).to_numpy(), map=meta["Map"].astype(str).to_numpy(),
        point_id=meta["Point_ID"].to_numpy())
    return path


def save_feature_vectors_excel(result_dir, data_path, vectors, info):
    """Save one feature vector per model (mean over all EGM points) to
    <result_dir>/DD-MM-YYYY_feature_vectors_<input name>.xlsx: one sheet per model with
    one row F_1 ... F_d, plus an Info sheet."""
    os.makedirs(result_dir, exist_ok=True)
    path = Path(result_dir) / f"{datetime.now():%d-%m-%Y}_feature_vectors_{Path(data_path).stem}.xlsx"
    with pd.ExcelWriter(path, engine="xlsxwriter") as writer:
        for name, vector in vectors.items():
            row = pd.DataFrame([vector], columns=[f"F_{i + 1}" for i in range(len(vector))])
            row.insert(0, "Source_file", Path(data_path).name)
            row.to_excel(writer, sheet_name=name[:31], index=False)
        pd.DataFrame(list(info.items()), columns=["Item", "Value"]).astype(str) \
            .to_excel(writer, sheet_name="Info", index=False)
    return path


def save_importance_excel(path, importance_tables, summary):
    """One sheet per extractor (feature, ROC AUC, rank, selected) + a summary sheet."""
    with pd.ExcelWriter(path, engine="xlsxwriter") as writer:
        summary.to_excel(writer, sheet_name="Summary", index=False)
        for name, table in importance_tables.items():
            table.to_excel(writer, sheet_name=name[:31], index=False)
    return path
