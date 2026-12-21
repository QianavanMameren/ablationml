"""Data splits.

joanne_map_split reproduces van Dasselaar's split (M3_JD_Kubeflow/02_LABGATR_CV.ipynb):
  - unit = one map (each map is one LAB-GATr sample)
  - stratification bins: 10 quantile bins of the number of STD points per map
  - 20 test maps: train_test_split(test_size=20, stratify=bins, random_state=42)
  - 5 folds on the other maps: StratifiedKFold(5, shuffle=True, random_state=42)
In her notebook the order of the maps is the order of os.listdir() on Kubeflow. Here
maps are ordered by her file name (df_<patient>_<map>.csv) sorted alphabetically; if her
listdir order was different the split differs. Use SPLIT_FILE to load an exported split.

leave_one_patient_out is kept for small data sets / quick checks.
"""

from pathlib import Path

import numpy as np
import pandas as pd


def map_file_name(patient, map_name):
    """File name of a map as in Joanne's LAB-GATr input folder."""
    return f"df_{patient}_{map_name}.csv"


def joanne_map_split(meta, y, n_test=20, n_folds=5, n_bins=10, seed=42):
    """Return a DataFrame with one row per map: Patient_ID, Map, File, N_points, N_STD,
    Split ('test' or 'trainval'), Fold (1..n_folds = validation fold, 0 for test maps)."""
    from sklearn.model_selection import StratifiedKFold, train_test_split
    from sklearn.preprocessing import KBinsDiscretizer

    maps = (pd.DataFrame({"Patient_ID": meta["Patient_ID"].to_numpy(), "Map": meta["Map"].to_numpy(), "y": y})
            .groupby(["Patient_ID", "Map"], sort=False)["y"].agg(N_points="size", N_STD="sum").reset_index())
    maps["File"] = [map_file_name(p, m) for p, m in zip(maps.Patient_ID, maps.Map)]
    maps = maps.sort_values("File").reset_index(drop=True)
    n = len(maps)

    # Small data sets (e.g. the synthetic test file): scale the test set and folds down
    n_test = n_test if n >= n_test + n_folds * 2 else max(1, round(0.2 * n))
    n_folds = min(n_folds, n - n_test)

    try:
        bins = KBinsDiscretizer(n_bins=n_bins, encode="ordinal", strategy="quantile") \
            .fit_transform(maps[["N_STD"]].to_numpy(dtype=float)).astype(int).ravel()
        train_val, test = train_test_split(np.arange(n), test_size=n_test, stratify=bins, random_state=seed)
    except ValueError:                      # too few maps per bin to stratify
        bins = np.zeros(n, dtype=int)
        train_val, test = train_test_split(np.arange(n), test_size=n_test, random_state=seed)

    maps["Split"], maps["Fold"] = "trainval", 0
    maps.loc[test, "Split"] = "test"
    if n_folds >= 2:
        try:
            folds = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed).split(train_val, bins[train_val])
            folds = list(folds)
        except ValueError:
            from sklearn.model_selection import KFold
            folds = list(KFold(n_splits=n_folds, shuffle=True, random_state=seed).split(train_val))
        for k, (_, val) in enumerate(folds, 1):
            maps.loc[train_val[val], "Fold"] = k
    return maps


def load_split_file(path):
    """Load a split exported earlier (or from Kubeflow) with columns Patient_ID, Map, Split, Fold."""
    split = pd.read_csv(path)
    split["Patient_ID"] = split["Patient_ID"].astype(str)
    return split


def point_split(meta, split_maps):
    """Per point: Split ('test'/'trainval') and Fold, looked up via (Patient_ID, Map)."""
    key = pd.MultiIndex.from_arrays([meta["Patient_ID"].astype(str), meta["Map"].astype(str)])
    table = split_maps.assign(Patient_ID=split_maps["Patient_ID"].astype(str), Map=split_maps["Map"].astype(str)) \
        .set_index(["Patient_ID", "Map"])
    missing = ~key.isin(table.index)
    if missing.any():
        raise ValueError(f"{missing.sum()} points belong to maps that are not in the split file")
    return table.loc[key, "Split"].to_numpy(), table.loc[key, "Fold"].to_numpy()


def stratified_cv_folds(split, fold):
    """Stratified five-fold cross-validation on the training+validation maps (as in van
    Dasselaar's thesis), on point level. split/fold come from point_split().

    Yields (fold, train_idx, val_idx, test_idx) for every fold k: the maps of fold k are
    the validation set, the maps of the other folds the training set. The test maps are
    the same in every fold and are never used for training or early stopping.
    """
    split, fold = np.asarray(split), np.asarray(fold)
    trainval = split == "trainval"
    folds = sorted(set(fold[trainval]) - {0})
    if len(folds) < 2:
        raise ValueError("Too few maps for cross-validation (need at least 2 folds)")
    test_idx = np.where(~trainval)[0]
    for k in folds:
        yield int(k), np.where(trainval & (fold != k))[0], np.where(trainval & (fold == k))[0], test_idx


def leave_one_patient_out(meta):
    """Yield (test_patient, train_idx, test_idx) for every patient."""
    patients = meta["Patient_ID"].to_numpy()
    for patient in np.unique(patients):
        test = patients == patient
        yield patient, np.where(~test)[0], np.where(test)[0]
