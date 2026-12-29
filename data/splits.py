"""Data splits.

The split is made per PATIENT: all maps (and so all EGMs) of one patient are always in the
same set (test, or the same CV fold). Otherwise EGMs of one patient could end up in both
training and testing, and the results would be too optimistic.

patient_group_split follows van Dasselaar's procedure (M3_JD_Kubeflow/02_LABGATR_CV.ipynb),
but with the patient instead of the map as unit:
  - stratification bins: 10 quantile bins of the number of STD points per patient
  - test patients: train_test_split(test_size=test_fraction, stratify=bins, random_state=42)
  - 5 folds on the other patients: StratifiedKFold(5, shuffle=True, random_state=42)

Her own split was made per map. A split file (e.g. hers, exported on Kubeflow) is
therefore checked: if one patient's maps are in different sets, an error is raised.

split_b makes the split used for the real data (decision 29-12-2026, "split B"):
  - test: exactly Joanne's 20 test maps (her EXCEL_MODEL_OUTPUT folder)
  - excluded: the other maps of those test patients ("sibling maps", 7 maps of 6 patients);
    in her split they were in training/validation, which leaks the test patients' atria
  - trainval: the remaining maps, in 5 folds with StratifiedGroupKFold: stratified on her
    10 quantile bins of the number of STD points per map (bins computed on all maps, as
    she did), grouped by patient so all maps of a patient are in the same fold
tools/make_split_b.py writes it once to a CSV, which main.py then uses as SPLIT_FILE.

get_split is the entry point used by main.py: it loads a split file if one is given,
and otherwise makes the patient split above.
"""

from pathlib import Path

import numpy as np
import pandas as pd


def map_file_name(patient, map_name):
    """File name of a map as in Joanne's LAB-GATr input folder."""
    return f"df_{patient}_{map_name}.csv"


def patient_group_split(meta, y, test_fraction=0.2, n_folds=5, n_bins=10, seed=42):
    """Return a DataFrame with one row per map: Patient_ID, Map, File, N_points, N_STD,
    Split ('test' or 'trainval'), Fold (1..n_folds = validation fold, 0 for test maps).
    The split itself is made on patients, so all maps of a patient get the same Split/Fold."""
    from sklearn.model_selection import StratifiedKFold, train_test_split
    from sklearn.preprocessing import KBinsDiscretizer

    maps = (pd.DataFrame({"Patient_ID": meta["Patient_ID"].astype(str).to_numpy(),
                          "Map": meta["Map"].to_numpy(), "y": y})
            .groupby(["Patient_ID", "Map"], sort=False)["y"].agg(N_points="size", N_STD="sum").reset_index())
    maps["File"] = [map_file_name(p, m) for p, m in zip(maps.Patient_ID, maps.Map)]
    maps = maps.sort_values("File").reset_index(drop=True)

    # One row per patient: total number of STD points over all of its maps
    patients = maps.groupby("Patient_ID")["N_STD"].sum().reset_index().sort_values("Patient_ID")
    patients = patients.reset_index(drop=True)
    n = len(patients)
    if n < 2:
        raise ValueError("At least 2 patients are needed to make a split")

    n_test = max(1, round(test_fraction * n))
    n_folds = min(n_folds, n - n_test)

    try:
        bins = KBinsDiscretizer(n_bins=n_bins, encode="ordinal", strategy="quantile") \
            .fit_transform(patients[["N_STD"]].to_numpy(dtype=float)).astype(int).ravel()
        train_val, test = train_test_split(np.arange(n), test_size=n_test, stratify=bins, random_state=seed)
    except ValueError:                      # too few patients per bin to stratify
        bins = np.zeros(n, dtype=int)
        train_val, test = train_test_split(np.arange(n), test_size=n_test, random_state=seed)

    patients["Split"], patients["Fold"] = "trainval", 0
    patients.loc[test, "Split"] = "test"
    if n_folds >= 2:
        try:
            folds = list(StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
                         .split(train_val, bins[train_val]))
        except ValueError:
            from sklearn.model_selection import KFold
            folds = list(KFold(n_splits=n_folds, shuffle=True, random_state=seed).split(train_val))
        for k, (_, val) in enumerate(folds, 1):
            patients.loc[train_val[val], "Fold"] = k

    # Every map gets the Split/Fold of its patient
    return maps.merge(patients[["Patient_ID", "Split", "Fold"]], on="Patient_ID", how="left")


def split_b(cohort, test_maps, n_folds=5, n_bins=10, seed=42):
    """Split B on Joanne's cohort (see the module docstring).

    cohort    : one row per point with Patient_ID, Map, Map_file, Label (data/cohort.py)
    test_maps : set of (Patient_ID, Map_file) of her 20 test maps
    Returns one row per map: Patient_ID, Map, Map_file, File, N_points, N_STD,
    Split ('test' / 'trainval' / 'excluded') and Fold (1..n_folds for trainval, 0 otherwise).
    """
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.preprocessing import KBinsDiscretizer

    maps = (cohort.groupby(["Patient_ID", "Map", "Map_file"], sort=True)["Label"]
            .agg(N_points="size", N_STD="sum").reset_index())
    maps["File"] = [map_file_name(p, m) for p, m in zip(maps.Patient_ID, maps.Map_file)]
    keys = list(zip(maps.Patient_ID, maps.Map_file))
    unknown = set(test_maps) - set(keys)
    if unknown:
        raise ValueError(f"Test maps not in the cohort: {sorted(unknown)}")

    is_test = np.array([k in test_maps for k in keys])
    test_patients = set(maps.Patient_ID[is_test])
    is_excluded = ~is_test & maps.Patient_ID.isin(test_patients).to_numpy()
    maps["Split"] = np.where(is_test, "test", np.where(is_excluded, "excluded", "trainval"))
    maps["Fold"] = 0

    # Her stratification: 10 quantile bins of the number of STD points per map, on all maps
    bins = KBinsDiscretizer(n_bins=n_bins, encode="ordinal", strategy="quantile") \
        .fit_transform(maps[["N_STD"]].to_numpy(dtype=float)).astype(int).ravel()
    trainval = np.where(maps.Split == "trainval")[0]
    folds = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed) \
        .split(trainval, bins[trainval], groups=maps.Patient_ID.to_numpy()[trainval])
    for k, (_, val) in enumerate(folds, 1):
        maps.loc[trainval[val], "Fold"] = k
    return maps


def load_split_file(path):
    """Load a split exported earlier (or from Kubeflow) with columns Patient_ID, Map, Split, Fold.
    Patient_ID and Map are read as text, so "001" keeps its leading zeros."""
    split = pd.read_csv(path, dtype={"Patient_ID": str, "Map": str, "Map_file": str})
    return split


def check_patient_groups(split_maps):
    """Raise an error if the maps of one patient are in different sets (test / different folds).
    'excluded' maps (split B) are left out of the check: they are not used at all."""
    used = split_maps[split_maps["Split"] != "excluded"]
    groups = used.assign(Patient_ID=used["Patient_ID"].astype(str)) \
        .groupby("Patient_ID")[["Split", "Fold"]].nunique()
    mixed = groups[(groups["Split"] > 1) | (groups["Fold"] > 1)].index.tolist()
    if mixed:
        raise ValueError(f"The maps of {len(mixed)} patient(s) are in different sets "
                         f"(data leakage between training and testing): {mixed}")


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
    """Stratified five-fold cross-validation on the training+validation patients (as in van
    Dasselaar's thesis), on point level. split/fold come from point_split().

    Yields (fold, train_idx, val_idx, test_idx) for every fold k: the patients of fold k are
    the validation set, the patients of the other folds the training set. The test patients
    are the same in every fold and are never used for training or early stopping.
    """
    split, fold = np.asarray(split), np.asarray(fold)
    trainval = split == "trainval"
    folds = sorted(set(fold[trainval]) - {0})
    if len(folds) < 2:
        raise ValueError("Too few patients for cross-validation (need at least 2 folds)")
    test_idx = np.where(split == "test")[0]          # 'excluded' maps (split B) are never used
    for k in folds:
        yield int(k), np.where(trainval & (fold != k))[0], np.where(trainval & (fold == k))[0], test_idx


def get_split(meta, y, split_file=None):
    """Per EGM: Split ('test' / 'trainval') and Fold (1-5, 0 = test).

    Uses the split file if given, otherwise makes a patient split. Either way all EGMs
    of one patient are in the same set (checked).
    Returns split (n,), fold (n,) and the table with one row per map (to save with the results).
    """
    if split_file:
        split_maps = load_split_file(split_file)
    else:
        print("No SPLIT_FILE given - making a new split per patient")
        split_maps = patient_group_split(meta, y)
    check_patient_groups(split_maps)
    split, fold = point_split(meta, split_maps)
    return split, fold, split_maps
