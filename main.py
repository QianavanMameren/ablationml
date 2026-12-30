"""Feature vector per EGM, per model, as input for LAB-GATr.

  1. Cohort  Joanne's LAB-GATr points (EXCEL_LABGATR_NN) = the master point list: which maps
             and points, label (0/1), positions and orientations (data/cohort.py).
  2. Split   split B (SPLIT_FILE, tools/make_split_b.py): her 20 test maps, the 7 sibling maps
             of her test patients excluded, 5 folds on the other 108 maps, grouped by patient.
  3. EGMs    from the raw files (RAW_DIR), per map, matched on Point_ID, labels checked.
  4. Preprocess  band-pass 20-250 Hz, notch 50 Hz, length 512 (CNN_2500: the full 2500
             samples, not resampled). No point is removed: she already
             removed ablation points, the 2 mm points and EGMs above 6 mV.
  5. Model   Handcrafted (her 18 features, baseline) and MomentFrozen: no training, features
             computed once. MomentFineTuned / CNN: trained per fold (on the other 4 folds, early
             stopping on fold k); test patients are never used for training.
  6. Feature vector: one per EGM (no averaging).
  7. Export  (data/export.py)
             EXCEL/df_<patient>_<map>.xlsx: one per map, raw CARTO columns except EGM_ +
             Map_file, Orientation_X/Y/Z, STD, Split, Fold + full feature vector, NOT normalised.
             Per fold: LABGATR_INPUT/ (top 18 by AUC), LABGATR_INPUT_FULL/ (full vector),
             selected_features.csv, minmax_parameters.csv; selection and min-max fitted on the
             training patients of that fold only.

Results: RESULT_DIR/<DD-MM-YYYY>_<split file name>/
    split_maps.csv
    Handcrafted/                  EXCEL/  +  fold1..fold5/ LABGATR_INPUT/ + selected_features.csv + minmax_parameters.csv
    MomentFrozen/                 EXCEL/  +  fold1..fold5/ LABGATR_INPUT/ + LABGATR_INPUT_FULL/ + the two .csv
    MomentFineTuned/fold1..fold5/ EXCEL/ + LABGATR_INPUT/ + LABGATR_INPUT_FULL/ + the two .csv
    CNN/fold1..fold5/             EXCEL/ + LABGATR_INPUT/ + LABGATR_INPUT_FULL/ + the two .csv
    CNN_2500/fold1..fold5/        same as CNN
"""

import hashlib
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from data.cohort import ORIENTATIONS, POSITIONS, iter_raw_maps, load_cohort
from data.export import per_egm_table, run_dir, save_excel_per_map, save_labgatr_fold
from data.preprocessing import EGMPreprocessor
from data.splits import check_patient_groups, load_split_file, stratified_cv_folds
from models.Handcrafted import Handcrafted
from models.MomentFineTuned import MomentFineTuned
from models.MomentModel import MomentModel
from models.SinglePointCNN import SinglePointCNN

# ----------------------------------------------------------------------------- settings
# Everything is read directly from the external hard drive (nothing is copied)
COHORT_DIR = Path(os.environ.get("COHORT_DIR", r"D:\M3-stages\Bestanden Joanne (september 2024- september 2025)"
                                               r"\Patiënten\EXCEL_STUDY_COHORT"))
NN_DIR = os.environ.get("NN_DIR", str(COHORT_DIR / "EXCEL_LABGATR_NN"))     # master point list
RAW_DIR = os.environ.get("RAW_DIR", r"D:\M2-stages\Bestanden Qiana\X_EXCEL_RAW")  # raw EGMs
SPLIT_FILE = os.environ.get("SPLIT_FILE", r"D:\M2-stages\Bestanden Qiana\split_B.csv")
# Feature vectors are written to the external hard drive
RESULT_DIR = os.environ.get("RESULT_DIR", r"D:\M2-stages\Bestanden Qiana\RESULT_FEATURE_VECTOR")
# For a quick test: use only this many maps per set (test, fold 1, ..., fold 5). Empty = all maps.
MAX_MAPS = int(os.environ["MAX_MAPS"]) if os.environ.get("MAX_MAPS") else None

SEED = 0

# Models and their settings. Put # before a line to skip that model.
EXTRACTORS = {
    "Handcrafted":     lambda cohort: Handcrafted(cohort),
    "MomentFrozen":    lambda cohort: MomentModel(model_name="AutonLab/MOMENT-1-large"),
    # Same model size as MomentFrozen, so the only difference is the fine-tuning (GPU advised)
    # 6 of the 24 encoder blocks are trained (25%, the same share as 2 of 8 in MOMENT-1-small)
    "MomentFineTuned": lambda cohort: MomentFineTuned(model_name="AutonLab/MOMENT-1-large", n_unfrozen_blocks=6,
                                                      epochs=5, seed=SEED),
    "CNN":             lambda cohort: SinglePointCNN(embedding_dim=128, epochs=30, seed=SEED),
    # Same CNN and settings, but on the full EGM (2500 samples at 1000 Hz) instead of 512
    "CNN_2500":        lambda cohort: SinglePointCNN(embedding_dim=128, epochs=30, seed=SEED),
}
# EGM length per model; models that are not listed get 512 samples (input length of MOMENT)
N_STEPS = {"CNN_2500": 2500}
# --------------------------------------------------------------------------------------


def select_maps(split_maps, max_maps=None):
    """The maps that are used: all but the 'excluded' ones (optionally only max_maps per set)."""
    used = split_maps[split_maps["Split"] != "excluded"]
    if max_maps:
        used = used.groupby(["Split", "Fold"], group_keys=False).head(max_maps)
    return used.reset_index(drop=True)


def load_egms(points, raw_dir, n_steps=512):
    """EGMs of all points (n_steps samples each), preprocessed per map. Returns egm, meta and the points rows, all
    three in the same row order.

    meta = all raw CARTO columns except the EGM samples (Label stays the original text), with
    the positions and orientations of the cohort, i.e. what LAB-GATr receives (the raw
    positions differ slightly from hers and the raw files have no orientations), + Map_file."""
    preprocessor = EGMPreprocessor(fs=1000.0, n_steps=n_steps, remove_points=False, keep_full=False)
    egms, metas, ordered = [], [], []
    for i, (rows, raw) in enumerate(iter_raw_maps(points, raw_dir), 1):
        data = preprocessor.transform(raw)            # no point removed: 1:1 with rows
        meta = data.meta.copy()
        meta["Map_file"] = rows["Map_file"].to_numpy()
        for col in POSITIONS + ORIENTATIONS:
            meta[col] = rows[col].to_numpy(dtype=float)
        egms.append(data.egm)
        metas.append(meta)
        ordered.append(rows)
        print(f"\r  preprocessed {i} maps, {sum(len(e) for e in egms)} EGMs", end="")
    print()
    return np.concatenate(egms), pd.concat(metas, ignore_index=True), pd.concat(ordered, ignore_index=True)


def frozen_features_cached(extractor, egm, cache_dir):
    """The frozen MOMENT does not learn, so its features are computed once and cached
    (MOMENT-1-large takes hours on CPU for the full cohort)."""
    key = hashlib.md5(egm.tobytes()).hexdigest()[:12]
    path = Path(cache_dir) / f"{extractor.name}_{Path(extractor.model_name).name}_{key}.npy"
    if path.exists():
        print(f"  using cached features {path.name}")
        return np.load(path)
    features = extractor.transform(egm)
    os.makedirs(cache_dir, exist_ok=True)
    np.save(path, features)
    return features


def fold_train_masks(split, fold):
    """Per LAB-GATr fold k: which EGMs are training data (trainval patients not in fold k).
    These are used to fit the top-18 selection and the min-max of that fold. With fewer than
    2 folds (quick test): {None: all trainval EGMs}."""
    split, fold = np.asarray(split), np.asarray(fold)
    trainval = split == "trainval"
    folds = sorted(set(fold[trainval]) - {0})
    if len(folds) < 2:
        return {None: trainval}
    return {int(k): trainval & (fold != k) for k in folds}


def main():
    np.random.seed(SEED)

    # 1-2. Cohort + split B (only the maps that are used)
    cohort = load_cohort(NN_DIR)
    split_maps = load_split_file(SPLIT_FILE)
    check_patient_groups(split_maps)
    used_maps = select_maps(split_maps, MAX_MAPS)
    points = cohort.merge(used_maps[["Patient_ID", "Map_file", "Split", "Fold"]],
                          on=["Patient_ID", "Map_file"], how="inner", validate="many_to_one")
    print(used_maps.groupby(["Split", "Fold"]).agg(patients=("Patient_ID", "nunique"), maps=("Map", "size"),
                                                  points=("N_points", "sum"), STD=("N_STD", "sum")))

    out = run_dir(RESULT_DIR, SPLIT_FILE)
    used_maps.to_csv(out / "split_maps.csv", index=False)

    egm, loaded_steps = None, None
    for name, make in EXTRACTORS.items():
        # 3-4. EGMs from the raw files, preprocessed per map (order = iter_raw_maps order).
        # Only loaded again when this model needs another EGM length than the previous one.
        n_steps = N_STEPS.get(name, 512)
        if n_steps != loaded_steps:
            egm = None                                      # free the memory first
            print(f"Loading EGMs from {RAW_DIR} ({n_steps} samples per EGM)")
            egm, meta, rows = load_egms(points, RAW_DIR, n_steps)
            loaded_steps = n_steps
            y = rows["Label"].to_numpy(dtype=int)           # = make_std_labels(raw), checked per map
            split, fold = rows["Split"].to_numpy(), rows["Fold"].to_numpy()
            train_masks = fold_train_masks(split, fold)
            print(f"  {len(egm)} EGMs, {int(y.sum())} STD")

        # 5-7. Model -> feature vector per EGM -> export
        print(f"\n=== {name} ===")
        start = time.time()
        extractor = make(cohort)
        names = getattr(extractor, "feature_names", None)
        if not extractor.trainable:
            # No labels used -> one set of features for all EGMs (one Excel set), but the top 18
            # and the min-max of the LAB-GATr CSVs are fitted per fold on that fold's training patients
            if hasattr(extractor, "model_name"):
                features = frozen_features_cached(extractor, egm, Path(RESULT_DIR) / "cache")
            else:
                features = extractor.transform(egm, meta)
            table = per_egm_table(meta, y, split, fold, features, feature_names=names)
            save_excel_per_map(table, out / name / "EXCEL")
            for k, train_mask in train_masks.items():
                fold_dir = out / name / f"fold{k}" if k is not None else out / name
                save_labgatr_fold(table, fold_dir, train_mask, feature_cols=names)
            print(f"  saved to {out / name}")
        else:
            # Trained: one model per fold, never sees its validation fold or the test patients
            for k, train, val, test in stratified_cv_folds(split, fold):
                print(f"  fold {k}: train {len(train)} EGMs, validation {len(val)}, test {len(test)}")
                extractor = make(cohort)
                extractor.fit(egm[train], y[train], meta.iloc[train].reset_index(drop=True),
                              val=(egm[val], y[val], meta.iloc[val].reset_index(drop=True)))
                features = extractor.transform(egm, meta)
                table = per_egm_table(meta, y, split, fold, features, feature_names=names)
                fold_dir = out / name / f"fold{k}"
                save_excel_per_map(table, fold_dir / "EXCEL")
                save_labgatr_fold(table, fold_dir, train_masks[k], feature_cols=names)
                print(f"  saved to {fold_dir}")
        print(f"  {features.shape[1]} features per EGM ({time.time() - start:.0f} s)")


if __name__ == "__main__":
    main()
