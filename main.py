"""Feature vector per EGM, per model, as input for LAB-GATr.

  1. Load    the raw CARTO data from the external hard drive (one row per EGM).
  2. Preprocess  remove ablation points and non-STD points within 2 mm of STD, band-pass
             20-250 Hz, notch 50 Hz, amplitude check, length 512.
  3. Label   STD = 1 if the Label contains "cfae", otherwise 0.
  4. Split   Joanne's split (SPLIT_FILE) or, without it, a split made with her procedure.
             All maps of one patient are always in the same set (checked).
  5. Model   MomentFrozen: no training, features computed once for all EGMs.
             MomentFineTuned / CNN: trained once per fold (on the other 4 folds, early
             stopping on fold k); test patients are never used for training.
  6. Feature vector: one per EGM (no averaging).
  7. Export  features.xlsx: all raw CARTO columns except EGM_ + STD, Split, Fold, F_1..F_d
             (features not normalised).
             LABGATR_INPUT/df_<patient>_<map>.csv: one CSV per map in Joanne's LAB-GATr format,
             features min-max normalised per fold on the training patients of that fold
             (the folds that are not fold k, never test), + minmax_parameters.csv.

Results: RESULT_DIR/<DD-MM-YYYY>_<input name>/
    split_maps.csv
    MomentFrozen/                 features.xlsx  +  fold1..fold5/ LABGATR_INPUT/ + minmax_parameters.csv
    MomentFineTuned/fold1..fold5/ features.xlsx + LABGATR_INPUT/ + minmax_parameters.csv
    CNN/fold1..fold5/             features.xlsx + LABGATR_INPUT/ + minmax_parameters.csv
With fewer than 2 folds (very small data) there are no fold folders: the min-max is then
fitted on all trainval patients.
"""

import hashlib
import os
import time
from pathlib import Path

import numpy as np

from data.export import per_egm_table, run_dir, save_excel, save_labgatr_csvs
from data.labels import label_summary, make_std_labels
from data.preprocessing import EGMPreprocessor, load_raw_data
from data.splits import get_split, stratified_cv_folds
from models.MomentFineTuned import MomentFineTuned
from models.MomentModel import MomentModel
from models.SinglePointCNN import SinglePointCNN

# ----------------------------------------------------------------------------- settings
# Raw data is read directly from the external hard drive (nothing is copied)
DATA_PATH = os.environ.get("DATA_PATH", r"D:\M2-stages\Bestanden Qiana\2112_EXCEL_RAW_TEST\2112_Data_Structure_001_11_2_3_33.xlsx")
# Feature vectors are written to the external hard drive
RESULT_DIR = os.environ.get("RESULT_DIR", r"D:\M2-stages\Bestanden Qiana\RESULT_FEATURE_VECTOR")

# Joanne's split (CSV with Patient_ID, Map, Split, Fold, e.g. from
# tools/export_joanne_split_kubeflow.py). Empty = make a split with her procedure.
SPLIT_FILE = os.environ.get("SPLIT_FILE") or None

SEED = 0

# Models and their settings. Put # before a line to skip that model.
EXTRACTORS = {
    "MomentFrozen":    lambda: MomentModel(model_name="AutonLab/MOMENT-1-large"),
    # Same model size as MomentFrozen, so the only difference is the fine-tuning (GPU advised)
    # 6 of the 24 encoder blocks are trained (25%, the same share as 2 of 8 in MOMENT-1-small)
    "MomentFineTuned": lambda: MomentFineTuned(model_name="AutonLab/MOMENT-1-large", n_unfrozen_blocks=6,
                                               epochs=5, seed=SEED),
    "CNN":             lambda: SinglePointCNN(embedding_dim=128, epochs=30, seed=SEED),
}
# --------------------------------------------------------------------------------------


def frozen_features_cached(extractor, egm, cache_dir):
    """The frozen MOMENT does not learn, so its features are computed once and cached
    (MOMENT-1-large takes ~80 min on CPU)."""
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
    These are used to fit the min-max normalisation of that fold. With fewer than 2 folds:
    {None: all trainval EGMs}."""
    split, fold = np.asarray(split), np.asarray(fold)
    trainval = split == "trainval"
    folds = sorted(set(fold[trainval]) - {0})
    if len(folds) < 2:
        return {None: trainval}
    return {int(k): trainval & (fold != k) for k in folds}


def main():
    np.random.seed(SEED)

    # 1-2. Load + preprocess
    print(f"Loading {DATA_PATH}")
    data = EGMPreprocessor(fs=1000.0, max_amplitude_mv=6.0, n_steps=512).transform(load_raw_data(DATA_PATH))
    egm, meta = data.egm, data.meta
    print("Preprocessing:", data.report)

    # 3. Labels
    y = make_std_labels(meta)
    print("Points per patient:\n", label_summary(meta, y))

    # 4. Split (per patient, all maps of a patient in the same set)
    split, fold, split_maps = get_split(meta, y, SPLIT_FILE)
    out = run_dir(RESULT_DIR, DATA_PATH)
    split_maps.to_csv(out / "split_maps.csv", index=False)
    print(split_maps.groupby(["Split", "Fold"]).agg(patients=("Patient_ID", "nunique"), maps=("Map", "size")))

    # 5-7. Model -> feature vector per EGM -> export
    train_masks = fold_train_masks(split, fold)
    for name, make in EXTRACTORS.items():
        print(f"\n=== {name} ===")
        start = time.time()
        extractor = make()
        if not extractor.trainable:
            # Frozen: no labels used -> one set of features for all EGMs (one Excel), but the
            # min-max of the LAB-GATr CSVs is fitted per fold on that fold's training patients
            features = frozen_features_cached(extractor, egm, Path(RESULT_DIR) / "cache")
            table = per_egm_table(meta, y, split, fold, features)
            save_excel(table, out / name / "features.xlsx")
            for k, train_mask in train_masks.items():
                fold_dir = out / name / f"fold{k}" if k is not None else out / name
                save_labgatr_csvs(table, fold_dir / "LABGATR_INPUT", train_mask)
            print(f"  saved to {out / name}")
        else:
            # Trained: one model per fold, never sees its validation fold or the test patients
            for k, train, val, test in stratified_cv_folds(split, fold):
                print(f"  fold {k}: train {len(train)} EGMs, validation {len(val)}, test {len(test)}")
                extractor = make()
                extractor.fit(egm[train], y[train], meta.iloc[train].reset_index(drop=True),
                              val=(egm[val], y[val], meta.iloc[val].reset_index(drop=True)))
                features = extractor.transform(egm, meta)
                table = per_egm_table(meta, y, split, fold, features)
                save_excel(table, out / name / f"fold{k}" / "features.xlsx")
                save_labgatr_csvs(table, out / name / f"fold{k}" / "LABGATR_INPUT", train_masks[k])
                print(f"  saved to {out / name / f'fold{k}'}")
        print(f"  {features.shape[1]} features per EGM ({time.time() - start:.0f} s)")


if __name__ == "__main__":
    main()
