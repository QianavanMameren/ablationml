"""Feature vectors of all patient data, one per model.

  1. Load the raw EGMs from the external hard drive and preprocess them.
  2. Split the maps as in van Dasselaar's thesis: 20 test maps + stratified five-fold
     cross-validation on the training/validation maps (saved as split_maps.csv).
  3. Every model computes a feature vector per EGM point (all features, no selection):
       MomentFrozen 1024, MomentFineTuned 512, SinglePointCNN 128, SpatialCNN 128 values.
     Trainable models (MomentFineTuned, SinglePointCNN, SpatialCNN) are trained once per
     fold: on the 4 training folds, early stopping on the validation fold; test maps are
     never used for training. The frozen MOMENT does not learn, so it runs once.
  4. Per model (and per fold) these are averaged over all points -> one feature vector.
  5. Saved as Excel on the hard drive: DD-MM-YYYY_feature_vectors_<input file>.xlsx
"""

import hashlib
import os
import time
from pathlib import Path

import numpy as np

from data.export import save_feature_vectors_excel
from data.labels import label_summary, make_std_labels
from data.preprocessing import EGMPreprocessor, load_raw_data
from data.splits import joanne_map_split, load_split_file, point_split, stratified_cv_folds
from models.MomentFineTuned import MomentFineTuned
from models.MomentModel import MomentModel
from models.SinglePointCNN import SinglePointCNN
from models.SpatialCNN import SpatialCNN

# ----------------------------------------------------------------------------- settings
# Raw data is read directly from the external hard drive (nothing is copied)
DATA_PATH = os.environ.get("DATA_PATH", r"D:\M2-stages\Bestanden Qiana\2112_EXCEL_RAW_TEST\2112_Data_Structure_001_11_2_3_33.xlsx")
# Feature vectors are written to the external hard drive
RESULT_DIR = os.environ.get("RESULT_DIR", r"D:\M2-stages\Bestanden Qiana\RESULT_FEATURE_VECTOR")

SEED = 0

# Map split. None = make Joanne's split here (20 test maps + stratified 5-fold CV,
# random_state=42). Or give the path of a split CSV exported on Kubeflow with
# tools/export_joanne_split_kubeflow.py to use her exact split.
SPLIT_FILE = os.environ.get("SPLIT_FILE") or None

# Models and their settings. Put # before a line to skip that model.
EXTRACTORS = {
    "MomentFrozen":    lambda: MomentModel(model_name="AutonLab/MOMENT-1-large"),
    "MomentFineTuned": lambda: MomentFineTuned(model_name="AutonLab/MOMENT-1-small", n_unfrozen_blocks=2,
                                               epochs=5, seed=SEED),
    "SinglePointCNN":  lambda: SinglePointCNN(embedding_dim=128, epochs=30, seed=SEED),
    "SpatialCNN":      lambda: SpatialCNN(k_neighbours=6, embedding_dim=128, epochs=30, seed=SEED),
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


def main():
    np.random.seed(SEED)

    # 1. Load + preprocess
    print(f"Loading {DATA_PATH}")
    data = EGMPreprocessor(fs=1000.0, max_amplitude_mv=6.0, n_steps=512).transform(load_raw_data(DATA_PATH))
    egm, meta = data.egm, data.meta
    y = make_std_labels(meta)
    print("Preprocessing:", data.report)
    print("Points per patient:\n", label_summary(meta, y))

    # 2. Test maps + stratified five-fold cross-validation (whole maps, never split up)
    split_maps = load_split_file(SPLIT_FILE) if SPLIT_FILE else joanne_map_split(meta, y)
    split, fold = point_split(meta, split_maps)
    os.makedirs(RESULT_DIR, exist_ok=True)
    split_path = Path(RESULT_DIR) / f"split_maps_{Path(DATA_PATH).stem}.csv"
    split_maps.to_csv(split_path, index=False)
    print(f"\nSplit saved to {split_path}")
    print(split_maps.groupby(["Split", "Fold"]).agg(maps=("Map", "size"), points=("N_points", "sum"),
                                                    std=("N_STD", "sum")))
    folds = list(stratified_cv_folds(split, fold))

    # 3-4. Per model (per fold if it learns): feature vector per point, then the mean
    vectors, info = {}, {"data_path": DATA_PATH, "split": SPLIT_FILE or "joanne_map_split (made here)",
                         "preprocessing": data.report, "n_points": len(y), "n_std_points": int(y.sum())}
    for name, make in EXTRACTORS.items():
        print(f"\n=== {name} ===")
        start = time.time()
        extractor = make()
        if extractor.trainable:
            for k, train, val, test in folds:
                print(f"  fold {k}/{len(folds)}: train {len(train)} points, validation {len(val)}, test {len(test)}")
                extractor.fit(egm[train], y[train], meta.iloc[train].reset_index(drop=True),
                              val=(egm[val], y[val], meta.iloc[val].reset_index(drop=True)))
                features = extractor.transform(egm, meta)
                vectors[f"{name}_fold{k}"] = features.mean(axis=0)
        else:
            features = frozen_features_cached(extractor, egm, Path(RESULT_DIR) / "cache")
            vectors[name] = features.mean(axis=0)
        info[f"{name}_length"] = features.shape[1]
        info[f"{name}_time_s"] = round(time.time() - start, 1)
        print(f"  feature vector: {features.shape[1]} values ({info[f'{name}_time_s']} s)")

    # 5. Save
    path = save_feature_vectors_excel(RESULT_DIR, DATA_PATH, vectors, info)
    print(f"\nFeature vectors saved to {path}")


if __name__ == "__main__":
    main()
