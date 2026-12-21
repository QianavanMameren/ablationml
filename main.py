"""Feature pipeline: raw EGMs -> feature vectors per point -> input for LAB-GATr (Kubeflow).

Research question: can MOMENT / CNN features replace van Dasselaar's 18 handcrafted EGM
features as LAB-GATr input for STD (= CFAE) classification per point?

Steps
  1. Preprocessing, identical to Joanne's code (ablation removed, 2 mm rule, 20-250 Hz
     band-pass, 50 Hz notch, |V| > 6 removed).
  2. Her 18 handcrafted features (her own code). Points where they cannot be computed
     are dropped (as she did), so ALL extractors use exactly the same points.
  3. Split per map as in her LAB-GATr notebook: 20 test maps + stratified 5-fold CV.
  4. Feature extractors: frozen MOMENT, fine-tuned MOMENT, single-point CNN, spatial CNN.
     Trainable extractors are trained on the train/validation maps only; the test maps
     stay unseen.
  5. Importance of every feature = its ROC AUC (as in her section 3.2.5), computed on the
     train/validation maps only. Plot: number of features vs ROC AUC.
  6. Top-18 features per extractor -> min-max [0, 1] (fit on train/validation maps) ->
     one CSV per map in her LAB-GATr format. Her 18 features are exported the same way.
     Run her LAB-GATr notebook on each folder (only root_dir changes).
  7. Quick check: logistic regression on the train/validation maps, tested on the test maps.

Note: trainable extractors and the top-18 selection used the labels of all train/validation
maps, so LAB-GATr's CV results are slightly optimistic for them; the 20 test maps are clean.
Compare the extractors on the test maps.
"""

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from data.export import export_labgatr_maps, run_dir, save_all_features, save_importance_excel
from data.labels import label_summary, make_std_labels
from data.preprocessing import EGMPreprocessor, load_raw_data
from data.splits import joanne_map_split, load_split_file, point_split
from evaluation.feature_importance import (AUC_THRESHOLD, feature_auc, minmax_apply, minmax_fit,
                                           plot_importance_curves)
from evaluation.metrics import binary_metrics, linear_probe
from features.handcrafted import FEATURE_NAMES as HANDCRAFTED_NAMES
from features.handcrafted import compute_handcrafted
from models.MomentFineTuned import MomentFineTuned
from models.MomentModel import MomentModel
from models.SinglePointCNN import SinglePointCNN
from models.SpatialCNN import SpatialCNN

# ----------------------------------------------------------------------------- settings
# Paths can be overridden with environment variables (e.g. on Kubeflow)
# DATA_PATH: one file, or a folder with one file per map (e.g. Joanne's EXCEL_RAW folder)
DATA_PATH = os.environ.get("DATA_PATH", r"D:\M2-stages\Bestanden Qiana\2112_EXCEL_RAW_TEST\2112_Data_Structure_001_11_2_3_33.xlsx")
RESULT_DIR = os.environ.get("RESULT_DIR", r"D:\M2-stages\Bestanden Qiana\RESULT_FEATURE_VECTOR")
# Exported split (Patient_ID, Map, Split, Fold), e.g. made with tools/export_joanne_split_kubeflow.py.
# None: the split is rebuilt with Joanne's procedure (see data/splits.py).
SPLIT_FILE = os.environ.get("SPLIT_FILE") or None

N_SELECT = 18                   # number of features per extractor for LAB-GATr (= Joanne's 18)
SEED = 0
N_JOBS = -1                     # CPU cores for the handcrafted features (-1 = all)
MAX_POINTS_PER_MAP = None       # e.g. 30 for a quick test run; None = all points

# Learned extractors and their settings. Put # before a line to skip that extractor.
EXTRACTORS = {
    "MomentFrozen":    lambda: MomentModel(model_name="AutonLab/MOMENT-1-large"),
    "MomentFineTuned": lambda: MomentFineTuned(model_name="AutonLab/MOMENT-1-small", n_unfrozen_blocks=2,
                                               epochs=5, seed=SEED),
    "SinglePointCNN":  lambda: SinglePointCNN(embedding_dim=128, epochs=30, seed=SEED),
    "SpatialCNN":      lambda: SpatialCNN(k_neighbours=6, embedding_dim=128, epochs=30, seed=SEED),
}
# --------------------------------------------------------------------------------------


def frozen_features_cached(extractor, egm, cache_dir):
    """Frozen extractors do not depend on labels: compute once per data set and cache."""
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
    out = run_dir(RESULT_DIR, DATA_PATH)
    cache = Path(RESULT_DIR) / "cache"
    print(f"Results go to {out}")

    # 1. Load + preprocess
    print(f"\n[1] Loading {DATA_PATH}")
    data = EGMPreprocessor(fs=1000.0, max_amplitude_mv=6.0, n_steps=512).transform(load_raw_data(DATA_PATH))
    egm, egm_full, meta = data.egm, data.egm_full, data.meta
    report = dict(data.report)

    if MAX_POINTS_PER_MAP:      # quick test run: a random subset of every map
        rng = np.random.default_rng(SEED)
        keep = np.sort(np.concatenate([rng.permutation(idx)[:MAX_POINTS_PER_MAP]
                                       for idx in meta.groupby(["Patient_ID", "Map"]).indices.values()]))
        egm, egm_full, meta = egm[keep], [egm_full[i] for i in keep], meta.iloc[keep].reset_index(drop=True)
        report["test_run_points"] = len(keep)
    y = make_std_labels(meta)

    # 2. Joanne's handcrafted features; drop points where they are not defined
    print(f"\n[2] Handcrafted features ({len(egm_full)} EGMs, ~5 s each, cached per map)")
    handcrafted = compute_handcrafted(egm_full, meta, cache / "handcrafted", n_jobs=N_JOBS)
    valid = ~np.isnan(handcrafted).any(axis=1)
    report["removed_handcrafted_nan"] = int((~valid).sum())
    egm, meta, y, handcrafted = egm[valid], meta[valid].reset_index(drop=True), y[valid], handcrafted[valid]
    report["final_points"] = len(y)
    print("Preprocessing:", report)
    print("Points per patient:\n", label_summary(meta, y))

    # 3. Split per map
    split_maps = load_split_file(SPLIT_FILE) if SPLIT_FILE else joanne_map_split(meta, y)
    split_maps.to_csv(out / "split_maps.csv", index=False)
    split, fold = point_split(meta, split_maps)
    tv, test = split == "trainval", split == "test"
    print(f"\n[3] Split: {(split_maps.Split == 'trainval').sum()} train/val maps ({tv.sum()} points, "
          f"{y[tv].sum()} STD), {(split_maps.Split == 'test').sum()} test maps ({test.sum()} points, {y[test].sum()} STD)")
    meta_tv = meta[tv].reset_index(drop=True)

    # 4. Feature extraction (all points; trainable extractors trained on train/val maps only)
    all_features = {"Handcrafted18": (handcrafted, list(HANDCRAFTED_NAMES))}
    fit_times = {"Handcrafted18": None}
    for name, make in EXTRACTORS.items():
        print(f"\n[4] {name}")
        start = time.time()
        extractor = make()
        if extractor.trainable:
            extractor.fit(egm[tv], y[tv], meta_tv)
            features = extractor.transform(egm, meta)
        else:
            features = frozen_features_cached(extractor, egm, cache)
        fit_times[name] = round(time.time() - start, 1)
        all_features[name] = (features, [f"{name}_F{i + 1}" for i in range(features.shape[1])])

    # 5-7. Importance, top-18, export, quick check
    print("\n[5-7] Importance, top-18 selection, LAB-GATr export")
    aucs, tables, summary_rows = {}, {}, []
    os.makedirs(out / "features", exist_ok=True)
    for name, (features, names) in all_features.items():
        save_all_features(out / "features" / f"{name}_all_features.npz", meta, y, features, names, split, fold)

        auc = feature_auc(features[tv], y[tv])                     # importance: train/val maps only
        order = np.argsort(-np.nan_to_num(auc, nan=0.0), kind="stable")
        selected = order[:N_SELECT]
        if name == "Handcrafted18":
            selected = np.arange(len(names))                       # keep her 18 in her column order
        aucs[name] = auc
        tables[name] = pd.DataFrame({"feature": np.asarray(names)[order], "ROC_AUC": auc[order],
                                     "rank": np.arange(1, len(order) + 1),
                                     "selected_for_LABGATR": np.isin(order, selected)})

        # Min-max [0, 1] fitted on the train/val maps, then export in Joanne's format
        scale = minmax_fit(features[tv][:, selected])
        top = minmax_apply(features[:, selected], scale)
        folder = out / "LABGATR_INPUT" / f"{name}_top{len(selected)}"
        export_labgatr_maps(folder, meta, y, top, [names[i] for i in selected])

        # Quick check on the test maps (logistic regression; LAB-GATr is the real model)
        probe_sel = binary_metrics(y[test], linear_probe(top[tv], y[tv], top[test], seed=SEED)) if test.any() else {}
        probe_all = (binary_metrics(y[test], linear_probe(features[tv], y[tv], features[test], seed=SEED))
                     if test.any() else {})
        summary_rows.append({
            "extractor": name, "n_features_total": len(names),
            f"n_features_AUC>{AUC_THRESHOLD}": int((auc > AUC_THRESHOLD).sum()),
            "best_feature_AUC": float(np.nanmax(auc)), f"mean_AUC_top{N_SELECT}": float(np.nanmean(auc[selected])),
            "test_AUROC_top18": probe_sel.get("AUROC"), "test_AUPRC_top18": probe_sel.get("AUPRC"),
            "test_AUROC_all": probe_all.get("AUROC"), "test_AUPRC_all": probe_all.get("AUPRC"),
            "fit_time_s": fit_times[name], "LABGATR_folder": str(folder)})
        print(f"  {name}: {len(names)} features, {summary_rows[-1][f'n_features_AUC>{AUC_THRESHOLD}']} with AUC > "
              f"{AUC_THRESHOLD}, best {summary_rows[-1]['best_feature_AUC']:.3f} -> {folder.name}")

    summary = pd.DataFrame(summary_rows)
    save_importance_excel(out / "feature_importance.xlsx", tables, summary)
    plot_importance_curves(aucs, out / "feature_importance.png", k_mark=N_SELECT,
                           title="Feature importance (ROC AUC per feature, train/validation maps)")
    with open(out / "run_summary.json", "w") as f:
        json.dump({"data_path": DATA_PATH, "split_file": SPLIT_FILE, "preprocessing": report,
                   "n_points": len(y), "n_std": int(y.sum()), "summary": summary_rows}, f, indent=2, default=str)

    print("\nSummary:")
    print(summary.drop(columns=["LABGATR_folder"]).round(3).to_string(index=False))
    print(f"\nDone. Everything is in {out}")


if __name__ == "__main__":
    main()
