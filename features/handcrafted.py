"""The 18 handcrafted features of van Dasselaar, computed with her own code
(features/Feature_Definitions.py) on the filtered full-length EGMs (2.5 s, 1000 Hz).

Computing them takes ~5 s per EGM, so they are computed in parallel and cached per map:
an interrupted run continues where it stopped.
"""

import hashlib
import os
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

FEATURE_NAMES = ['SampENTR', 'ShannonENTR', 'DF', 'OI', 'RR', 'DET', 'L', 'ENTR', 'LAM', 'TT',
                 'ENTR_vert', 'CL_mean', 'CL_std', 'WSI_mean', 'ACI', 'SCI', 'ICL', 'VAV']


def _compute_one(egm):
    from features import Feature_Definitions as FD      # imported inside: works in worker processes
    try:
        return FD.Compute_Features(pd.Series(np.asarray(egm, dtype=np.float64)))
    except Exception:
        return (np.nan,) * len(FEATURE_NAMES)            # e.g. flat signal -> point is dropped


def compute_handcrafted(egm_full, meta, cache_dir, n_jobs=-1):
    """Return (n_points, 18) handcrafted features, NaN where a feature cannot be computed
    (Joanne drops those points; VAV is NaN when the filtered EGM exceeds 6)."""
    meta = meta.reset_index(drop=True)
    out = np.full((len(meta), len(FEATURE_NAMES)), np.nan)
    os.makedirs(cache_dir, exist_ok=True)

    groups = meta.groupby(["Patient_ID", "Map"], sort=False).indices
    for n, ((patient, map_name), idx) in enumerate(groups.items(), 1):
        # Cache key: the EGMs themselves, so changed preprocessing never reuses stale values
        h = hashlib.md5(b"".join(np.asarray(egm_full[i], dtype=np.float32).tobytes() for i in idx)).hexdigest()[:12]
        path = Path(cache_dir) / f"handcrafted_{patient}_{map_name}_{h}.npy"
        if path.exists():
            out[idx] = np.load(path)
            print(f"  map {n}/{len(groups)} ({patient}, {map_name}): cached")
            continue
        print(f"  map {n}/{len(groups)} ({patient}, {map_name}): {len(idx)} EGMs ...", flush=True)
        values = Parallel(n_jobs=n_jobs)(delayed(_compute_one)(egm_full[i]) for i in idx)
        out[idx] = np.asarray(values, dtype=np.float64)
        np.save(path, out[idx])
    return out
