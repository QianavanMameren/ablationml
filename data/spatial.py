"""Spatial neighbourhoods of EGM points (used by the SpatialCNN)."""

import numpy as np
from scipy.spatial import cKDTree

POSITION_COLUMNS = ["Position_X", "Position_Y", "Position_Z"]


def neighbour_indices(meta, k):
    """For every point, the indices of itself + its k nearest points (by 3D position)
    within the same patient and map, ordered by distance. Shape (n, k + 1).

    Groups with fewer than k + 1 points repeat their farthest available neighbour.
    """
    meta = meta.reset_index(drop=True)
    out = np.zeros((len(meta), k + 1), dtype=np.int64)
    group_cols = [c for c in ("Patient_ID", "Map") if c in meta.columns]
    for _, group in meta.groupby(group_cols, sort=False):
        idx = group.index.to_numpy()
        pos = group[POSITION_COLUMNS].to_numpy(dtype=np.float64)
        n_query = min(k + 1, len(idx))
        _, nn = cKDTree(pos).query(pos, k=n_query)
        nn = np.asarray(nn).reshape(len(idx), n_query)
        if n_query < k + 1:
            nn = np.concatenate([nn, np.repeat(nn[:, -1:], k + 1 - n_query, axis=1)], axis=1)
        out[idx] = idx[nn]
    return out
