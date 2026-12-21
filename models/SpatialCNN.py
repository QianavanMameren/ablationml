"""Spatial CNN: like the single-point CNN, but the input of a point is its own EGM
plus the EGMs of its k nearest neighbours (same patient and map), stacked as
channels and ordered by distance. The feature vector therefore also describes the
electrical activity around the point."""

import numpy as np

from data.spatial import neighbour_indices
from models.SinglePointCNN import SinglePointCNN


class SpatialCNN(SinglePointCNN):
    name = "SpatialCNN"
    trainable = True

    def __init__(self, k_neighbours=6, **kwargs):
        super().__init__(**kwargs)
        self.k_neighbours = k_neighbours

    def _inputs(self, egm, meta):
        egm = np.asarray(egm, dtype=np.float32) / self.scale
        idx = neighbour_indices(meta, self.k_neighbours)   # (n, k + 1), only within this set of points
        return egm[idx]                                     # (n, k + 1, 512)
