import numpy as np

from data.cohort import HANDCRAFTED_FEATURES
from models.base import FeatureExtractor


class Handcrafted(FeatureExtractor):
    """Baseline: Joanne van Dasselaar's 18 handcrafted EGM features, as she computed them.

    Nothing is learned or computed here: the values are taken from her LAB-GATr input
    without normalisation (EXCEL_LABGATR_NN, loaded with data/cohort.load_cohort) and looked
    up per point on (Patient_ID, Map, Point_ID). The EGMs are not used.

    This baseline goes through exactly the same split (B), per-fold min-max and LAB-GATr
    run as the learned models, so a difference in results comes from the features and not
    from the split or the normalisation. Her NN files were min-max normalised on all 135
    maps; re-normalising per fold on the training patients is a linear rescaling per
    feature, so no information is lost or added.

    These features are never input of the learned models (MOMENT, CNN).
    """

    name = "Handcrafted"
    trainable = False
    feature_names = HANDCRAFTED_FEATURES
    KEYS = ["Patient_ID", "Map", "Point_ID"]

    def __init__(self, cohort):
        """cohort: the master point list from data/cohort.load_cohort (has the 18 features)."""
        values = cohort[self.KEYS + HANDCRAFTED_FEATURES].copy()
        values["Point_ID"] = values["Point_ID"].astype(int)
        if values.duplicated(self.KEYS).any():
            raise ValueError("Duplicate (Patient_ID, Map, Point_ID) in the cohort")
        self.values = values.set_index(self.KEYS)

    def transform(self, egm=None, meta=None):
        """Returns the 18 features of the points in meta (same row order), (n_points, 18)."""
        keys = meta[self.KEYS].copy()
        keys["Point_ID"] = keys["Point_ID"].astype(int)
        index = keys.set_index(self.KEYS).index
        missing = ~index.isin(self.values.index)
        if missing.any():
            raise ValueError(f"{int(missing.sum())} points have no handcrafted features in the cohort")
        features = self.values.loc[index].to_numpy(dtype=float)
        if not np.isfinite(features).all():
            raise ValueError("Non-finite handcrafted feature values")
        return features
