"""Common interface of all feature extractors.

Every model turns preprocessed EGMs into one feature vector per EGM point; those
vectors (with the point positions) are the input of LAB-GATr.

    extractor.fit(egm, y, meta, val)   # train on the training folds (no-op if frozen)
    features = extractor.transform(egm, meta)   # (n_points, feature_dim)

egm  : (n_points, 512) preprocessed EGMs
y    : (n_points,) 1 = STD (CFAE), 0 = NO-STD
meta : DataFrame with Patient_ID, Map, Point_ID, Label, Position_X/Y/Z (same row order)
"""


class FeatureExtractor:
    name = "FeatureExtractor"
    trainable = False   # True: uses labels in fit(), so features must be made per fold

    def fit(self, egm, y, meta, val=None):
        """val = (egm_val, y_val, meta_val): validation fold for early stopping (optional)."""
        return self

    def transform(self, egm, meta):
        raise NotImplementedError
