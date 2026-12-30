"""Single-point CNN: a 1D CNN trained on one EGM at a time to classify STD vs NO-STD.
After training, the classification layer is dropped and the layer before it
(`embedding_dim` values) is used as the feature vector of the EGM."""

import numpy as np
import torch
from torch import nn

from models.base import FeatureExtractor
from models.training import predict_batches, train_binary


class EGMCNN(nn.Module):
    """1D CNN: 4 conv blocks -> global average pooling -> embedding -> 1 logit."""

    def __init__(self, in_channels=1, embedding_dim=128, channels=(32, 64, 128, 128), dropout=0.3):
        super().__init__()
        layers, c_in = [], in_channels
        for c_out in channels:
            layers += [nn.Conv1d(c_in, c_out, kernel_size=7, padding=3), nn.BatchNorm1d(c_out),
                       nn.ReLU(), nn.MaxPool1d(2)]
            c_in = c_out
        self.features = nn.Sequential(*layers, nn.AdaptiveAvgPool1d(1), nn.Flatten())
        self.embedding = nn.Sequential(nn.Linear(c_in, embedding_dim), nn.ReLU())
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(embedding_dim, 1))

    def embed(self, x):           # x: (B, channels, samples), any length
        return self.embedding(self.features(x))

    def forward(self, x):         # -> (B,) logits
        return self.head(self.embed(x)).squeeze(-1)


class SinglePointCNN(FeatureExtractor):
    name = "SinglePointCNN"
    trainable = True

    def __init__(self, embedding_dim=128, epochs=30, batch_size=64, lr=1e-3, device=None, seed=0):
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")   # GPU on Kubeflow
        self.embedding_dim = embedding_dim
        self.train_kwargs = dict(epochs=epochs, batch_size=batch_size, lr=lr, device=device, seed=seed)
        self.device = device
        self.seed = seed

    def _inputs(self, egm, meta):
        return (np.asarray(egm, dtype=np.float32) / self.scale)[:, None, :]    # (n, 1, samples)

    def fit(self, egm, y, meta, val=None):
        torch.manual_seed(self.seed)
        # One global scale from the training data (as Cedric, Model B): the 99th percentile of
        # |EGM| over all training samples. Keeps amplitude differences between EGMs; no clipping.
        self.scale = float(np.percentile(np.abs(egm), 99)) or 1.0
        x = self._inputs(egm, meta)
        x_val, y_val = (self._inputs(val[0], val[2]), np.asarray(val[1])) if val is not None else (None, None)
        self.net = EGMCNN(in_channels=x.shape[1], embedding_dim=self.embedding_dim)
        train_binary(self.net, x, np.asarray(y), x_val=x_val, y_val=y_val, **self.train_kwargs)
        return self

    def transform(self, egm, meta):
        return predict_batches(self.net.embed, self._inputs(egm, meta), device=self.device)
