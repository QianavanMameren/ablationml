import numpy as np
import torch
from momentfm import MOMENTPipeline

from models.base import FeatureExtractor


class MomentModel(FeatureExtractor):
    """Frozen MOMENT: extracts feature vectors from EGM signals with the pretrained
    MOMENT time-series foundation model (https://github.com/moment-timeseries-foundation-model/moment).
    The weights are not changed (no fine-tuning, labels are not used).

    MOMENT takes fixed-length inputs of 512 samples. Each EGM signal (one row of
    the input) is split into consecutive 512-sample windows; the last, shorter
    window is zero-padded and masked out via `input_mask`. Every window is
    embedded separately and the window embeddings are averaged, giving one
    `d_model`-dimensional vector per EGM (1024 for MOMENT-1-large).
    """

    SEQ_LEN = 512  # fixed input length of MOMENT
    name = "MomentFrozen"
    trainable = False

    def __init__(self, model_name="AutonLab/MOMENT-1-large", batch_size=32, device=None):
        # Initialise model parameters
        self.model_name = model_name
        self.batch_size = batch_size
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = self._load_pretrained()

    def _load_pretrained(self):
        # Load pretrained MOMENT in embedding mode (all weights frozen)
        model = MOMENTPipeline.from_pretrained(
            self.model_name,
            model_kwargs={"task_name": "embedding"},
        )
        model.init()
        return model.to(self.device).eval()

    def _windows(self, egm):
        """Split (n_signals, n_samples) into 512-sample windows.

        Returns windows (n_signals * n_windows, 512), masks of the same shape
        (1 = real data, 0 = padding/missing) and n_windows.
        """
        n_signals, n_samples = egm.shape
        n_windows = int(np.ceil(n_samples / self.SEQ_LEN))
        padded_len = n_windows * self.SEQ_LEN

        data = np.zeros((n_signals, padded_len), dtype=np.float32)
        mask = np.zeros((n_signals, padded_len), dtype=np.float32)
        data[:, :n_samples] = egm
        mask[:, :n_samples] = 1.0

        # Treat missing values as padding
        nan = np.isnan(data)
        data[nan] = 0.0
        mask[nan] = 0.0

        data = data.reshape(n_signals * n_windows, self.SEQ_LEN)
        mask = mask.reshape(n_signals * n_windows, self.SEQ_LEN)
        return data, mask, n_windows

    def simulate(self, egm):
        """One feature vector for the whole file: mean over all EGMs, shape (d_model,)."""
        return self.transform(egm).mean(axis=0)

    @torch.no_grad()
    def transform(self, egm, meta=None):
        """egm: array (n_egms, n_samples) of preprocessed EGMs (NaN = missing).
        With the preprocessing pipeline n_samples is 512, i.e. exactly one window per EGM.
        Returns one feature vector per EGM, shape (n_egms, d_model)."""
        self.model.eval()
        # Initialise input variables
        egm = np.asarray(egm, dtype=np.float32)
        n_signals = egm.shape[0]
        n_missing = int(np.isnan(egm).sum())
        print(f"EGM: {egm.shape}, {n_missing} missing values ({100 * n_missing / egm.size:.2f}%), "
              f"device: {self.device}")

        data, mask, n_windows = self._windows(egm)

        # Embed all windows in batches
        embeddings = []
        n_total = data.shape[0]
        for start in range(0, n_total, self.batch_size):
            x = torch.from_numpy(data[start:start + self.batch_size]).unsqueeze(1).to(self.device)  # (B, 1, 512)
            m = torch.from_numpy(mask[start:start + self.batch_size]).to(self.device)               # (B, 512)
            out = self.model(x_enc=x, input_mask=m)
            embeddings.append(out.embeddings.float().cpu().numpy())
            print(f"\rEmbedded {min(start + self.batch_size, n_total)}/{n_total} windows", end="")
        print()

        embeddings = np.concatenate(embeddings, axis=0)                 # (n_signals * n_windows, d_model)
        embeddings = embeddings.reshape(n_signals, n_windows, -1)

        # Average window embeddings, weighted by the number of patches MOMENT actually
        # used per window (a patch of 8 samples is ignored if any sample is missing).
        # Windows without any valid patch give NaN embeddings and get weight 0.
        patch_len = 8
        patch_valid = mask.reshape(n_signals, n_windows, self.SEQ_LEN // patch_len, patch_len).all(axis=3)
        weights = patch_valid.sum(axis=2, keepdims=True).astype(np.float32)   # (n_signals, n_windows, 1)
        embeddings = np.where(weights > 0, embeddings, 0.0)
        signal_features = (embeddings * weights).sum(axis=1) / np.maximum(weights.sum(axis=1), 1.0)

        # Keep per-EGM vectors for later use, shape (n_signals, d_model)
        self.signal_features = signal_features
        return signal_features
