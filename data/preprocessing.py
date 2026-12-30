"""Loading and preprocessing of raw bipolar EGMs.

Pipeline (step 1 of the project), the same as van Dasselaar's code (03_EXTRACT_FEATURES):
    1. Remove ablation points        (Label contains "ablation")
    2. Remove non-STD points closer than 2 mm to an STD point of the same map
    3. Band-pass filter 20-250 Hz    (4th-order Butterworth, zero-phase)
    4. Notch filter 50 Hz            (power-line interference, zero-phase)
    5. Amplitude check               (filtered EGM with |V| > 6 removed; in her code VAV becomes NaN)
    6. Resample to 512 steps         (input length of MOMENT); full-length filtered signals kept too

With Joanne's cohort as master point list (data/cohort.py) use remove_points=False: steps
1, 2 and 5 were already done by her, so only filtering (3-4) and resampling (6) are applied
and every input EGM comes out, in the same order.

All columns that are not EGM samples (EGM_1 ... EGM_n) are kept as metadata with their
original names (Patient_ID, Map, Point_ID, Label, positions, orientations and any other
CARTO column). They are not used as EGM input; they are carried along so every EGM can
be traced back, and positions/orientations go to LAB-GATr. EGMs may have a different number of samples per
patient: each EGM is processed at its own length (empty trailing cells are ignored).
"""

import io
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal


# Always kept as text: Patient_ID keeps its leading zeros ("001"), Label keeps "None"
TEXT_COLUMNS = {"Patient_ID", "Map", "Label"}


def _read_csv(source):
    """Read a CSV with metadata as text (no "None" -> empty, no "001" -> 1); EGM_ columns as numbers."""
    columns = pd.read_csv(source, nrows=0).columns
    if hasattr(source, "seek"):
        source.seek(0)
    egm_cols = [c for c in columns if str(c).startswith("EGM_")]
    return pd.read_csv(source, dtype={c: str for c in columns if c not in egm_cols},
                       keep_default_na=False, na_values={c: ["", "NaN", "nan"] for c in egm_cols},
                       low_memory=False)


def _restore_numbers(df):
    """Metadata columns that only hold numbers (Point_ID, positions, ...) become numeric
    again; TEXT_COLUMNS and columns with any text stay text. EGM_ columns are converted
    in EGMPreprocessor."""
    for col in df.columns:
        if col in TEXT_COLUMNS or str(col).startswith("EGM_"):
            continue
        values = df[col].astype(str).str.strip()
        numbers = pd.to_numeric(values.replace("", np.nan), errors="coerce")
        if numbers.notna().sum() == (values != "").sum():
            df[col] = numbers
    return df


def load_raw_data(path):
    """Read the raw data directly from its location (e.g. the external hard drive).

    path can be one .csv/.xlsx file, or a folder with one file per map (like Joanne's
    EXCEL_RAW folder with Data_Structure_<patient>_<map>.csv). Some synthetic Excel files
    store every row as one comma-separated text cell in column A; that case is detected.
    Metadata is read as text first (so "001" and "None" stay as written), then columns
    that only hold numbers are made numeric again.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - is the external hard drive connected?")

    if path.is_dir():
        files = sorted(p for p in path.iterdir() if p.suffix.lower() in (".csv", ".xlsx"))
        print(f"  reading {len(files)} files from {path}")
        return pd.concat([load_raw_data(p) for p in files], ignore_index=True)

    if path.suffix.lower() == ".csv":
        return _restore_numbers(_read_csv(path))

    df = pd.read_excel(path, sheet_name=0, header=None, dtype=str, keep_default_na=False, engine="openpyxl")
    if df.shape[1] == 1 and "," in str(df.iloc[0, 0]):
        # Whole row is one comma-separated string: parse it as CSV
        text = "\n".join(v for v in df.iloc[:, 0].astype(str) if v.strip())
        return _restore_numbers(_read_csv(io.StringIO(text)))

    # Normal Excel layout: first row is the header
    df.columns = df.iloc[0]
    return _restore_numbers(df.iloc[1:].reset_index(drop=True))


@dataclass
class PreprocessedData:
    egm: np.ndarray       # (n_egms, n_steps) preprocessed signals, float32
    meta: pd.DataFrame    # metadata per EGM (same row order as egm)
    report: dict          # how many EGMs each step removed
    egm_full: list = None # filtered EGMs at full length and original fs (before resampling)


class EGMPreprocessor:

    def __init__(self, fs=1000.0, remove_ablation=True, max_amplitude_mv=6.0, amplitude_measure="peak",
                 std_exclusion_radius_mm=2.0,
                 bandpass_hz=(20.0, 250.0), bandpass_order=4,
                 notch_hz=50.0, notch_q=30.0, n_steps=512, remove_points=True, keep_full=True):
        # remove_points=False: master-list mode (Joanne's cohort, data/cohort.py). Her list already
        # removed ablation points, non-STD points within 2 mm of STD and EGMs above 6 mV, so here
        # NO point is removed: only filtering and resampling, output 1:1 in the input order. An EGM
        # that cannot be filtered then raises an error instead of being dropped silently.
        self.remove_points = remove_points
        # keep_full=False: do not keep the full-length filtered EGMs (saves memory on the full cohort)
        self.keep_full = keep_full
        self.fs = fs                              # sampling frequency of the raw EGMs (Hz)
        self.remove_ablation = remove_ablation
        self.max_amplitude_mv = max_amplitude_mv  # EGMs above this voltage are removed (artefacts)
        self.amplitude_measure = amplitude_measure  # "peak" (max |V|, as Joanne) or "peak_to_peak"
        # Non-STD points closer than this to an STD point are removed (as Joanne); None = off
        self.std_exclusion_radius_mm = std_exclusion_radius_mm
        self.bandpass_hz = bandpass_hz
        self.bandpass_order = bandpass_order
        self.notch_hz = notch_hz
        self.notch_q = notch_q
        self.n_steps = n_steps                    # output length (MOMENT needs 512)

        # Design the filters once (same (b, a) form and settings as Joanne's 03_EXTRACT_FEATURES)
        self._band_b, self._band_a = signal.butter(bandpass_order, bandpass_hz, btype="bandpass", fs=fs)
        self._notch_b, self._notch_a = signal.iirnotch(notch_hz, notch_q, fs=fs)

    @staticmethod
    def _split(df):
        """Split a raw table into metadata and a list of EGMs of variable length."""
        egm_cols = [c for c in df.columns if str(c).startswith("EGM_")]
        # All other CARTO columns are kept as metadata (in their original order and names)
        meta = df[[c for c in df.columns if c not in egm_cols]].reset_index(drop=True)
        values = df[egm_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        egms = []
        for row in values:
            valid = np.where(~np.isnan(row))[0]
            sig = row[:valid[-1] + 1] if len(valid) else row[:0]
            # Fill missing samples inside the signal by linear interpolation
            nan = np.isnan(sig)
            if nan.any() and (~nan).sum() >= 2:
                sig = sig.copy()
                sig[nan] = np.interp(np.where(nan)[0], np.where(~nan)[0], sig[~nan])
            egms.append(sig)
        return meta, egms

    def _filter(self, sig):
        sig = signal.filtfilt(self._band_b, self._band_a, sig)
        sig = signal.filtfilt(self._notch_b, self._notch_a, sig)
        return sig

    def transform(self, df):
        meta, egms = self._split(df)
        report = {"input": len(egms)}
        keep = np.ones(len(egms), dtype=bool)

        # 1. Remove ablation points
        if self.remove_points and self.remove_ablation and "Label" in meta:
            is_ablation = meta["Label"].astype(str).str.lower().str.contains("ablation").to_numpy()
            keep &= ~is_ablation
            report["removed_ablation"] = int(is_ablation.sum())

        # 2. Remove non-STD points near an STD point (possibly unlabelled STD -> false negatives)
        if self.remove_points and self.std_exclusion_radius_mm:
            near = self._near_std(meta, keep)
            report["removed_near_std"] = int(near.sum())
            keep &= ~near

        # Signals too short to filter are unusable
        min_len = 3 * (2 * self.bandpass_order + 1) * 2  # filtfilt padding requirement
        too_short = np.array([len(s) <= min_len for s in egms], dtype=bool)
        if not self.remove_points and too_short.any():
            raise ValueError(f"{int(too_short.sum())} EGMs are too short to filter (master-list mode "
                             f"removes no points)")
        report["removed_too_short"] = int((too_short & keep).sum())
        keep &= ~too_short

        # 3-4. Filter
        filtered = {i: self._filter(egms[i]) for i in np.where(keep)[0]}

        # 5. Amplitude check on the filtered signal (voltage above max -> artefact / ventricular)
        if self.remove_points:
            for i, sig in filtered.items():
                amplitude = np.ptp(sig) if self.amplitude_measure == "peak_to_peak" else np.max(np.abs(sig))
                if amplitude > self.max_amplitude_mv:
                    keep[i] = False
            report["removed_amplitude"] = int(len(filtered) - keep.sum())

        # 6. Resample to n_steps; keep the full-length filtered signal as well (if keep_full)
        idx = np.where(keep)[0]
        out = np.empty((len(idx), self.n_steps), dtype=np.float32)
        full = [] if self.keep_full else None
        for k, i in enumerate(idx):
            if self.keep_full:
                full.append(filtered[i].astype(np.float32))
            # Already the requested length (e.g. 2500 for CNN_2500): keep the filtered EGM as it is
            out[k] = (filtered[i] if len(filtered[i]) == self.n_steps
                      else signal.resample(filtered[i], self.n_steps))

        report["output"] = len(idx)
        return PreprocessedData(egm=out, meta=meta.iloc[idx].reset_index(drop=True), report=report,
                                egm_full=full)

    def _near_std(self, meta, keep):
        """Kept non-STD points within std_exclusion_radius_mm of a kept STD point of the same map."""
        from scipy.spatial import cKDTree
        from data.labels import make_std_labels

        y = make_std_labels(meta)
        pos = meta[["Position_X", "Position_Y", "Position_Z"]].to_numpy(dtype=np.float64)
        near = np.zeros(len(meta), dtype=bool)
        group_cols = [c for c in ("Patient_ID", "Map") if c in meta.columns]
        for _, group in meta[keep].groupby(group_cols, sort=False):
            idx = group.index.to_numpy()
            std_idx, other_idx = idx[y[idx] == 1], idx[y[idx] == 0]
            if len(std_idx) == 0 or len(other_idx) == 0:
                continue
            dist, _ = cKDTree(pos[std_idx]).query(pos[other_idx], k=1)
            near[other_idx[dist < self.std_exclusion_radius_mm]] = True    # strict <, as Joanne
        return near
