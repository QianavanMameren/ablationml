"""Joanne van Dasselaar's LAB-GATr cohort as the master point list.

Her LAB-GATr input without normalisation (EXCEL_LABGATR_NN, one CSV per map,
df_<patient>_<map>.csv) defines for EVERY model:
  - which maps (135) and which points (145,474) are used. She already removed ablation
    points, non-STD points within 2 mm of an STD point, EGMs above 6 mV and points whose
    handcrafted features could not be computed (non-finite);
  - the label (0/1), the positions and the orientations (surface normals) that LAB-GATr
    receives. The raw files have slightly different positions and no orientations, so
    these are taken from her files: LAB-GATr then sees the same atrium for every model;
  - her 18 handcrafted features. These are ONLY used for the separate handcrafted
    baseline run (models/Handcrafted.py), never as input of the learned models.

The EGMs themselves come from the raw files (EXCEL_RAW/Data_Structure_<patient>_<map>.csv).
Points are matched on (Patient_ID, Map, Point_ID); the labels of both sources are checked.
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd

from data.labels import make_std_labels
from data.preprocessing import load_raw_data

HANDCRAFTED_FEATURES = ["SampENTR", "ShannonENTR", "DF", "OI", "RR", "DET", "L", "ENTR", "LAM", "TT",
                        "ENTR_vert", "CL_mean", "CL_std", "WSI_mean", "ACI", "SCI", "ICL", "VAV"]
POSITIONS = ["Position_X", "Position_Y", "Position_Z"]
ORIENTATIONS = ["Orientation_X", "Orientation_Y", "Orientation_Z"]


def map_key(file_name):
    """(patient, map) from a file name: df_001_1-1-ReLA.csv, df_001_1-1-ReLA_normalized.csv or
    Data_Structure_001_1-1-ReLA.csv -> ("001", "1-1-ReLA"). This map name (without the " af"
    that the Map column sometimes has) is the one used in all of her file names."""
    m = re.match(r"(?:df|Data_Structure)_(\d+)_(.+?)(?:_normalized)?\.(?:csv|xlsx)$", file_name)
    if not m:
        raise ValueError(f"Unexpected file name: {file_name}")
    return m.group(1), m.group(2)


def load_cohort(nn_dir):
    """Read all df_<patient>_<map>.csv files of her LAB-GATr input (EXCEL_LABGATR_NN).

    Returns one row per point with:
        Patient_ID   text with leading zeros, as in the file name ("001")
        Map          the Map column as in the data ("1-1-ReLA af")
        Map_file     the map name as in the file names ("1-1-ReLA"), used to find the raw
                     file and to name the LAB-GATr CSVs exactly like hers
        Point_ID, Label (0/1), Position_X/Y/Z, Orientation_X/Y/Z, her 18 features
    """
    files = sorted(Path(nn_dir).glob("df_*.csv"))
    if not files:
        raise FileNotFoundError(f"No df_*.csv files in {nn_dir} - is the external hard drive connected?")
    parts = []
    for path in files:
        patient, map_file = map_key(path.name)
        df = pd.read_csv(path)
        missing = [c for c in ["Map", "Point_ID", "Label"] + POSITIONS + ORIENTATIONS + HANDCRAFTED_FEATURES
                   if c not in df.columns]
        if missing:
            raise ValueError(f"{path.name}: missing columns {missing}")
        if df["Point_ID"].duplicated().any():
            raise ValueError(f"{path.name}: duplicate Point_IDs")
        df["Patient_ID"] = patient
        df["Map_file"] = map_file
        parts.append(df)
    cohort = pd.concat(parts, ignore_index=True)
    cohort["Map"] = cohort["Map"].astype(str)
    cohort["Label"] = cohort["Label"].astype(int)
    columns = ["Patient_ID", "Map", "Map_file", "Point_ID", "Label"] + POSITIONS + ORIENTATIONS + HANDCRAFTED_FEATURES
    print(f"  cohort: {len(files)} maps, {cohort['Patient_ID'].nunique()} patients, {len(cohort)} points, "
          f"{int(cohort['Label'].sum())} STD")
    return cohort[columns]


def iter_raw_maps(cohort, raw_dir):
    """Per map: the cohort rows of that map and the matching raw rows (same order), so the
    EGMs can be preprocessed one map at a time (all raw EGMs together would not fit in memory).

    Yields (rows, raw): rows = the cohort rows of the map (original index kept), raw = the raw
    rows of exactly those points in the same order (metadata + EGM_1 ... EGM_n).
    Raises an error if a point is missing in the raw file or the labels do not agree.
    """
    raw_dir = Path(raw_dir)
    for (patient, map_file), rows in cohort.groupby(["Patient_ID", "Map_file"], sort=True):
        path = raw_dir / f"Data_Structure_{patient}_{map_file}.csv"
        if not path.exists():
            raise FileNotFoundError(f"Raw file for {patient} {map_file} not found: {path}")
        raw = load_raw_data(path).copy()      # copy = one compact table (faster selection below)
        if raw["Point_ID"].duplicated().any():
            raise ValueError(f"{path.name}: duplicate Point_IDs")
        columns = raw.columns                 # original column order (Point_ID back in its place)
        raw = raw.set_index("Point_ID")

        missing = ~rows["Point_ID"].isin(raw.index)
        if missing.any():
            raise ValueError(f"{path.name}: {int(missing.sum())} cohort points not in the raw file")
        raw = raw.loc[rows["Point_ID"].to_numpy()].reset_index()[columns]

        if not (raw["Map"].astype(str).to_numpy() == rows["Map"].to_numpy()).all():
            raise ValueError(f"{path.name}: Map column differs from the cohort ({raw['Map'].iloc[0]!r})")
        raw_label = make_std_labels(raw)
        if not np.array_equal(raw_label, rows["Label"].to_numpy()):
            n = int((raw_label != rows["Label"].to_numpy()).sum())
            raise ValueError(f"{path.name}: {n} labels differ between the raw file and the cohort")
        yield rows, raw
