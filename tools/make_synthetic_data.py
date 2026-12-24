"""Make synthetic CARTO-like test data (no patient data): one Excel file per map.

Columns: Patient_ID, Map, Point_ID, Label, Position_X, Position_Y, Position_Z, EGM_1 ... EGM_2500
  - Patient_ID  text with leading zeros ("001")
  - Map         "1-LA" (first map) or "1-1-ReLA" (second map of the same patient)
  - 8 patients (001-008), three of them with two maps -> 11 files
  - Point_ID    integer
  - Label       "CFAE1" / "CFAE2" (= STD), "None", or "ablation" (removed by preprocessing)
  - Position    decimal (mm), points on an ellipsoid shaped like a left atrium
  - EGM         2500 samples at 1000 Hz (2.5 s), decimal, |EGM| <= 0.1 mV

Signals:
  - None:     organised activity, a sharp biphasic deflection every ~180-250 ms
  - CFAE:     fractionated, many small deflections at short irregular intervals
  - ablation: low-amplitude, irregular signal with a lot of noise
STD points are clustered in one region of the atrium, as in real maps.

Usage:  python tools/make_synthetic_data.py [output folder]   (default: synthetic_data/)
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

FS = 1000           # Hz
N_SAMPLES = 2500    # 2.5 s
MAX_MV = 0.1        # |EGM| never above this

# (patient, map, number of points, seed). 8 patients; 001, 004 and 007 have a second
# map (redo, 1-1-ReLA) -> 11 files. The first three are the original test files.
MAPS = [
    ("001", "1-LA",     220, 1),
    ("001", "1-1-ReLA", 160, 2),
    ("002", "1-LA",     200, 3),
    ("003", "1-LA",     180, 4),
    ("004", "1-LA",     210, 5),
    ("004", "1-1-ReLA", 150, 6),
    ("005", "1-LA",     190, 7),
    ("006", "1-LA",     230, 8),
    ("007", "1-LA",     170, 9),
    ("007", "1-1-ReLA", 140, 10),
    ("008", "1-LA",     200, 11),
]


def deflection(t, t0, width_ms, amplitude):
    """Biphasic deflection: derivative of a Gaussian, peak value = amplitude."""
    s = width_ms / 1000
    g = -(t - t0) / s * np.exp(-0.5 * ((t - t0) / s) ** 2)
    return amplitude * g / np.exp(-0.5)


def egm_organised(rng, t):
    cycle = rng.uniform(0.18, 0.25)
    x = np.zeros_like(t)
    t0 = rng.uniform(0, cycle)
    while t0 < t[-1]:
        x += deflection(t, t0 + rng.normal(0, 0.005), rng.uniform(2.5, 5), rng.uniform(0.03, 0.09) * rng.choice([-1, 1]))
        t0 += cycle * rng.uniform(0.95, 1.05)
    return x + rng.normal(0, 0.002, t.size)


def egm_cfae(rng, t):
    x = np.zeros_like(t)
    t0 = rng.uniform(0, 0.03)
    while t0 < t[-1]:
        x += deflection(t, t0, rng.uniform(1, 3), rng.uniform(0.008, 0.035) * rng.choice([-1, 1]))
        t0 += rng.uniform(0.015, 0.06)        # short, irregular intervals
    return x + rng.normal(0, 0.003, t.size)


def egm_ablation(rng, t):
    x = rng.normal(0, 0.006, t.size)
    for t0 in rng.uniform(0, t[-1], rng.integers(3, 10)):
        x += deflection(t, t0, rng.uniform(3, 10), rng.uniform(0.005, 0.03))
    return x


def surface_points(rng, n, centre, axes):
    """Random points on an ellipsoid (left-atrium-like shape), in mm."""
    v = rng.normal(size=(n, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    return centre + v * axes + rng.normal(0, 0.5, (n, 3))


def make_map(patient, map_name, n, seed):
    rng = np.random.default_rng(seed)
    anatomy = np.random.default_rng(int(patient))         # same patient -> same atrium shape
    centre = anatomy.uniform([-40, -10, 100], [-20, 10, 140])
    axes = anatomy.uniform([22, 18, 16], [28, 23, 20])
    std_dir = anatomy.normal(size=3)
    std_dir /= np.linalg.norm(std_dir)

    pos = surface_points(rng, n, centre, axes)
    # STD region: points close to one spot on the atrial wall
    dist = np.linalg.norm(pos - (centre + std_dir * axes), axis=1)
    radius = 15 if "Re" not in map_name else 10            # smaller after the first ablation
    p_std = np.where(dist < radius, 0.8, 0.03)
    labels = np.where(rng.random(n) < p_std, rng.choice(["CFAE1", "CFAE2"], n), "None").astype(object)
    labels[rng.random(n) < 0.05] = "ablation"

    t = np.arange(N_SAMPLES) / FS
    egms = np.empty((n, N_SAMPLES))
    for i, label in enumerate(labels):
        make = egm_cfae if label.startswith("CFAE") else egm_ablation if label == "ablation" else egm_organised
        x = make(rng, t)
        peak = np.max(np.abs(x))
        if peak > 0.095:                                   # keep |EGM| <= 0.1 mV
            x *= 0.095 / peak
        egms[i] = x

    table = pd.DataFrame({
        "Patient_ID": patient,
        "Map": map_name,
        "Point_ID": np.sort(rng.choice(np.arange(1, 5 * n), n, replace=False)),
        "Label": labels,
        "Position_X": pos[:, 0].round(2),
        "Position_Y": pos[:, 1].round(2),
        "Position_Z": pos[:, 2].round(2),
    })
    egm_table = pd.DataFrame(egms.round(5), columns=[f"EGM_{i + 1}" for i in range(N_SAMPLES)])
    return pd.concat([table, egm_table], axis=1)


def main():
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "synthetic_data"
    out_dir.mkdir(parents=True, exist_ok=True)
    for patient, map_name, n, seed in MAPS:
        table = make_map(patient, map_name, n, seed)
        path = out_dir / f"Data_Structure_{patient}_{map_name}.xlsx"
        table.to_excel(path, index=False)
        counts = table["Label"].value_counts().to_dict()
        print(f"{path.name}: {len(table)} points {counts}, max |EGM| = {table.filter(like='EGM_').abs().max().max():.4f}")


if __name__ == "__main__":
    main()
