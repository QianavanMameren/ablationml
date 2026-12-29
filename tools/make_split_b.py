"""Make split B once and save it as a CSV (then set SPLIT_FILE in main.py to it).

Split B (decision 29-12-2026), on Joanne van Dasselaar's LAB-GATr cohort:
  - test:     exactly her 20 test maps (the files in her EXCEL_MODEL_OUTPUT folder)
  - excluded: the other maps of those 6 test patients that were in her training data
  - trainval: the remaining maps in 5 folds, stratified on the STD count per map and
              grouped by patient (StratifiedGroupKFold, random_state=42)

Usage:  python tools/make_split_b.py [cohort folder] [output csv]
  cohort folder: her EXCEL_STUDY_COHORT folder (with EXCEL_LABGATR_NN and EXCEL_MODEL_OUTPUT)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # run from anywhere

from data.cohort import load_cohort, map_key
from data.splits import check_patient_groups, split_b

COHORT_DIR = Path(r"D:\M3-stages\Bestanden Joanne (september 2024- september 2025)\Patiënten\EXCEL_STUDY_COHORT")
OUTPUT = Path(r"D:\M2-stages\Bestanden Qiana\split_B.csv")


def main():
    cohort_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else COHORT_DIR
    output = Path(sys.argv[2]) if len(sys.argv) > 2 else OUTPUT

    cohort = load_cohort(cohort_dir / "EXCEL_LABGATR_NN")
    test_maps = {map_key(p.name) for p in (cohort_dir / "EXCEL_MODEL_OUTPUT").glob("df_*.csv")}
    print(f"  {len(test_maps)} test maps from EXCEL_MODEL_OUTPUT")

    maps = split_b(cohort, test_maps)
    check_patient_groups(maps)
    maps.to_csv(output, index=False)

    print(f"\nSplit B saved to {output}\n")
    summary = maps.groupby(["Split", "Fold"]).agg(maps=("Map", "size"), patients=("Patient_ID", "nunique"),
                                                  points=("N_points", "sum"), std=("N_STD", "sum"))
    summary["std_%"] = (100 * summary["std"] / summary["points"]).round(1)
    print(summary.to_string())
    print("\nExcluded (sibling) maps:", maps.loc[maps.Split == "excluded", ["Patient_ID", "Map_file"]].values.tolist())


if __name__ == "__main__":
    main()
