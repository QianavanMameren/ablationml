"""Merge all per-map CSVs in EXCEL_RAW into one file, directly on the D: drive.

Reads the CSVs line by line from D: and writes line by line to D:, so no patient
data is stored on the laptop and the 4 GB never has to fit in memory.

Usage:
    python tools/merge_excel_raw.py            # one combined CSV (fast, opens in Excel)
    python tools/merge_excel_raw.py --xlsx     # real .xlsx (needs: pip install xlsxwriter; slow)
"""
import argparse
import csv
from pathlib import Path

SRC_DIR = Path(r"D:\M2-stages\Bestanden Qiana\EXCEL_RAW")
DST_DIR = Path(r"D:\M2-stages\Bestanden Qiana\2112_EXCEL_ONE_TOTAL_RAW_FILE")

EXCEL_MAX_ROWS = 1_048_576
EXCEL_MAX_COLS = 16_384


def source_files():
    files = sorted(SRC_DIR.glob("*.csv"))
    if not files:
        raise SystemExit(f"No CSV files found in {SRC_DIR}")
    return files


def merge_to_csv(files, out_path):
    header = None
    n_rows = 0
    with open(out_path, "w", newline="", encoding="utf-8") as fout:
        for i, path in enumerate(files, 1):
            with open(path, "r", newline="", encoding="utf-8") as fin:
                first = fin.readline()
                if header is None:
                    header = first
                    fout.write(header)
                elif first != header:
                    raise SystemExit(f"Header of {path.name} differs from the first file; stopping.")
                for line in fin:
                    fout.write(line)
                    n_rows += 1
            print(f"[{i}/{len(files)}] {path.name}  (total rows so far: {n_rows})")
    return n_rows


def merge_to_xlsx(files, out_path):
    import xlsxwriter

    wb = xlsxwriter.Workbook(str(out_path), {"constant_memory": True, "strings_to_numbers": True})
    ws = wb.add_worksheet("ALL_RAW")
    header = None
    row_idx = 0
    for i, path in enumerate(files, 1):
        with open(path, "r", newline="", encoding="utf-8") as fin:
            reader = csv.reader(fin)
            first = next(reader)
            if header is None:
                header = first
                if len(header) > EXCEL_MAX_COLS:
                    raise SystemExit(f"{len(header)} columns exceeds Excel's limit of {EXCEL_MAX_COLS}.")
                ws.write_row(row_idx, 0, header)
                row_idx += 1
            elif first != header:
                raise SystemExit(f"Header of {path.name} differs from the first file; stopping.")
            for row in reader:
                if row_idx >= EXCEL_MAX_ROWS:
                    raise SystemExit(f"Excel row limit ({EXCEL_MAX_ROWS}) reached in {path.name}.")
                ws.write_row(row_idx, 0, row)
                row_idx += 1
        print(f"[{i}/{len(files)}] {path.name}  (total rows so far: {row_idx - 1})")
    print("Closing workbook (this step can take a long time)...")
    wb.close()
    return row_idx - 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--xlsx", action="store_true", help="write .xlsx instead of .csv")
    args = parser.parse_args()

    DST_DIR.mkdir(parents=True, exist_ok=True)
    files = source_files()
    print(f"Found {len(files)} CSV files in {SRC_DIR}")

    if args.xlsx:
        out_path = DST_DIR / "ALL_PATIENTS_RAW.xlsx"
        n = merge_to_xlsx(files, out_path)
    else:
        out_path = DST_DIR / "ALL_PATIENTS_RAW.csv"
        n = merge_to_csv(files, out_path)

    print(f"Done: {n} data rows written to {out_path}")


if __name__ == "__main__":
    main()
