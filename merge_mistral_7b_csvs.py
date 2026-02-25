#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge same-named CSV files from mistral_7b* directories into mistral_7b_total."
    )
    parser.add_argument("--base-dir", default="/workspace/benchmark")
    parser.add_argument(
        "--inputs",
        nargs="*",
        default=["mistral_7b", "mistral_7b_2", "mistral_7b_3", "mistral_7b_4"],
        help="Input subdirectories under base-dir",
    )
    parser.add_argument("--output", default="mistral_7b_total", help="Output subdirectory under base-dir")
    return parser.parse_args()


def collect_csv_names(input_dirs: list[Path]) -> list[str]:
    names: set[str] = set()
    for d in input_dirs:
        if not d.is_dir():
            raise FileNotFoundError(f"Input directory not found: {d}")
        for p in d.glob("*.csv"):
            names.add(p.name)
    return sorted(names)


def merge_one(csv_name: str, input_dirs: list[Path], out_dir: Path) -> int:
    rows_written = 0
    header: list[str] | None = None
    out_path = out_dir / csv_name

    with out_path.open("w", newline="", encoding="utf-8") as out_f:
        writer = None
        for in_dir in input_dirs:
            in_path = in_dir / csv_name
            if not in_path.exists():
                continue

            with in_path.open("r", newline="", encoding="utf-8") as in_f:
                reader = csv.DictReader(in_f)
                if reader.fieldnames is None:
                    continue

                if header is None:
                    header = list(reader.fieldnames)
                    writer = csv.DictWriter(out_f, fieldnames=header)
                    writer.writeheader()
                elif list(reader.fieldnames) != header:
                    raise ValueError(
                        f"Header mismatch for {in_path}. expected={header}, got={reader.fieldnames}"
                    )

                assert writer is not None
                for row in reader:
                    writer.writerow(row)
                    rows_written += 1

    return rows_written


def main() -> None:
    args = parse_args()
    base_dir = Path(args.base_dir)
    input_dirs = [base_dir / name for name in args.inputs]
    out_dir = base_dir / args.output
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_names = collect_csv_names(input_dirs)
    if not csv_names:
        print("No CSV files found.")
        return

    for csv_name in csv_names:
        rows = merge_one(csv_name, input_dirs, out_dir)
        print(f"{csv_name}: merged {rows} rows -> {out_dir / csv_name}")


if __name__ == "__main__":
    main()
