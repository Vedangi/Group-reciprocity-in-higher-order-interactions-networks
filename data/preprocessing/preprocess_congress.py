#!/usr/bin/env python3
"""Convert Fowler's bill sponsor/cosponsor files to directed events."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


DATA_DIR = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = DATA_DIR / "congress" / "congress_events.parquet"


def read_lines(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8", errors="replace").splitlines()
def resolve_input_file(source_dir: Path, expected_name: str) -> Path:
    """Locate an input file without assuming a case-insensitive filesystem."""
    exact_path = source_dir / expected_name
    if exact_path.is_file():
        return exact_path

    matches = [
        path
        for path in source_dir.iterdir()
        if path.is_file() and path.name.casefold() == expected_name.casefold()
    ]
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise FileNotFoundError(
            f"Could not find {expected_name!r} in {source_dir}"
        )
    raise RuntimeError(
        f"Multiple files in {source_dir} match {expected_name!r}"
    )

def build_events(source_dir: Path) -> pd.DataFrame:
    # sponsors = read_lines(source_dir / "sponsors.txt")
    sponsors = read_lines(resolve_input_file(source_dir, "sponsors.txt"))
    # cosponsors = read_lines(source_dir / "Cosponsors.txt")
    cosponsors = read_lines(resolve_input_file(source_dir, "cosponsors.txt"))
    # dates = read_lines(source_dir / "Dates.txt")
    dates = read_lines(resolve_input_file(source_dir, "dates.txt"))
    if not (len(sponsors) == len(cosponsors) == len(dates)):
        raise ValueError("sponsors.txt, cosponsors.txt, and dates.txt differ in length")

    parsed_dates = pd.to_datetime(pd.Series(dates), errors="coerce")
    # days since 1970-01-01, independent of pandas' datetime resolution (ns in pandas 2, us in pandas 3)
    epoch_days = (parsed_dates - pd.Timestamp("1970-01-01")) // pd.Timedelta(days=1)
    rows: list[tuple[int, str, int]] = []

    for index, sponsor in enumerate(sponsors):
        if sponsor in {"", "NA"} or cosponsors[index] in {"", "NA"}:
            continue
        if pd.isna(parsed_dates.iloc[index]):
            continue
        try:
            sender = int(sponsor)
            recipients = sorted(
                {
                    int(value)
                    for value in cosponsors[index].split()
                    if value not in {"", "NA"} and int(value) != sender
                }
            )
        except ValueError:
            continue
        if recipients:
            rows.append((sender, json.dumps(recipients), int(epoch_days.iloc[index])))

    return (
        pd.DataFrame(rows, columns=["sender", "recipients", "time"])
        .sort_values(["time", "sender"], kind="mergesort")
        .reset_index(drop=True)
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Directory containing sponsors.txt, cosponsors.txt, and dates.txt",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    frame = build_events(args.input_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(args.output, index=False)
    print(f"Wrote {len(frame):,} bill events to {args.output}")


if __name__ == "__main__":
    main()
