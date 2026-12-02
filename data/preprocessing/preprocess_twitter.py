#!/usr/bin/env python3
"""Build directed mention events from the congressional-tweets data.

Each retained tweet becomes ``author -> {mentioned accounts}``.  Mentioned
accounts are restricted to accounts that also author at least one mention
tweet in the source data.  
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from openpyxl import load_workbook


DATA_DIR = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = DATA_DIR / "twitter" / "twitter_observed_min1_events.parquet"
DEFAULT_NODE_MAP = DATA_DIR / "twitter" / "twitter_node_map.csv"
NEEDED_COLS = ["username", "date", "id", "mentionedUsers"]
MENTION_RE = re.compile(r"@([A-Za-z0-9_]{1,15})")


def normalize_username(value: object) -> str | None:
    if value is None or pd.isna(value):
        return None
    username = str(value).strip().removeprefix("@").lower()
    return username or None


def clean_id(value: object) -> str | None:
    if value is None or pd.isna(value):
        return None
    if isinstance(value, float):
        return str(int(value))
    return str(value).strip()


def parse_mentions(value: object) -> list[str]:
    """Parse snscrape's list of user dictionaries or a list of handles."""
    if value is None or pd.isna(value):
        return []
    raw = str(value).strip()
    if raw in {"", "None", "nan", "[]"}:
        return []
    try:
        parsed = ast.literal_eval(raw)
    except (SyntaxError, ValueError):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            parsed = MENTION_RE.findall(raw)

    handles: list[str] = []
    if isinstance(parsed, list):
        for item in parsed:
            if isinstance(item, dict):
                handle = (
                    item.get("username")
                    or item.get("screen_name")
                    or item.get("displayname")
                    or item.get("name")
                )
            else:
                handle = item if isinstance(item, str) else None
            normalized = normalize_username(handle)
            if normalized and normalized not in handles:
                handles.append(normalized)
    return handles


def process_batch(rows: list[dict[str, object]]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    frame["sender"] = frame["username"].map(normalize_username)
    frame["id"] = frame["id"].map(clean_id)
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce", utc=True)
    frame["mentions"] = frame["mentionedUsers"].map(parse_mentions)
    frame["mentions"] = [
        [handle for handle in handles if handle != sender]
        for handles, sender in zip(frame["mentions"], frame["sender"])
    ]
    frame = frame.dropna(subset=["sender", "date", "id"])
    frame = frame[frame["mentions"].map(bool)]
    return frame[["id", "date", "sender", "mentions"]]


def extract_mention_tweets(source: Path, intermediate: Path, batch_size: int) -> int:
    workbook = load_workbook(source, read_only=True, data_only=True)
    sheet = workbook.active
    header = [cell.value for cell in next(sheet.iter_rows(min_row=1, max_row=1))]
    column = {name: index for index, name in enumerate(header)}
    missing = [name for name in NEEDED_COLS if name not in column]
    if missing:
        workbook.close()
        raise ValueError(f"Missing columns in {source}: {missing}")

    indices = [column[name] for name in NEEDED_COLS]
    writer: pq.ParquetWriter | None = None
    rows: list[dict[str, object]] = []
    read_count = kept_count = 0
    try:
        for values in sheet.iter_rows(min_row=2, values_only=True):
            read_count += 1
            rows.append(
                {
                    name: values[index] if index < len(values) else None
                    for name, index in zip(NEEDED_COLS, indices)
                }
            )
            if len(rows) < batch_size:
                continue
            batch = process_batch(rows)
            if not batch.empty:
                table = pa.Table.from_pandas(batch, preserve_index=False)
                if writer is None:
                    intermediate.parent.mkdir(parents=True, exist_ok=True)
                    writer = pq.ParquetWriter(intermediate, table.schema)
                writer.write_table(table)
                kept_count += len(batch)
            print(f"read={read_count:,}, mention tweets={kept_count:,}")
            rows = []

        batch = process_batch(rows)
        if not batch.empty:
            table = pa.Table.from_pandas(batch, preserve_index=False)
            if writer is None:
                intermediate.parent.mkdir(parents=True, exist_ok=True)
                writer = pq.ParquetWriter(intermediate, table.schema)
            writer.write_table(table)
            kept_count += len(batch)
    finally:
        if writer is not None:
            writer.close()
        workbook.close()

    if writer is None:
        raise ValueError(f"No mention tweets found in {source}")
    return kept_count


def build_events(intermediate: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = pd.read_parquet(intermediate)
    frame = frame.drop_duplicates(subset="id", keep="first")
    frame = frame.dropna(subset=["sender", "date", "id"]).copy()

    observed = sorted(frame["sender"].unique())
    observed_set = set(observed)
    node_of = {username: index for index, username in enumerate(observed)}
    frame["recipient_names"] = frame["mentions"].map(
        lambda values: sorted({name for name in values if name in observed_set})
    )
    frame = frame[frame["recipient_names"].map(bool)].copy()
    frame["sender"] = frame["sender"].map(node_of).astype(int)
    frame["recipients"] = frame["recipient_names"].map(
        lambda values: sorted({node_of[name] for name in values})
    )
    frame["timestamp"] = (
        (pd.to_datetime(frame["date"], utc=True) - pd.Timestamp("1970-01-01", tz="UTC"))
        // pd.Timedelta(seconds=1)   # unix seconds, resolution-independent
    )
    frame = frame.sort_values(["timestamp", "sender"]).reset_index(drop=True)
    frame["event_id"] = np.arange(len(frame), dtype=np.int64)
    events = frame[["event_id", "sender", "recipients", "timestamp"]]
    node_map = pd.DataFrame(
        {"node_id": np.arange(len(observed), dtype=np.int64), "username": observed}
    )
    return events, node_map


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Source XLSX file")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--node-map", type=Path, default=DEFAULT_NODE_MAP)
    parser.add_argument("--batch-size", type=int, default=50_000)
    parser.add_argument(
        "--intermediate",
        type=Path,
        help="Optional path at which to retain extracted mention tweets",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.node_map.parent.mkdir(parents=True, exist_ok=True)

    if args.intermediate:
        extracted = extract_mention_tweets(args.input, args.intermediate, args.batch_size)
        events, node_map = build_events(args.intermediate)
    else:
        with tempfile.TemporaryDirectory(prefix="twitter-preprocess-") as directory:
            path = Path(directory) / "mention_tweets.parquet"
            extracted = extract_mention_tweets(args.input, path, args.batch_size)
            events, node_map = build_events(path)

    events.to_parquet(args.output, index=False)
    node_map.to_csv(args.node_map, index=False)
    print(f"Extracted {extracted:,} mention tweets")
    print(f"Wrote {len(events):,} events to {args.output}")
    print(f"Wrote {len(node_map):,} nodes to {args.node_map}")


if __name__ == "__main__":
    main()
