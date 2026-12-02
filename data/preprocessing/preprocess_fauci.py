#!/usr/bin/env python3
"""Convert the Fauci email JSON digest to directed temporal hyperedges.

One email is one event: its sender is the directed-hyperedge sender and its To
addresses form the recipient set. Pass --include-cc to include both To and CC addresses
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


DATA_DIR = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = DATA_DIR / "fauci" / "fauci_temporal_hyperedges.csv"


def build_hyperedges(source: Path, include_cc: bool = False) -> pd.DataFrame:
    with source.open(encoding="utf-8") as handle:
        data = json.load(handle)

    rows: list[dict] = []
    for thread_id, thread in enumerate(data["emails"]):
        for email_id, email in enumerate(thread):
            sender = int(email["sender"])
            timestamp = pd.to_datetime(email["time"], utc=True)

            recipients = list(email.get("recipients", []))
            if include_cc:
                recipients.extend(email.get("cc", []))
            recipients = sorted({int(v) for v in recipients if int(v) != sender})
            if not recipients:
                continue

            rows.append(
                {
                    "sender": sender,
                    "recipients": tuple(recipients),
                    "timestamp": timestamp,
                    "thread_id": thread_id,
                    "email_id_in_thread": email_id,
                    "num_recipients": len(recipients),
                }
            )

    frame = pd.DataFrame(rows).sort_values(
        ["timestamp", "thread_id", "email_id_in_thread", "sender"]
    ).reset_index(drop=True)
    frame["recipients"] = frame["recipients"].map(
        lambda values: ";".join(map(str, values))
    )
    return frame


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Downloaded fauci-email-data.json",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--include-cc",
        action="store_true",
        help="Include CC recipients (the bundled paper dataset uses To/CC)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    frame = build_hyperedges(args.input, include_cc=args.include_cc)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, index=False)
    print(f"Wrote {len(frame):,} email events to {args.output}")


if __name__ == "__main__":
    main()
