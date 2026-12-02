#!/usr/bin/env python3
"""Convert the DBLP-CSR authors SQL dump to directed paper events.

The first author is the sender and all remaining authors are recipients.  This
script reproduces the cleaning used for the bundled ``dblp_events.parquet``.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import pandas as pd


DATA_DIR = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = DATA_DIR / "dblp" / "dblp_events.parquet"

# id, paper key, author position, author name, gender, confidence
ROW_RE = re.compile(
    r"\(\s*(\d+)\s*,\s*'((?:\\.|''|[^'])*)'\s*,\s*(\d+)\s*,\s*"
    r"'((?:\\.|''|[^'])*)'\s*,\s*'((?:\\.|''|[^'])*)'\s*,\s*"
    r"([^)]+?)\s*\)"
)

# Three corrections were present in the intermediate data used to build the
# original MATLAB file.  Keeping them here makes reconstruction deterministic.
REPLACE_AUTHOR = {
    ("conf/chi/KapralosDMSKMD12", 0): "Ereny Bassilious",
}
DROP_AUTHOR_ROWS = {
    ("conf/uist/BenkoWZB14", 3),
    ("journals/jmlr/KallweitSKS11", 2),
    ("journals/jmlr/KallweitSKS11", 3),
}


def build_events(source: Path) -> tuple[pd.DataFrame, list[str]]:
    text = source.read_text(encoding="utf-8", errors="replace")
    matches = list(ROW_RE.finditer(text))
    if not matches:
        raise ValueError(f"No DBLP-CSR author rows found in {source}")

    author_to_node: dict[str, int] = {}
    papers: dict[str, list[tuple[int, int]]] = defaultdict(list)
    paper_order: list[str] = []

    for match in matches:
        _row_id, paper, position_text, author, _gender, _confidence = match.groups()
        position = int(position_text)
        key = (paper, position)
        if key in DROP_AUTHOR_ROWS:
            continue
        author = REPLACE_AUTHOR.get(key, author)

        if author not in author_to_node:
            author_to_node[author] = len(author_to_node) + 1
        if paper not in papers:
            paper_order.append(paper)
        papers[paper].append((position, author_to_node[author]))

    rows: list[tuple[int, str, int]] = []
    dropped_papers: list[str] = []
    for paper in paper_order:
        members = papers[paper]
        node_ids = [node_id for _position, node_id in members]
        if len(set(node_ids)) != len(node_ids):
            dropped_papers.append(paper)
            continue
        sender = min(members, key=lambda item: item[0])[1]
        recipients = sorted(node_id for node_id in node_ids if node_id != sender)
        rows.append((sender, json.dumps(recipients), 0))

    frame = pd.DataFrame(rows, columns=["sender", "recipients", "time"])
    return frame, dropped_papers


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="DBLP-CSR authors.sql or equivalently named dblp_authors.txt",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    frame, dropped = build_events(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(args.output, index=False)
    print(f"Wrote {len(frame):,} paper events to {args.output}")
    if dropped:
        print("Dropped papers containing repeated author incidences:")
        for paper in dropped:
            print(f"  {paper}")


if __name__ == "__main__":
    main()
