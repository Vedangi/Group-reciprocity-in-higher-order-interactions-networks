#!/usr/bin/env python3
"""Build temporal MusicBrainz ``main artist -> featured artists`` events.

An artist credit is retained when its join phrase contains ``feat.``,
``featuring``, or ``ft.``. The first artist before that phrase is the sender;
artists after it are recipients. Event time is the recording's earliest known
release date, assembled from the release, medium, and track tables.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


DATA_DIR = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = DATA_DIR / "music" / "music_df_events.parquet"
DEFAULT_NODE_MAP = DATA_DIR / "music" / "artist_nodes.csv.gz"
FEATURE_RE = re.compile(r"\b(feat\.?|featuring|ft\.?)\b", re.IGNORECASE)


def read_tsv(path: Path):
    with path.open("r", encoding="utf-8", errors="replace") as stream:
        for line in stream:
            yield line.rstrip("\n").split("\t")


def parse_int(value: str | None) -> int | None:
    if value in {None, "", r"\N"}:
        return None
    return int(value)


def nullable(value: str) -> str | None:
    return None if value == r"\N" else value


def partial_date(year: int | None, month: int | None, day: int | None) -> str:
    if year is None:
        return ""
    if month is None:
        return f"{year:04d}"
    if day is None:
        return f"{year:04d}-{month:02d}"
    return f"{year:04d}-{month:02d}-{day:02d}"


def date_key(value: dict | None):
    if value is None:
        return None
    return (
        value["year"],
        value["month"] if value["month"] is not None else 99,
        value["day"] if value["day"] is not None else 99,
    )


def earlier(first: dict | None, second: dict | None) -> dict | None:
    if first is None:
        return second
    if second is None:
        return first
    return second if date_key(second) < date_key(first) else first


def candidate_credit_ids(path: Path) -> set[int]:
    candidates: set[int] = set()
    for columns in read_tsv(path):
        if len(columns) >= 5 and FEATURE_RE.search(nullable(columns[4]) or ""):
            credit_id = parse_int(columns[0])
            if credit_id is not None:
                candidates.add(credit_id)
    return candidates


def load_credit_members(path: Path, candidates: set[int]) -> dict[int, list[dict]]:
    members: defaultdict[int, list[dict]] = defaultdict(list)
    for columns in read_tsv(path):
        if len(columns) < 5:
            continue
        credit_id = parse_int(columns[0])
        if credit_id not in candidates:
            continue
        position = parse_int(columns[1])
        artist_id = parse_int(columns[2])
        if credit_id is None or position is None or artist_id is None:
            continue
        members[credit_id].append(
            {
                "position": position,
                "artist_id": artist_id,
                "credited_name": nullable(columns[3]) or "",
                "join_phrase": nullable(columns[4]) or "",
            }
        )
    for values in members.values():
        values.sort(key=lambda value: value["position"])
    return dict(members)


def split_credit(members: list[dict]) -> tuple[dict, list[dict]] | None:
    if len(members) < 2:
        return None
    feature_start = None
    for index, member in enumerate(members[:-1]):
        if FEATURE_RE.search(member["join_phrase"]):
            feature_start = index + 1
            break
    if feature_start is None or feature_start == len(members):
        return None

    sender = members[0]
    recipients: list[dict] = []
    seen: set[int] = set()
    for recipient in members[feature_start:]:
        artist_id = recipient["artist_id"]
        if artist_id != sender["artist_id"] and artist_id not in seen:
            recipients.append(recipient)
            seen.add(artist_id)
    return (sender, recipients) if recipients else None


def load_recordings(path: Path, candidates: set[int]) -> dict[int, dict]:
    recordings: dict[int, dict] = {}
    for columns in read_tsv(path):
        if len(columns) < 4:
            continue
        recording_id = parse_int(columns[0])
        credit_id = parse_int(columns[3])
        if recording_id is not None and credit_id in candidates:
            recordings[recording_id] = {
                "recording_id": recording_id,
                "credit_id": credit_id,
            }
    return recordings


def load_release_dates(country_path: Path, unknown_path: Path) -> dict[int, dict]:
    dates: dict[int, dict] = {}
    layouts = ((country_path, (0, 2, 3, 4)), (unknown_path, (0, 1, 2, 3)))
    for path, (release_col, year_col, month_col, day_col) in layouts:
        for columns in read_tsv(path):
            if len(columns) <= day_col:
                continue
            release_id = parse_int(columns[release_col])
            year = parse_int(columns[year_col])
            if release_id is None or year is None:
                continue
            month = parse_int(columns[month_col])
            day = parse_int(columns[day_col])
            value = {
                "year": year,
                "month": month,
                "day": day,
                "date": partial_date(year, month, day),
            }
            dates[release_id] = earlier(dates.get(release_id), value)
    return dates


def load_medium_releases(path: Path) -> dict[int, int]:
    result: dict[int, int] = {}
    for columns in read_tsv(path):
        if len(columns) < 2:
            continue
        medium_id, release_id = parse_int(columns[0]), parse_int(columns[1])
        if medium_id is not None and release_id is not None:
            result[medium_id] = release_id
    return result


def recording_dates(
    track_path: Path,
    recording_ids: set[int],
    medium_release: dict[int, int],
    release_dates: dict[int, dict],
) -> dict[int, dict]:
    dates: dict[int, dict] = {}
    for columns in read_tsv(track_path):
        if len(columns) < 4:
            continue
        recording_id, medium_id = parse_int(columns[2]), parse_int(columns[3])
        if recording_id not in recording_ids or medium_id is None:
            continue
        value = release_dates.get(medium_release.get(medium_id))
        if value is not None:
            dates[recording_id] = earlier(dates.get(recording_id), value)
    return dates


def load_artists(path: Path, used_ids: set[int]) -> dict[int, dict]:
    artists: dict[int, dict] = {}
    for columns in read_tsv(path):
        if len(columns) < 3:
            continue
        artist_id = parse_int(columns[0])
        if artist_id in used_ids:
            artists[artist_id] = {
                "artist_db_id": artist_id,
                "artist_mbid": nullable(columns[1]),
                "artist_name": nullable(columns[2]) or "",
            }
    return artists


def parse_event_dates(values: pd.Series) -> tuple[pd.Series, pd.Series, pd.Series]:
    strings = values.fillna("").astype(str).str.strip()
    precision = np.select(
        [strings.str.len() == 4, strings.str.len() == 7, strings.str.len() == 10],
        ["year", "month", "day"],
        default="none",
    )
    filled = np.select(
        [strings.str.len() == 4, strings.str.len() == 7, strings.str.len() == 10],
        [strings + "-01-01", strings + "-01", strings],
        default="",
    )
    timestamps = pd.to_datetime(pd.Series(filled, index=values.index), errors="coerce")
    epoch_days = pd.Series(
        timestamps.to_numpy(dtype="datetime64[D]").astype("int64"), index=values.index
    ).where(timestamps.notna(), -1).astype("int64")
    return timestamps, epoch_days, pd.Series(precision, index=values.index)


def build_dataset(mbdump: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    required = {
        name: mbdump / name
        for name in (
            "artist",
            "artist_credit_name",
            "recording",
            "track",
            "medium",
            "release_country",
            "release_unknown_country",
        )
    }
    missing = [str(path) for path in required.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing MusicBrainz tables:\n" + "\n".join(missing))

    candidates = candidate_credit_ids(required["artist_credit_name"])
    credits = load_credit_members(required["artist_credit_name"], candidates)
    recordings = load_recordings(required["recording"], candidates)
    releases = load_release_dates(
        required["release_country"], required["release_unknown_country"]
    )
    medium_release = load_medium_releases(required["medium"])
    dates = recording_dates(required["track"], set(recordings), medium_release, releases)

    used_ids: set[int] = set()
    for members in credits.values():
        parsed = split_credit(members)
        if parsed:
            sender, recipients = parsed
            used_ids.add(sender["artist_id"])
            used_ids.update(recipient["artist_id"] for recipient in recipients)
    artists = load_artists(required["artist"], used_ids)
    artist_ids = sorted(artists)
    node_of = {artist_id: index for index, artist_id in enumerate(artist_ids)}
    node_map = pd.DataFrame(
        [{"node_id": node_of[artist_id], **artists[artist_id]} for artist_id in artist_ids]
    )

    raw_events: list[dict] = []
    for recording_id, recording in recordings.items():
        date = dates.get(recording_id)
        parsed = split_credit(credits.get(recording["credit_id"], []))
        if date is None or parsed is None:
            continue
        sender, recipients = parsed
        sender_id = sender["artist_id"]
        recipient_ids = [recipient["artist_id"] for recipient in recipients]
        if sender_id not in node_of or any(value not in node_of for value in recipient_ids):
            continue
        raw_events.append(
            {
                "date": date["date"],
                "year": date["year"],
                "sender": node_of[sender_id],
                "recipients": [node_of[value] for value in recipient_ids],
                # The original CSV conversion treated the literal artist name
                # "N/A" as a missing value. Preserve that cleaning decision.
                "sender_name": (
                    None
                    if artists[sender_id]["artist_name"] in {"N/A", "NA"}
                    else artists[sender_id]["artist_name"] or sender["credited_name"]
                ),
                "recording_id": recording_id,
            }
        )

    raw_events.sort(
        key=lambda event: (event["date"] or "9999", event["sender"], event["recording_id"])
    )
    for event_id, event in enumerate(raw_events):
        event["event_id"] = event_id
    frame = pd.DataFrame(raw_events)
    timestamps, epoch_days, precision = parse_event_dates(frame["date"])
    frame["time"] = epoch_days
    frame["date_precision"] = precision
    frame["size"] = frame["recipients"].map(len) + 1
    frame = frame.loc[timestamps.notna()].copy()
    frame["recipients"] = frame["recipients"].map(json.dumps)
    frame = frame.sort_values(["time", "sender"], kind="mergesort").reset_index(drop=True)
    frame = frame[
        ["event_id", "time", "date_precision", "year", "sender", "recipients", "size", "sender_name"]
    ]
    return frame, node_map


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mbdump-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--node-map", type=Path, default=DEFAULT_NODE_MAP)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    events, node_map = build_dataset(args.mbdump_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.node_map.parent.mkdir(parents=True, exist_ok=True)
    events.to_parquet(args.output, index=False)
    node_map.to_csv(args.node_map, index=False, compression="infer")
    print(f"Wrote {len(events):,} events to {args.output}")
    print(f"Wrote {len(node_map):,} artists to {args.node_map}")


if __name__ == "__main__":
    main()
