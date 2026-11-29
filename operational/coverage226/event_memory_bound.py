"""Diagnose carry-over opportunity in previously scored event-only emissions."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from operational.coverage226.run import match_indices


def audit(path: Path, population: Path, expected: int) -> dict:
    """Compare maximum-cardinality matches using current or current-plus-prior boxes."""
    archive = json.loads(path.read_bytes())
    frames = archive.get("emissions") or archive["frames"]["combined_event_ceiling"]
    per_route = {}
    for sequence, by_time in frames.items():
        ticks = sorted(by_time, key=int)
        table = pd.read_parquet(
            population,
            columns=["timestamp_us", "track_id", "boxes_xyxy"],
            filters=[
                ("sequence_id", "==", sequence),
                ("timestamp_us", "in", list(map(int, ticks))),
            ],
        )
        previous = []
        counts = dict(
            references=0,
            current=0,
            current_plus_previous=0,
            missed_seen_last_tick=0,
            missed_seen_earlier=0,
            missed_unseen=0,
        )
        seen: set[str] = set()
        last: set[str] = set()
        for tick in ticks:
            refs = [
                {"id": str(r.track_id), "box": r.boxes_xyxy[-1]}
                for r in table.loc[table.timestamp_us == int(tick)].itertuples()
            ]
            proposals = by_time[tick]
            matched = {j for _, j in match_indices(proposals, refs)}
            counts["references"] += len(refs)
            counts["current"] += len(matched)
            counts["current_plus_previous"] += len(match_indices(proposals + previous, refs))
            for j, ref in enumerate(refs):
                if j in matched:
                    continue
                if ref["id"] in last:
                    counts["missed_seen_last_tick"] += 1
                elif ref["id"] in seen:
                    counts["missed_seen_earlier"] += 1
                else:
                    counts["missed_unseen"] += 1
            last = {refs[j]["id"] for j in matched}
            seen.update(last)
            previous = proposals
        per_route[sequence] = counts
    total = {k: sum(r[k] for r in per_route.values()) for k in counts}
    if total["references"] != expected:
        raise ValueError("Reference population changed")
    return {
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "counts": total,
        "by_sequence": per_route,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("primary", "temporal", "population", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    result = {
        "scope": (
            "retrospective localization at IoU 0.5, scored instants only; "
            "unrestricted union, optimal assignment, no TTC or warmup history"
        ),
        "primary": audit(args.primary, args.population, 226),
        "temporal": audit(args.temporal, args.population, 264),
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
