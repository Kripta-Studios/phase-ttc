"""Measure RGB information age at the registered event cutoff, without TTC labels."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from operational.dev32_outer.dev32_history import _sha256


def audit(media: pd.DataFrame, calendar: dict) -> dict:
    selected: list[tuple[str, int, int, str, str]] = []
    ages: list[int] = []
    intervals: list[int] = []
    for seq, ticks in sorted(calendar["calendar"].items()):
        frames = media.loc[media.sequence_id == seq].sort_values("rgb_exposure_end_timestamp_us")
        ends = frames.rgb_exposure_end_timestamp_us.to_numpy(np.int64)
        if len(ends) < 2 or np.any(np.diff(ends) <= 0):
            raise ValueError(f"Missing or ambiguous exposure end times on {seq}")
        for query, cutoff in ticks[calendar["history_instants_per_sequence"] :]:
            i = int(ends.searchsorted(cutoff, side="right")) - 1
            if i < 1:
                raise ValueError(f"No two completed exposures on {seq} at {cutoff}")
            selected.append(
                (seq, query, cutoff, frames.sample_token.iloc[i - 1], frames.sample_token.iloc[i])
            )
            ages.append(int(cutoff - ends[i]))
            intervals.append(int(ends[i] - ends[i - 1]))
    return {
        "ticks": len(ages),
        "routes": len(calendar["calendar"]),
        "selected_frame_pairs_sha256": hashlib.sha256(
            json.dumps(selected, separators=(",", ":")).encode()
        ).hexdigest(),
        "rgb_age_ms_min_p50_p95_max": (np.percentile(ages, [0, 50, 95, 100]) / 1000).tolist(),
        "rgb_pair_end_interval_ms_min_p50_p95_max": (
            np.percentile(intervals, [0, 50, 95, 100]) / 1000
        ).tolist(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--media", type=Path, required=True)
    parser.add_argument("--calendar", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    digest = _sha256(args.media)
    results = []
    for path in args.calendar:
        cal = json.loads(path.read_bytes())
        if cal["source_media_sha256"] != digest:
            raise ValueError("Media index hash differs from frozen calendar")
        media = pd.read_parquet(
            args.media,
            columns=["sequence_id", "sample_token", "rgb_exposure_end_timestamp_us"],
            filters=[("sequence_id", "in", cal["sequence_ids"])],
        )
        results.append(dict(calendar_sha256=_sha256(path), **audit(media, cal)))
    args.output.write_text(
        json.dumps(
            {
                "scope": "Scored ticks only. Age from latest completed RGB exposure end to event "
                "acquisition cutoff, assuming immediate frame availability after exposure. "
                "This is a sensor age diagnostic, not computation or end-to-end latency.",
                "media_sha256": digest,
                "calendars_in_input_order": results,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
