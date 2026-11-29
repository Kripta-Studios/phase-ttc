"""Account for remaining localization misses in the two exposed live carry panels."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd

from operational import per_object_events as pilot
from operational.coverage226 import run as coverage
from operational.coverage226.run import box_iou, match_indices, sha256

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs/sota_20261121/event_detector_memory"


def rgb_crosswalk(tokens: dict, eap: Path, tokens_path: Path) -> dict:
    """Verify the ordered frame identities and keep acquisition and query clocks distinct."""
    media_path = eap / "data/train.parquet"
    media_sha = sha256(media_path)
    if media_sha != tokens["source_media_sha256"]:
        raise ValueError("RGB metadata differs from the frozen calendar")
    metadata = pd.read_parquet(
        media_path,
        columns=[
            "sample_token",
            "sequence_id",
            "rgb_exposure_start_timestamp_us",
            "rgb_exposure_end_timestamp_us",
        ],
        filters=[("sample_token", "in", tokens["sample_tokens"])],
    ).set_index("sample_token")
    rows = [(seq, tick) for seq in tokens["sequence_ids"] for _, tick in tokens["calendar"][seq]]
    if not metadata.index.is_unique or len(metadata) != len(rows):
        raise ValueError("Ambiguous RGB frame identities")
    duration_us = []
    for (seq, tick), token in zip(rows, tokens["sample_tokens"], strict=True):
        row = metadata.loc[token]
        if row.sequence_id != seq or row.rgb_exposure_start_timestamp_us != tick:
            raise ValueError("RGB token does not represent the event acquisition tick")
        duration_us.append(int(row.rgb_exposure_end_timestamp_us - tick))
    return {
        "train_media_sha256": media_sha,
        "rgb_inference_report_sha256": {
            seq: sha256(tokens_path.parent / "inference_sequences" / f"{seq}.json")
            for seq in tokens["sequence_ids"]
        },
        "projection_code_sha256": sha256(Path(coverage.__file__)),
        "verified_frame_identities_including_warmup": len(rows),
        "frames_with_exposure_ending_after_event_cutoff": sum(x > 0 for x in duration_us),
        "exposure_duration_us_range": [min(duration_us), max(duration_us)],
    }


def describe(panel: int, garl: Path, eap: Path) -> dict:
    """Evaluate reference geometry retrospectively after verifying the stored live output."""
    prefix = {226: "TIMING", 264: "TIMING264"}[panel]
    path = DOCS / f"{prefix}_MEASUREMENT.json"
    seal = json.loads((DOCS / f"{prefix}_MEASUREMENT.seal.json").read_bytes())
    if sha256(path) != seal["measurement_sha256"] or seal["references_opened"] is not False:
        raise ValueError("Live emission seal mismatch")
    carry = json.loads(path.read_bytes())["emissions"]["carry_previous"]
    tokens_path = coverage.TOKENS
    if panel == 264:
        tokens_path = tokens_path.parent.with_name("track_followup_dev20_temporal") / "tokens.json"
    tokens = json.loads(tokens_path.read_bytes())
    schedule = {seq: rows[8:] for seq, rows in tokens["calendar"].items()}
    if set(carry) != set(schedule) or any(
        set(carry[seq]) != {str(row[0]) for row in rows} for seq, rows in schedule.items()
    ):
        raise ValueError("Unexpected evaluation calendar")
    crosswalk = rgb_crosswalk(tokens, eap, tokens_path) if panel == 226 else None
    rgb = coverage._oracle_frames(tokens, eap)[0] if crosswalk else None
    truth = pilot.references(garl, schedule)
    counts: Counter[str] = Counter()
    for seq, by_tick in carry.items():
        for tick, emitted in by_tick.items():
            refs = truth[seq][tick]
            matches = {j for _, j in match_indices(emitted, refs)}
            counts["references"] += len(refs)
            counts["localized"] += len(matches)
            for j, ref in enumerate(refs):
                if j in matches:
                    continue
                best = max(
                    (box_iou(tuple(e["box"]), tuple(ref["box"])) for e in emitted), default=0.0
                )
                if best >= 0.5:
                    category = "eligible_box_assigned_elsewhere"
                elif best >= 0.3:
                    category = "best_iou_0.3_to_0.5"
                else:
                    category = "best_iou_below_0.3"
                counts[category] += 1
            if rgb is not None:
                counts["unrestricted_carry_plus_rgb_localized"] += len(
                    match_indices(emitted + rgb[seq][tick], refs)
                )
    if counts["references"] != panel or counts["localized"] != {226: 191, 264: 215}[panel]:
        raise ValueError("Localization disagrees with the established live result")
    result = {
        "counts": dict(counts),
        "measurement_sha256": seal["measurement_sha256"],
        "calendar_sha256": sha256(tokens_path),
    }
    if crosswalk:
        result["retrospective_rgb_crosswalk"] = crosswalk
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("eap", "garl", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    result = {str(n): describe(n, args.garl, args.eap) for n in (226, 264)}
    result["scope"] = (
        "Exposed dev20. IoU intervals describe remaining localization failures. "
        "Primary RGB ceiling uses all available offline RGB proposals plus live carry, "
        "without a 32-box budget or a deployable selector. No TTC gain is implied."
    )
    coverage.save(args.output, result)
