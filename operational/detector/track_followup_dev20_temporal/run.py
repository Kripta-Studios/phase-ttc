"""Prepare and replay a disjoint second temporal clip on the frozen dev20 association."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from operational.detector.track_followup_dev20 import run as base

ROOT = base.ROOT
PROTOCOL = ROOT / "docs/sota_20261121/detector/track_followup_dev20_temporal/PROTOCOL.md"
DESIGN = ROOT / "docs/sota_20261121/detector/track_followup_dev20_temporal/DESIGN.md"
FIRST_TOKENS = ROOT / "artifacts/sota_20261121/detector/track_followup_dev20/tokens.json"
TOKENS = ROOT / "artifacts/sota_20261121/detector/track_followup_dev20_temporal/tokens.json"
INFERENCE_DIRECTORY = (
    ROOT / "artifacts/sota_20261121/detector/track_followup_dev20_temporal/inference_sequences"
)
SEED = 20261130
EMBARGO_US = 1_000_000


def _gap_us(candidate_start: int, candidate_end: int, first_start: int, first_end: int) -> int:
    if candidate_end < first_start:
        return first_start - candidate_end
    if candidate_start > first_end:
        return candidate_start - first_end
    return 0


def build_tokens(eap_index: Path, garl_index: Path, output: Path) -> dict[str, Any]:
    """Freeze a metadata-only second clip disjoint from every first-panel frame."""
    partition = json.loads(base.PARTITION.read_text(encoding="utf-8"))
    sequence_ids = base.development20(partition)
    first = json.loads(FIRST_TOKENS.read_text(encoding="utf-8"))
    if tuple(first["sequence_ids"]) != sequence_ids:
        raise ValueError("first-panel population differs from frozen dev20")
    clocks = base._clock_rows(garl_index, sequence_ids)
    rng = np.random.default_rng(SEED)
    calendar: dict[str, list[list[int]]] = {}
    members: list[tuple[str, str]] = []
    diagnostics: dict[str, Any] = {}
    exclusions: dict[str, str] = {}
    for sequence_id in sequence_ids:
        stamps = np.asarray(sorted(clocks[sequence_id]), dtype=np.int64)
        starts = np.flatnonzero(
            stamps[base.LENGTH - 1 :] - stamps[: 1 - base.LENGTH]
            == (base.LENGTH - 1) * base.STEP_US
        )
        starts = [
            int(index)
            for index in starts
            if np.all(np.diff(stamps[index : index + base.LENGTH]) == base.STEP_US)
        ]
        first_stamps = {int(item[0]) for item in first["calendar"][sequence_id]}
        first_start, first_end = min(first_stamps), max(first_stamps)
        nonoverlap = [
            index
            for index in starts
            if not first_stamps.intersection(
                map(int, stamps[index : index + base.LENGTH].tolist())
            )
        ]
        strict = [
            index
            for index in nonoverlap
            if _gap_us(
                int(stamps[index]),
                int(stamps[index + base.LENGTH - 1]),
                first_start,
                first_end,
            )
            >= EMBARGO_US
        ]
        eligible = strict or nonoverlap
        if not eligible:
            exclusions[sequence_id] = "no_nonoverlapping_16_frame_clip"
            continue
        selected_index = int(rng.choice(np.asarray(eligible, dtype=np.int64)))
        selected = stamps[selected_index : selected_index + base.LENGTH]
        gap = _gap_us(int(selected[0]), int(selected[-1]), first_start, first_end)
        calendar[sequence_id] = [
            [int(stamp), int(clocks[sequence_id][int(stamp)]["event_end_us"])]
            for stamp in selected
        ]
        members.extend(
            (sequence_id, clocks[sequence_id][int(stamp)]["rgb_member_path"])
            for stamp in selected
        )
        diagnostics[sequence_id] = {
            "valid_candidates": len(starts),
            "nonoverlapping_candidates": len(nonoverlap),
            "embargo_1s_candidates": len(strict),
            "embargo_relaxed": not bool(strict),
            "actual_nearest_endpoint_gap_us": gap,
            "first_clip_start_us": first_start,
            "first_clip_end_us": first_end,
            "second_clip_start_us": int(selected[0]),
            "second_clip_end_us": int(selected[-1]),
        }
    included = tuple(sequence_id for sequence_id in sequence_ids if sequence_id in calendar)
    if not included:
        raise ValueError("no development sequence has a second nonoverlapping clip")
    eap = pd.read_parquet(
        eap_index,
        columns=["sequence_id", "sample_token", "rgb_member_path"],
        filters=[("sequence_id", "in", list(included))],
    )
    lookup: dict[tuple[str, str], str] = {}
    for row in eap.itertuples(index=False):
        key = (str(row.sequence_id), str(row.rgb_member_path))
        token = str(row.sample_token)
        if key in lookup and lookup[key] != token:
            raise ValueError("ambiguous EAP RGB token crosswalk")
        lookup[key] = token
    missing = [key for key in members if key not in lookup]
    if missing:
        raise ValueError(f"missing EAP token crosswalk ({len(missing)} members)")
    sample_tokens = [lookup[key] for key in members]
    overlap = sorted(set(sample_tokens) & set(first["sample_tokens"]))
    if overlap:
        raise ValueError("second panel shares RGB tokens with first panel")
    payload = {
        "schema": "phase_ttc_track_followup_dev20_temporal_tokens_v1",
        "selection_seed": SEED,
        "nominal_sequence_ids": list(sequence_ids),
        "sequence_ids": list(included),
        "calendar": calendar,
        "sample_tokens": sample_tokens,
        "history_instants_per_sequence": base.WARMUP,
        "scored_instants_per_sequence": base.LENGTH - base.WARMUP,
        "selection_diagnostics": diagnostics,
        "exclusions": exclusions,
        "shared_timestamps_with_first": 0,
        "shared_rgb_tokens_with_first": 0,
        "reserved_overlap": sorted(set(included) & set(partition["sealed_sequence_ids"])),
        "source_media_sha256": base.sha256_file(eap_index),
        "sources": {
            "first_tokens_sha256": base.sha256_file(FIRST_TOKENS),
            "partition_sha256": base.sha256_file(base.PARTITION),
            "eap_index_sha256": base.sha256_file(eap_index),
            "garl_public_index_sha256": base.sha256_file(garl_index),
            "reference_fields_read": [],
        },
    }
    if payload["reserved_overlap"]:
        raise ValueError("reserved sequence reached temporal panel")
    base.save_json(output, payload)
    sequence_directory = output.parent / "token_sequences"
    offset = 0
    for sequence_id in included:
        sequence_tokens = sample_tokens[offset : offset + base.LENGTH]
        offset += base.LENGTH
        base.save_json(
            sequence_directory / f"{sequence_id}.json",
            {
                "schema": "phase_ttc_track_followup_dev20_temporal_sequence_tokens_v1",
                "sequence_id": sequence_id,
                "sample_tokens": sequence_tokens,
                "source_media_sha256": payload["source_media_sha256"],
                "parent_tokens_sha256": base.sha256_file(output),
            },
        )
    return payload


def predict(raw: Path, eap_root: Path, output: Path) -> None:
    """Run the unchanged base replay, then add a temporal-wrapper scientific seal."""
    base.PROTOCOL = PROTOCOL
    base.DESIGN = DESIGN
    base.TOKENS = TOKENS
    base.INFERENCE_DIRECTORY = INFERENCE_DIRECTORY
    base.predict(raw, eap_root, output)
    generated_seal = output / "seal.json"
    base_seal = output / "base_seal.json"
    generated_seal.replace(base_seal)
    predictions = output / "predictions.json"
    base.save_json(
        generated_seal,
        {
            "artifact_type": "phase_ttc_track_followup_dev20_temporal_seal_v1",
            "predictions_sha256": base.sha256_file(predictions),
            "base_seal_sha256": base.sha256_file(base_seal),
            "temporal_runner_sha256": base.sha256_file(Path(__file__)),
            "protocol_sha256": base.sha256_file(PROTOCOL),
            "design_sha256": base.sha256_file(DESIGN),
            "tokens_sha256": base.sha256_file(TOKENS),
            "first_tokens_sha256": base.sha256_file(FIRST_TOKENS),
            "labels_opened": False,
        },
    )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI for metadata preparation and label-blind association replay."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "predict"))
    parser.add_argument("--eap", type=Path, default=Path(r"E:\eAP_dataset"))
    parser.add_argument("--garl", type=Path, default=Path(r"E:\GarlTTC_dataset"))
    parser.add_argument("--raw", type=Path, default=Path(r"E:\eAP_dataset"))
    parser.add_argument(
        "--out",
        type=Path,
        default=(
            ROOT
            / "artifacts/sota_20261121/detector/track_followup_dev20_temporal/association"
        ),
    )
    args = parser.parse_args(argv)
    if args.action == "prepare":
        build_tokens(args.eap / "data/train.parquet", args.garl / "data/train.parquet", TOKENS)
    else:
        predict(args.raw, args.eap, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
