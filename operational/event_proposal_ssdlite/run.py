"""Run and score the frozen causal RGB SSDLite proposal complement."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torchvision.models.detection import (
    ssdlite320_mobilenet_v3_large,
)

from e_jepa_ttc.rgb_port.data import TarFrameReader
from operational import per_object_events as pilot
from operational.detector.track_followup.run import _matched_predictions
from operational.detector.track_followup_dev20.run import save_json, sha256_file
from operational.event_proposal_ssdlite.selection import fuse, select_rgb

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs/sota_20261121/event_proposal_ssdlite"
PROTOCOL = DOCS / "PROTOCOL.json"
TOKENS = {
    "226": ROOT / "artifacts/sota_20261121/detector/track_followup_dev20/tokens.json",
    "264": ROOT
    / "artifacts/sota_20261121/detector/track_followup_dev20_temporal/tokens.json",
}
CARRY = {
    "226": ROOT
    / "artifacts/sota_20261121/event_detector_memory/panel226_blind/predictions.json",
    "264": ROOT
    / "artifacts/sota_20261121/event_detector_memory/panel264_blind/predictions.json",
}
EXPECTED = {"226": 226, "264": 264}


def _inputs(panel: str, weights: Path, media: Path) -> dict[str, str]:
    return {
        "protocol_sha256": sha256_file(PROTOCOL),
        "runner_sha256": sha256_file(Path(__file__)),
        "selection_sha256": sha256_file(Path(__file__).with_name("selection.py")),
        "weights_sha256": sha256_file(weights),
        "media_parquet_sha256": sha256_file(media),
        "tokens_sha256": sha256_file(TOKENS[panel]),
        "carry_predictions_sha256": sha256_file(CARRY[panel]),
    }


def _model(weights: Path) -> torch.nn.Module:
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    if protocol.get("status") != "frozen_before_reference_access":
        raise ValueError("SSDLite protocol is not frozen")
    if sha256_file(weights) != protocol["model"]["weights_sha256"]:
        raise ValueError("official SSDLite weights differ from frozen SHA")
    model = ssdlite320_mobilenet_v3_large(
        weights=None,
        weights_backbone=None,
        num_classes=91,
    )
    state = torch.load(weights, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    return model.eval()


def predict(
    panel: str, eap: Path, weights: Path, output: Path, media_path: Path
) -> None:
    """Produce and seal all target-free RGB proposals."""
    if output.exists():
        raise FileExistsError("choose a new SSDLite prediction directory")
    torch.set_num_threads(4)
    tokens = json.loads(TOKENS[panel].read_text(encoding="utf-8"))
    carry = json.loads(CARRY[panel].read_text(encoding="utf-8"))["frames"][
        "carry_previous"
    ]
    media = pd.read_parquet(
        media_path,
        columns=[
            "sequence_id",
            "rgb_shard_path",
            "rgb_member_path",
            "rgb_exposure_end_timestamp_us",
        ],
        filters=[("sequence_id", "in", tokens["sequence_ids"])],
    )
    by_sequence = {
        sequence: frame.sort_values("rgb_exposure_end_timestamp_us")
        for sequence, frame in media.groupby(media.sequence_id.astype(str))
    }
    model = _model(weights)
    reader = TarFrameReader(eap, max_open=4)
    frames: dict[str, dict[str, list[dict[str, object]]]] = {}
    sources: list[dict[str, object]] = []
    counts = {"carry_retained": 0, "rgb_selected": 0, "rgb_added": 0, "total": 0}
    ages: list[float] = []
    inference_seconds = 0.0
    try:
        for sequence in tokens["sequence_ids"]:
            rows = by_sequence[sequence]
            ends = rows.rgb_exposure_end_timestamp_us.to_numpy(np.int64)
            jobs: list[tuple[int, int, Any, np.ndarray]] = []
            for query, cutoff in tokens["calendar"][sequence][8:]:
                position = int(np.searchsorted(ends, int(cutoff), side="right") - 1)
                if position < 0:
                    raise ValueError(f"no completed RGB exposure for {sequence}/{cutoff}")
                source = rows.iloc[position]
                image = reader.read_uint8(
                    str(source.rgb_shard_path), str(source.rgb_member_path)
                )
                if image.shape != (720, 1280, 3) or image.dtype != np.uint8:
                    raise ValueError("RGB is not the shared 1280x720 uint8 frame")
                jobs.append((int(query), int(cutoff), source, image))
            frames[sequence] = {}
            for start in range(0, len(jobs), 4):
                batch = jobs[start : start + 4]
                tensors = [
                    torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))).float()
                    / 255.0
                    for _, _, _, image in batch
                ]
                began = time.perf_counter()
                with torch.inference_mode():
                    predictions = model(tensors)
                inference_seconds += time.perf_counter() - began
                for (query, cutoff, source, image), prediction in zip(
                    batch, predictions, strict=True
                ):
                    rgb = select_rgb(prediction)
                    mixed = fuse(carry[sequence][str(query)], rgb)
                    added = sum(
                        row.get("source") == "torchvision_ssdlite320_coco_v1"
                        for row in mixed
                    )
                    counts["carry_retained"] += len(mixed) - added
                    counts["rgb_selected"] += len(rgb)
                    counts["rgb_added"] += added
                    counts["total"] += len(mixed)
                    frames[sequence][str(query)] = mixed
                    age_ms = (cutoff - int(source.rgb_exposure_end_timestamp_us)) / 1000.0
                    ages.append(age_ms)
                    sources.append(
                        {
                            "sequence_id": sequence,
                            "query_timestamp_us": query,
                            "event_cutoff_us": cutoff,
                            "rgb_exposure_end_us": int(source.rgb_exposure_end_timestamp_us),
                            "age_ms": age_ms,
                            "rgb_shard_path": str(source.rgb_shard_path),
                            "rgb_member_path": str(source.rgb_member_path),
                            "decoded_rgb_sha256": hashlib.sha256(image.tobytes()).hexdigest(),
                        }
                    )
    finally:
        reader.close()
    output.mkdir(parents=True)
    predictions_path = output / "predictions.json"
    save_json(
        predictions_path,
        {
            "schema": "phase_ttc_ssdlite_rgb_proposals_v1",
            "panel": panel,
            "frames": frames,
            "rgb_sources": sources,
            "proposal_counts": counts,
            "rgb_age_ms_min_p50_p95_max": np.percentile(ages, [0, 50, 95, 100]).tolist(),
            "cpu_inference_seconds": inference_seconds,
            "references_opened": False,
            "ttc_emitted": False,
        },
    )
    save_json(
        output / "seal.json",
        {
            "schema": "phase_ttc_ssdlite_rgb_proposal_seal_v1",
            "panel": panel,
            "predictions_sha256": sha256_file(predictions_path),
            **_inputs(panel, weights, media_path),
            "references_opened": False,
        },
    )


def score(
    panel: str, weights: Path, media: Path, output: Path, garl: Path, report: Path
) -> None:
    """Verify the target-free seal, then score localization only."""
    predictions_path, seal_path = output / "predictions.json", output / "seal.json"
    seal = json.loads(seal_path.read_text(encoding="utf-8"))
    if seal.get("references_opened") is not False:
        raise ValueError("SSDLite seal does not attest closed references")
    expected = {
        "predictions_sha256": sha256_file(predictions_path),
        **_inputs(panel, weights, media),
    }
    if any(seal.get(key) != value for key, value in expected.items()):
        raise ValueError("SSDLite prediction seal mismatch")
    payload = json.loads(predictions_path.read_text(encoding="utf-8"))
    baseline = json.loads(CARRY[panel].read_text(encoding="utf-8"))["frames"][
        "carry_previous"
    ]
    tokens = json.loads(TOKENS[panel].read_text(encoding="utf-8"))
    truth = pilot.references(garl, {key: rows[8:] for key, rows in tokens["calendar"].items()})
    candidate_matches = _matched_predictions(payload["frames"], truth, 0.5)
    baseline_matches = _matched_predictions(baseline, truth, 0.5)
    candidate_keys, baseline_keys = set(candidate_matches), set(baseline_matches)
    objects = sum(len(rows) for ticks in truth.values() for rows in ticks.values())
    if objects != EXPECTED[panel]:
        raise ValueError("development denominator differs")
    result = {
        "schema": "phase_ttc_ssdlite_rgb_proposal_results_v1",
        "status": "complete_exposed_development_no_selection",
        "panel": panel,
        "objects": objects,
        "budget": 32,
        "localization_vs_live_carry": {
            "candidate_localized": len(candidate_keys),
            "baseline_localized": len(baseline_keys),
            "common": len(candidate_keys & baseline_keys),
            "gained": len(candidate_keys - baseline_keys),
            "lost": len(baseline_keys - candidate_keys),
            "candidate_unlocalized": objects - len(candidate_keys),
        },
        "proposal_counts": payload["proposal_counts"],
        "rgb_age_ms_min_p50_p95_max": payload["rgb_age_ms_min_p50_p95_max"],
        "cpu_inference_seconds": payload["cpu_inference_seconds"],
        "ttc": "not measured because no tracker/TTC head was run",
        "lineage": {"seal_sha256": sha256_file(seal_path), **expected},
        "claim_boundary": "exposed development only; no Test12, reserve, cloud, or Runpod",
    }
    report.mkdir(parents=True, exist_ok=True)
    save_json(report / f"RESULTS_{panel}.json", result)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("predict", "score"))
    parser.add_argument("--panel", choices=("226", "264"), required=True)
    parser.add_argument("--eap", type=Path, default=Path(r"E:\eAP_dataset"))
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--media", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--garl", type=Path, default=Path(r"E:\GarlTTC_dataset"))
    parser.add_argument("--report", type=Path, default=DOCS)
    args = parser.parse_args(argv)
    if args.action == "predict":
        predict(args.panel, args.eap, args.weights, args.out, args.media)
    else:
        score(args.panel, args.weights, args.media, args.out, args.garl, args.report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
