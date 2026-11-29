"""Freeze the sole SSDLite proposal protocol with an actual UTC timestamp."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

from operational.detector.track_followup_dev20.run import save_json, sha256_file
from operational.event_proposal_ssdlite import selection

ROOT = Path(__file__).resolve().parents[2]


def freeze(output: Path, weights: Path, media: Path) -> None:
    """Write the immutable pre-reference contract once."""
    if output.exists():
        raise FileExistsError("proposal protocol already exists")
    save_json(
        output,
        {
            "schema": "phase_ttc_ssdlite_rgb_proposal_protocol_v1",
            "status": "frozen_before_reference_access",
            "frozen_at_utc": datetime.now(UTC).isoformat(),
            "model": {
                "builder": "torchvision.models.detection.ssdlite320_mobilenet_v3_large",
                "weights_enum": "SSDLite320_MobileNet_V3_Large_Weights.COCO_V1",
                "weights_url": "https://download.pytorch.org/models/ssdlite320_mobilenet_v3_large_coco-a79551df.pth",
                "weights_sha256": sha256_file(weights),
                "weights_bytes": weights.stat().st_size,
                "torch": version("torch"),
                "torchvision": version("torchvision"),
                "device": "cpu",
                "torch_threads": 4,
            },
            "fusion": {
                "budget": selection.MAX_PROPOSALS,
                "carry_quota": selection.CARRY_QUOTA,
                "rgb_quota": selection.RGB_QUOTA,
                "rgb_score_threshold": selection.RGB_SCORE_THRESHOLD,
                "road_user_coco_labels": sorted(selection.ROAD_USER_LABELS),
                "cross_source_iou_suppression": selection.CROSS_SOURCE_IOU,
                "carry_order": "live producer emission order",
                "rgb_order": "official model descending score order",
            },
            "causality": {
                "rgb_rule": "latest exposure_end_timestamp_us <= event acquisition cutoff",
                "frame_availability_approximation": "available immediately at exposure end",
                "score_calibration": "none; COCO confidence is uncalibrated on eAP",
                "input_geometry": [720, 1280, 3],
                "output_coordinates": "1280x720 xyxy half-open pixels; identity mapping",
            },
            "evaluation": {
                "panels": [226, 264],
                "baseline": "same live carry_previous frames",
                "iou": 0.5,
                "ttc": "not evaluated; tracker and TTC head are not run",
                "selection_after_scoring": False,
            },
            "lineage": {
                "selection_sha256": sha256_file(Path(selection.__file__)),
                "freezer_sha256": sha256_file(Path(__file__)),
                "media_parquet_sha256": sha256_file(media),
            },
            "claim_boundary": "exposed development only; no Test12, reserve, cloud, or Runpod",
        },
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--media", type=Path, required=True)
    args = parser.parse_args(argv)
    freeze(args.output, args.weights, args.media)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
