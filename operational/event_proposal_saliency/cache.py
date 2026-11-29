"""Derive a physically label-free raster cache from the historical detector archives."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from operational.detector.track_followup_dev20.run import save_json, sha256_file

SCHEMA = "phase_ttc_label_free_event_raster_cache_v1"


def derive(source: Path, output: Path, tokens_path: Path) -> None:
    """Copy only causal images/times/ends; the label member is never indexed or written."""
    if output.exists():
        raise FileExistsError("choose a new label-free cache directory")
    tokens = json.loads(tokens_path.read_text(encoding="utf-8"))
    output.mkdir(parents=True)
    sources: dict[str, str] = {}
    outputs: dict[str, str] = {}
    for sequence in tokens["sequence_ids"]:
        source_path = source / f"{sequence}.npz"
        with np.load(source_path) as archive:
            members = set(archive.files)
            if not {"images", "times", "ends"}.issubset(members):
                raise ValueError(f"required causal members missing for {sequence}")
            images = archive["images"]
            times = archive["times"]
            ends = archive["ends"]
        destination = output / f"{sequence}.npz"
        np.savez_compressed(destination, images=images, times=times, ends=ends)
        with np.load(destination) as check:
            if set(check.files) != {"images", "times", "ends"}:
                raise ValueError("derived archive contains an undeclared member")
        sources[source_path.name] = sha256_file(source_path)
        outputs[destination.name] = sha256_file(destination)
    save_json(
        output / "receipt.json",
        {
            "schema": SCHEMA,
            "tokens_sha256": sha256_file(tokens_path),
            "extractor_sha256": sha256_file(Path(__file__)),
            "source_archive_members_may_include_boxes": True,
            "source_member_boxes_indexed": False,
            "excluded_members": ["boxes"],
            "written_members": ["images", "times", "ends"],
            "labels_opened": False,
            "raster": {
                "source": "causal 40ms event window ending at event-clock ends",
                "channels": "polarity_nonpositive_then_positive",
                "transform": "clip(log1p(count)*40,0,255)",
                "shape": [2, 180, 320],
                "dtype": "uint8",
                "native_frame": [720, 1280],
                "spatial_downsample": 4,
            },
            "source_npz_sha256": sources,
            "derived_npz_sha256": outputs,
        },
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tokens", type=Path, required=True)
    args = parser.parse_args(argv)
    derive(args.source, args.output, args.tokens)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
