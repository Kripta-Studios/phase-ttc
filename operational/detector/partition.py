"""Deterministic TRAIN40 development/sealed partition using sequence IDs only."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROTOCOL_ID = "PHASE_TTC_WP7_PARTITION_V1_20261128"
RANK_NAMESPACE = f"{PROTOCOL_ID}:sealed-rank"
SEALED_COUNT = 8

TRAIN40_SEQUENCE_IDS = (
    "2JkLL5W891",
    "2Y46OkK3ff",
    "2cyv0Oedzg",
    "34K84TaN11",
    "5ilM1PX2vz",
    "6WCDpro5rE",
    "6h5yRW2LGc",
    "8SdieOgbva",
    "8mNnrXjpVB",
    "9ITOs4twfk",
    "A1Nhv0KtmL",
    "ClXqVoZOFu",
    "CzyQ8HKP6X",
    "DGqicHUGWb",
    "EllUE6bwVp",
    "EuFGqTcqIz",
    "GjMYZjmSQb",
    "JaGC4Q9pgU",
    "L36QTEoVkB",
    "LMHPShQkaU",
    "OBneIVg4Cw",
    "OYgB6RGWcq",
    "Po6ePjWYAz",
    "VLA3oBKFyX",
    "WbCh1DRerJ",
    "Z30i8WuL2N",
    "eX8t2nGd6O",
    "mHGFBekt7X",
    "nRcwUlHyAd",
    "pBqGOb2vYq",
    "pakWgyPNTL",
    "pzJcg1OCfc",
    "q2k6O0X6JY",
    "qGsgzl4Q8B",
    "qoohcdtLDH",
    "rhYxPcU29n",
    "t79dBxj1WS",
    "vWp9XNYQ9V",
    "wE9MZUmiJP",
    "xkiVthsGwf",
)

PILOT_SEQUENCE_IDS = (
    "2JkLL5W891",
    "2cyv0Oedzg",
    "A1Nhv0KtmL",
    "LMHPShQkaU",
    "OBneIVg4Cw",
    "Z30i8WuL2N",
    "eX8t2nGd6O",
    "pakWgyPNTL",
    "pzJcg1OCfc",
    "q2k6O0X6JY",
    "qoohcdtLDH",
    "t79dBxj1WS",
)


@dataclass(frozen=True)
class SequencePartition:
    """Sequence-level development and sealed blocks."""

    development: tuple[str, ...]
    sealed: tuple[str, ...]
    rank_sha256: dict[str, str]


def _unique_ids(values: Sequence[str], label: str) -> tuple[str, ...]:
    ids = tuple(values)
    if any(not value for value in ids):
        raise ValueError(f"empty sequence ID in {label}")
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate {label}")
    return ids


def _rank(sequence_id: str, namespace: str) -> str:
    return hashlib.sha256(f"{namespace}\0{sequence_id}".encode()).hexdigest()


def partition_sequence_ids(
    universe: Sequence[str],
    mandatory_development: Sequence[str],
    *,
    sealed_count: int = SEALED_COUNT,
    namespace: str = RANK_NAMESPACE,
) -> SequencePartition:
    """Select a sealed block without consulting sequence content or annotations."""
    sequence_ids = _unique_ids(universe, "sequence ID in universe")
    pilot_ids = _unique_ids(mandatory_development, "pilot sequence ID")
    unknown = set(pilot_ids) - set(sequence_ids)
    if unknown:
        raise ValueError("pilot sequence outside universe")
    eligible = set(sequence_ids) - set(pilot_ids)
    if sealed_count < 1 or sealed_count > len(eligible):
        raise ValueError("sealed_count must fit the non-pilot sequence population")
    ranks = {sequence_id: _rank(sequence_id, namespace) for sequence_id in sequence_ids}
    sealed = tuple(
        sorted(eligible, key=lambda sequence_id: (ranks[sequence_id], sequence_id))[:sealed_count]
    )
    development = tuple(sorted(set(sequence_ids) - set(sealed)))
    return SequencePartition(development=development, sealed=sealed, rank_sha256=ranks)


def _canonical_bytes(value: Mapping[str, Any]) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def build_manifest() -> dict[str, Any]:
    """Build the versioned WP7 step-0 manifest from embedded sequence identities."""
    partition = partition_sequence_ids(TRAIN40_SEQUENCE_IDS, PILOT_SEQUENCE_IDS)
    manifest: dict[str, Any] = {
        "artifact_type": "phase_ttc_wp7_sequence_partition_v1",
        "protocol_id": PROTOCOL_ID,
        "status": "frozen_before_detector_training",
        "population": "eAP TRAIN40 sequence identities only",
        "identity_sources": [
            {
                "path": "docs/sota_20261121/matched_outer/PROTOCOL.json",
                "sha256": "c5a6260e033760909834dcc32ffe3bbefda480087c640f4fc8198c1785a76508",
                "field": "outer_design.fold_0..fold_4",
            },
            {
                "path": "docs/sota_20261121/per_object_events/predictions.json",
                "sha256": "bb319566a37e04d78a918729eeb2bd97091ccefda914c72749b4ff62ae0ef5d8",
                "field": "schedule keys only",
            },
        ],
        "selection": {
            "namespace": RANK_NAMESPACE,
            "rule": (
                "Exclude the 12 historical pilot IDs from sealed eligibility; rank every "
                "remaining ID by SHA256(namespace + NUL + sequence_id), then take the first 8."
            ),
            "content_or_label_fields_read": [],
            "sealed_count": SEALED_COUNT,
        },
        "counts": {"universe": 40, "development": 32, "sealed": 8, "pilot": 12},
        "pilot_sequence_ids": list(PILOT_SEQUENCE_IDS),
        "development_sequence_ids": list(partition.development),
        "sealed_sequence_ids": list(partition.sealed),
        "rank_sha256": dict(sorted(partition.rank_sha256.items())),
        "scope": {
            "sealed_use": (
                "No media, annotations, targets, or metrics until the one-time WP8 evaluation."
            ),
            "development_status": (
                "Historically exposed TRAIN40 development; prior experiments and the pilot used "
                "parts of this population."
            ),
            "claim_boundary": (
                "This internal holdout is not a new independent cohort and cannot establish "
                "external generalization."
            ),
        },
        "regenerate": "python -m operational.detector.partition --output <path>",
    }
    manifest["manifest_sha256"] = hashlib.sha256(_canonical_bytes(manifest)).hexdigest()
    return manifest


def validate_manifest(manifest: Mapping[str, Any]) -> None:
    """Reject a manifest that differs from the frozen identity-only construction."""
    received = dict(manifest)
    digest = received.pop("manifest_sha256", None)
    if digest != hashlib.sha256(_canonical_bytes(received)).hexdigest():
        raise ValueError("manifest SHA-256 mismatch")
    if dict(manifest) != build_manifest():
        raise ValueError("manifest differs from frozen WP7 partition")


def main(argv: Sequence[str] | None = None) -> int:
    """Write the reproducible identity-only partition manifest."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    payload = json.dumps(build_manifest(), indent=2, ensure_ascii=False) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(payload, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
