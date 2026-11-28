from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from operational.detector.partition import (
    PILOT_SEQUENCE_IDS,
    TRAIN40_SEQUENCE_IDS,
    build_manifest,
    partition_sequence_ids,
    validate_manifest,
)

ROOT = Path(__file__).resolve().parents[2]
VERSIONED_MANIFEST = ROOT / "docs/sota_20261121/detector/PARTITION.json"
SOURCE = ROOT / "operational/detector/partition.py"
TRAIN40_ID_SOURCE = ROOT / "docs/sota_20261121/matched_outer/PROTOCOL.json"
PILOT_ID_SOURCE = ROOT / "docs/sota_20261121/per_object_events/predictions.json"


def test_partition_is_deterministic_under_input_reordering() -> None:
    forward = partition_sequence_ids(TRAIN40_SEQUENCE_IDS, PILOT_SEQUENCE_IDS)
    reverse = partition_sequence_ids(
        tuple(reversed(TRAIN40_SEQUENCE_IDS)), tuple(reversed(PILOT_SEQUENCE_IDS))
    )

    assert forward == reverse


def test_embedded_ids_equal_the_archived_identity_fields() -> None:
    outer = json.loads(TRAIN40_ID_SOURCE.read_text(encoding="utf-8"))["outer_design"]
    archived_universe = {
        sequence_id
        for fold in range(outer["folds"])
        for sequence_id in outer[f"fold_{fold}"]
    }
    pilot_schedule = json.loads(PILOT_ID_SOURCE.read_text(encoding="utf-8"))["schedule"]

    assert set(TRAIN40_SEQUENCE_IDS) == archived_universe
    assert set(PILOT_SEQUENCE_IDS) == set(pilot_schedule)


def test_partition_is_disjoint_exhaustive_32_8_and_keeps_pilot_in_development() -> None:
    partition = partition_sequence_ids(TRAIN40_SEQUENCE_IDS, PILOT_SEQUENCE_IDS)
    development = set(partition.development)
    sealed = set(partition.sealed)

    assert len(development) == 32
    assert len(sealed) == 8
    assert not development & sealed
    assert development | sealed == set(TRAIN40_SEQUENCE_IDS)
    assert set(PILOT_SEQUENCE_IDS) <= development


@pytest.mark.parametrize(
    ("universe", "pilot", "message"),
    [
        (("a", "a", "b"), ("a",), "duplicate sequence ID in universe"),
        (("a", "b", "c"), ("a", "a"), "duplicate pilot sequence ID"),
        (("a", "b", "c"), ("missing",), "pilot sequence outside universe"),
    ],
)
def test_partition_rejects_invalid_id_sets(
    universe: tuple[str, ...], pilot: tuple[str, ...], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        partition_sequence_ids(universe, pilot, sealed_count=1)


def test_versioned_manifest_is_exact_regeneration_and_self_validates() -> None:
    expected = build_manifest()
    actual = json.loads(VERSIONED_MANIFEST.read_text(encoding="utf-8"))

    assert actual == expected
    assert actual["identity_sources"] == [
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
    ]
    validate_manifest(actual)


def test_partition_implementation_has_no_dataset_or_media_dependencies() -> None:
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    imports = {
        alias.name.split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, (ast.Import, ast.ImportFrom))
        for alias in node.names
    }
    source = SOURCE.read_text(encoding="utf-8").lower()

    assert not imports & {"h5py", "numpy", "pandas", "pyarrow", "torch"}
    assert "events.h5" not in source
    assert "train.parquet" not in source

