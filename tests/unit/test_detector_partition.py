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


def test_partition_is_deterministic_under_input_reordering() -> None:
    forward = partition_sequence_ids(TRAIN40_SEQUENCE_IDS, PILOT_SEQUENCE_IDS)
    reverse = partition_sequence_ids(
        tuple(reversed(TRAIN40_SEQUENCE_IDS)), tuple(reversed(PILOT_SEQUENCE_IDS))
    )

    assert forward == reverse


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

