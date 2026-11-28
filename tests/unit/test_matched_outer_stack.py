from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from operational.matched_outer.contracts import ContractError, cache_key
from operational.matched_outer.stack import (
    exact_identity_join,
    identity_digest,
    prepare_stack_inputs,
    score_five_folds,
)


def _protocol() -> dict[str, object]:
    return {
        "protocol_sha256": "p" * 64,
        "outer_design": {
            "folds": 5,
            "held_out_sequences_per_fold": 1,
            "training_sequences_per_fold": 4,
            "seeds": [7],
            **{f"fold_{fold}": [f"S{fold}"] for fold in range(5)},
        },
    }


def _write_table(
    root: Path,
    name: str,
    *,
    sequence: str,
    partition: str,
    training: list[str],
    evaluation: list[str],
    target: float | None,
    alias: str | None = None,
    weight: str = "a" * 64,
) -> tuple[Path, Path]:
    table = root / f"{name}.npz"
    values: dict[str, np.ndarray] = {
        "physical_query_id": np.asarray([f"q-{sequence}"]),
        "official_alias": np.asarray([alias or f"a-{sequence}"]),
        "sequence_id": np.asarray([sequence]),
        "query_timestamp_us": np.asarray([1000], dtype=np.int64),
        "features": np.asarray([[1.0, 2.0]], dtype=np.float32),
        "anchor": np.asarray([0.2], dtype=np.float32),
        "width_base": np.asarray([[0.0, 0.0]], dtype=np.float32),
    }
    if target is not None:
        values["target_ttc"] = np.asarray([target], dtype=np.float64)
    np.savez(table, **values)
    identity = identity_digest(values)
    manifest = {
        "schema": "matched_outer_stack_table_v1",
        "protocol_sha256": "p" * 64,
        "outer_fold": 0,
        "inner_fold_or_refit": partition,
        "seed": 7,
        "producer_component": "PHASE_RGB",
        "producer_weight_sha256": weight,
        "modality": "rgb",
        "history_budget_ms": 600,
        "training_sequences": training,
        "evaluation_sequences": evaluation,
        "identity_sha256": identity,
        "table_sha256": hashlib.sha256(table.read_bytes()).hexdigest(),
        "cache_key": cache_key("p" * 64, 0, partition, 7, weight, "rgb", 600),
    }
    manifest_path = root / f"{name}.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return table, manifest_path


def _valid_tables(tmp_path: Path) -> tuple[list[tuple[Path, Path]], tuple[Path, Path]]:
    inner = []
    for fold in range(1, 5):
        training = [f"S{i}" for i in range(1, 5) if i != fold]
        inner.append(
            _write_table(
                tmp_path,
                f"inner{fold}",
                sequence=f"S{fold}",
                partition=str(fold),
                training=training,
                evaluation=[f"S{fold}"],
                target=float(fold),
            )
        )
    outer = _write_table(
        tmp_path,
        "refit",
        sequence="S0",
        partition="refit",
        training=["S1", "S2", "S3", "S4"],
        evaluation=["S0"],
        target=None,
    )
    return inner, outer


def test_prepare_stack_inputs_accepts_four_inner_oof_tables_and_label_free_refit(
    tmp_path: Path,
) -> None:
    """Catches training the common head on outer rows or missing an inner partition."""
    inner, outer = _valid_tables(tmp_path)

    prepared = prepare_stack_inputs(
        inner,
        outer,
        protocol=_protocol(),
        outer_fold=0,
        seed=7,
        modality="rgb",
        history_budget_ms=600,
    )

    np.testing.assert_array_equal(prepared.train_sequence_id, ["S1", "S2", "S3", "S4"])
    np.testing.assert_array_equal(prepared.target_ttc, [1.0, 2.0, 3.0, 4.0])
    np.testing.assert_array_equal(prepared.outer_sequence_id, ["S0"])
    assert prepared.outer_labels_read is False
    assert len(prepared.cache_keys) == 5


def test_prepare_stack_inputs_rejects_outer_exposure(tmp_path: Path) -> None:
    """Catches a producer trained on the held-out outer sequence."""
    inner, outer = _valid_tables(tmp_path)
    manifest_path = inner[0][1]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["training_sequences"].append("S0")
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ContractError, match="outer exposure"):
        prepare_stack_inputs(inner, outer, protocol=_protocol(), outer_fold=0, seed=7)


def test_prepare_stack_inputs_rejects_shuffled_table_even_when_rows_are_same(
    tmp_path: Path,
) -> None:
    """Catches silently accepting reordered producer rows under the old identity binding."""
    inner, outer = _valid_tables(tmp_path)
    table, manifest = inner[0]
    with np.load(table, allow_pickle=False) as archive:
        values = {name: archive[name] for name in archive.files}
    for name in values:
        values[name] = np.concatenate((values[name], values[name]), axis=0)[::-1]
    values["physical_query_id"][0] = "q-shuffled"
    np.savez(table, **values)
    data = json.loads(manifest.read_text(encoding="utf-8"))
    data["table_sha256"] = hashlib.sha256(table.read_bytes()).hexdigest()
    manifest.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ContractError, match="identity order"):
        prepare_stack_inputs(inner, outer, protocol=_protocol(), outer_fold=0, seed=7)


def test_prepare_stack_inputs_rejects_wrong_cache_weight_binding(tmp_path: Path) -> None:
    """Catches reusing a cache whose key names a different producer weight."""
    inner, outer = _valid_tables(tmp_path)
    manifest_path = inner[0][1]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["producer_weight_sha256"] = "b" * 64
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ContractError, match="cache key"):
        prepare_stack_inputs(inner, outer, protocol=_protocol(), outer_fold=0, seed=7)


def test_prepare_stack_inputs_rejects_outer_table_with_labels(tmp_path: Path) -> None:
    """Catches accidental label access during exterior prediction generation."""
    inner, outer = _valid_tables(tmp_path)
    table, manifest = outer
    with np.load(table, allow_pickle=False) as archive:
        values = {name: archive[name] for name in archive.files}
    values["target_ttc"] = np.asarray([1.0])
    np.savez(table, **values)
    data = json.loads(manifest.read_text(encoding="utf-8"))
    data["table_sha256"] = hashlib.sha256(table.read_bytes()).hexdigest()
    data["identity_sha256"] = identity_digest(values)
    manifest.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ContractError, match="must not contain target"):
        prepare_stack_inputs(inner, outer, protocol=_protocol(), outer_fold=0, seed=7)


def test_exact_identity_join_rejects_incorrect_or_shuffled_ids() -> None:
    """Catches positional scoring against labels from the wrong query."""
    prediction = {
        "physical_query_id": np.asarray(["q1", "q2"]),
        "official_alias": np.asarray(["a1", "a2"]),
        "sequence_id": np.asarray(["S1", "S2"]),
        "query_timestamp_us": np.asarray([10, 20]),
    }
    labels = prediction | {"target_ttc": np.asarray([1.0, 2.0])}
    shuffled = {name: value[::-1] for name, value in labels.items()}
    wrong = labels | {"official_alias": np.asarray(["a1", "WRONG"])}

    with pytest.raises(ContractError, match="exact ordered identity"):
        exact_identity_join(prediction, shuffled)
    with pytest.raises(ContractError, match="exact ordered identity"):
        exact_identity_join(prediction, wrong)


def test_score_requires_all_five_folds_before_opening_labels(tmp_path: Path) -> None:
    """Catches inspecting exterior accuracy after only a subset of folds."""
    missing_labels = tmp_path / "labels-that-must-not-be-opened.npz"

    with pytest.raises(ContractError, match="exactly five"):
        score_five_folds([], missing_labels)


def test_score_canonicalizes_complete_fold_set_before_exact_label_join(tmp_path: Path) -> None:
    """Catches caller-order scoring and proves the five-fold label gate can complete."""
    prediction_paths: list[Path] = []
    label_parts: dict[str, list[np.ndarray]] = {
        name: [] for name in ("physical_query_id", "official_alias", "sequence_id")
    }
    label_parts["query_timestamp_us"] = []
    label_parts["target_ttc"] = []
    truth = np.asarray([1.0, 4.0, 8.0, -1.0], dtype=np.float64)
    for fold in range(5):
        identities = {
            "physical_query_id": np.asarray([f"q{fold}-{row}" for row in range(4)]),
            "official_alias": np.asarray([f"a{fold}-{row}" for row in range(4)]),
            "sequence_id": np.asarray([f"S{fold}"] * 4),
            "query_timestamp_us": np.arange(4, dtype=np.int64) + fold * 10,
        }
        path = tmp_path / f"fold{fold}.npz"
        np.savez(
            path,
            **identities,
            outer_fold=np.full(4, fold, dtype=np.int64),
            ttc=truth,
            location=np.zeros(4),
            phase=np.zeros(4),
        )
        receipt = {
            "schema": "matched_outer_stack_prediction_v1",
            "protocol_sha256": "p" * 64,
            "outer_fold": fold,
            "rows": 4,
            "identity_sha256": identity_digest(identities),
            "prediction_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "outer_labels_read": False,
        }
        path.with_suffix(".receipt.json").write_text(json.dumps(receipt), encoding="utf-8")
        prediction_paths.append(path)
        for name, values in identities.items():
            label_parts[name].append(values)
        label_parts["target_ttc"].append(truth)
    labels = tmp_path / "labels.npz"
    np.savez(labels, **{name: np.concatenate(parts) for name, parts in label_parts.items()})

    result = score_five_folds(prediction_paths[::-1], labels)

    assert result["status"] == "five_folds_scored"
    assert result["rows"] == 20
    assert result["metrics"]["overall_MiD"] == pytest.approx(0.0)
