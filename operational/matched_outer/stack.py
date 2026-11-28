"""Leakage-closed common-head stacking for the matched outer comparison.

Generation consumes four inner OOF feature tables with labels and one label-free
outer-refit table.  Scoring is deliberately a separate entry point that refuses
to open labels until all five exterior folds are present.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from operational.phase_geometry.metrics import (
    band_index,
    bootstrap_overall,
    json_safe,
    row_mid,
    summarize,
    ttc_to_phase,
)
from operational.phase_geometry.weights import band_mass

from .contracts import ContractError, cache_key, load_frozen_protocol

IDENTITY_FIELDS = (
    "physical_query_id",
    "official_alias",
    "sequence_id",
    "query_timestamp_us",
)
TABLE_FIELDS = (*IDENTITY_FIELDS, "features", "anchor", "width_base")
TABLE_SCHEMA = "matched_outer_stack_table_v1"
PREDICTION_SCHEMA = "matched_outer_stack_prediction_v1"


def _npz(path: Path) -> dict[str, NDArray[Any]]:
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def _sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def identity_digest(table: dict[str, NDArray[Any]]) -> str:
    """Hash ordered query identity independently of feature bytes."""
    missing = [name for name in IDENTITY_FIELDS if name not in table]
    if missing:
        raise ContractError(f"table misses identity fields: {missing}")
    lengths = {len(np.asarray(table[name])) for name in IDENTITY_FIELDS}
    if len(lengths) != 1:
        raise ContractError("identity columns have different lengths")
    digest = hashlib.sha256()
    for row in zip(*(np.asarray(table[name]) for name in IDENTITY_FIELDS), strict=True):
        payload = [str(value) for value in row]
        digest.update(json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode())
        digest.update(b"\n")
    return digest.hexdigest()


def exact_identity_join(
    prediction: dict[str, NDArray[Any]], labels: dict[str, NDArray[Any]]
) -> NDArray[np.float64]:
    """Return labels only when every ordered identity column is exactly equal."""
    if "target_ttc" not in labels:
        raise ContractError("label table has no target_ttc")
    for name in IDENTITY_FIELDS:
        if (
            name not in prediction
            or name not in labels
            or not np.array_equal(np.asarray(prediction[name]), np.asarray(labels[name]))
        ):
            raise ContractError(f"labels do not have exact ordered identity for {name}")
    target = np.asarray(labels["target_ttc"], dtype=np.float64)
    if (
        len(target) != len(np.asarray(prediction[IDENTITY_FIELDS[0]]))
        or not np.isfinite(target).all()
    ):
        raise ContractError("label target length or finiteness is invalid")
    return target


@dataclass(frozen=True)
class PreparedStackInputs:
    """Validated tensors and lineage needed for one common-head exterior refit."""

    train_features: NDArray[np.float32]
    train_anchor: NDArray[np.float32]
    train_width_base: NDArray[np.float32]
    target_ttc: NDArray[np.float64]
    train_sequence_id: NDArray[Any]
    outer_features: NDArray[np.float32]
    outer_anchor: NDArray[np.float32]
    outer_width_base: NDArray[np.float32]
    outer_identity: dict[str, NDArray[Any]]
    outer_sequence_id: NDArray[Any]
    cache_keys: tuple[str, ...]
    producer_weight_sha256: tuple[str, ...]
    producer_component: str
    protocol_id: str
    protocol_sha256: str
    freeze_receipt_sha256: str
    outer_fold: int
    seed: int
    modality: str
    history_budget_ms: int
    outer_labels_read: bool = False


def _outer_sets(protocol: dict[str, Any], outer_fold: int) -> tuple[set[str], set[str]]:
    design = protocol["outer_design"]
    folds = int(design["folds"])
    if outer_fold < 0 or outer_fold >= folds:
        raise ContractError(f"unknown outer fold {outer_fold}")
    held = set(map(str, design[f"fold_{outer_fold}"]))
    all_sequences = {str(sequence) for fold in range(folds) for sequence in design[f"fold_{fold}"]}
    return held, all_sequences - held


def _load_bound_table(
    pair: tuple[Path, Path],
    *,
    protocol: dict[str, Any],
    outer_fold: int,
    seed: int,
    modality: str,
    history_budget_ms: int,
    require_target: bool,
) -> tuple[dict[str, NDArray[Any]], dict[str, Any]]:
    table_path, manifest_path = pair
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    table = _npz(table_path)
    if manifest.get("schema") != TABLE_SCHEMA:
        raise ContractError(f"{manifest_path.name}: wrong table schema")
    if manifest.get("protocol_sha256") != protocol.get("protocol_sha256"):
        raise ContractError(f"{manifest_path.name}: protocol identity mismatch")
    if int(manifest.get("outer_fold", -1)) != outer_fold:
        raise ContractError(f"{manifest_path.name}: outer fold mismatch")
    if int(manifest.get("seed", -1)) != seed:
        raise ContractError(f"{manifest_path.name}: seed mismatch")
    if manifest.get("modality") != modality:
        raise ContractError(f"{manifest_path.name}: modality mismatch")
    if int(manifest.get("history_budget_ms", -1)) != history_budget_ms:
        raise ContractError(f"{manifest_path.name}: history budget mismatch")
    missing = [name for name in TABLE_FIELDS if name not in table]
    if missing:
        raise ContractError(f"{table_path.name}: missing fields {missing}")
    rows = len(table[IDENTITY_FIELDS[0]])
    if any(len(np.asarray(table[name])) != rows for name in TABLE_FIELDS):
        raise ContractError(f"{table_path.name}: columns have inconsistent row counts")
    if rows == 0 or np.asarray(table["features"]).ndim != 2:
        raise ContractError(f"{table_path.name}: empty or non-matrix features")
    if np.asarray(table["width_base"]).shape != (rows, 2):
        raise ContractError(f"{table_path.name}: width_base must be [N,2]")
    if require_target and "target_ttc" not in table:
        raise ContractError(f"{table_path.name}: inner OOF table has no target")
    if not require_target and "target_ttc" in table:
        raise ContractError(f"{table_path.name}: outer refit table must not contain target")
    numeric_fields = ("features", "anchor", "width_base")
    if any(
        not np.isfinite(np.asarray(table[name], dtype=np.float64)).all() for name in numeric_fields
    ):
        raise ContractError(f"{table_path.name}: producer tensors must be finite")
    if require_target:
        target = np.asarray(table["target_ttc"], dtype=np.float64)
        if target.shape != (rows,) or not np.isfinite(target).all():
            raise ContractError(f"{table_path.name}: target must be one finite value per row")
    if manifest.get("table_sha256") != _sha256(table_path):
        raise ContractError(f"{table_path.name}: table SHA-256 mismatch")
    if manifest.get("identity_sha256") != identity_digest(table):
        raise ContractError(f"{table_path.name}: identity order differs from manifest")
    weight = str(manifest.get("producer_weight_sha256", ""))
    if len(weight) != 64 or any(char not in "0123456789abcdef" for char in weight):
        raise ContractError(f"{manifest_path.name}: invalid producer weight SHA-256")
    partition = str(manifest.get("inner_fold_or_refit", ""))
    expected_key = cache_key(
        str(protocol["protocol_sha256"]),
        outer_fold,
        partition,
        seed,
        weight,
        modality,
        history_budget_ms,
    )
    if manifest.get("cache_key") != expected_key:
        raise ContractError(f"{manifest_path.name}: cache key does not bind producer weight")
    physical = np.asarray(table["physical_query_id"]).astype(str)
    aliases = np.asarray(table["official_alias"]).astype(str)
    if len(set(physical.tolist())) != rows or len(set(aliases.tolist())) != rows:
        raise ContractError(f"{table_path.name}: duplicate physical query or official alias")
    return table, manifest


def prepare_stack_inputs(
    inner_tables: list[tuple[Path, Path]],
    outer_table: tuple[Path, Path],
    *,
    protocol: dict[str, Any],
    outer_fold: int,
    seed: int,
    modality: str = "rgb",
    history_budget_ms: int = 600,
) -> PreparedStackInputs:
    """Validate partitions/lineage and assemble four OOF tables plus refit exterior."""
    if len(inner_tables) != 4:
        raise ContractError("common stacking requires exactly four inner OOF tables")
    held, outer_train = _outer_sets(protocol, outer_fold)
    loaded_inner = [
        _load_bound_table(
            pair,
            protocol=protocol,
            outer_fold=outer_fold,
            seed=seed,
            modality=modality,
            history_budget_ms=history_budget_ms,
            require_target=True,
        )
        for pair in inner_tables
    ]
    outer, outer_manifest = _load_bound_table(
        outer_table,
        protocol=protocol,
        outer_fold=outer_fold,
        seed=seed,
        modality=modality,
        history_budget_ms=history_budget_ms,
        require_target=False,
    )
    partitions = [str(manifest["inner_fold_or_refit"]) for _, manifest in loaded_inner]
    if "refit" in partitions or len(set(partitions)) != 4:
        raise ContractError("inner partitions must be four distinct non-refit identities")
    if str(outer_manifest.get("inner_fold_or_refit")) != "refit":
        raise ContractError("outer table must use the refit partition")

    evaluation_union: set[str] = set()
    seen_queries: set[str] = set()
    feature_widths: set[int] = set()
    components: set[str] = set()
    for table, manifest in loaded_inner:
        evaluation = set(map(str, manifest.get("evaluation_sequences", [])))
        training = set(map(str, manifest.get("training_sequences", [])))
        table_sequences = set(np.asarray(table["sequence_id"]).astype(str).tolist())
        if training & held:
            raise ContractError(f"outer exposure in producer training: {sorted(training & held)}")
        if evaluation & held:
            raise ContractError(f"outer exposure in inner evaluation: {sorted(evaluation & held)}")
        if evaluation_union & evaluation:
            raise ContractError("inner evaluation partitions overlap")
        if table_sequences != evaluation:
            raise ContractError("inner table rows do not match its evaluation partition")
        if training != outer_train - evaluation:
            raise ContractError(
                "inner producer training partition is not outer-train minus validation"
            )
        evaluation_union |= evaluation
        physical = set(np.asarray(table["physical_query_id"]).astype(str).tolist())
        if seen_queries & physical:
            raise ContractError("inner OOF tables duplicate physical queries")
        seen_queries |= physical
        feature_widths.add(int(np.asarray(table["features"]).shape[1]))
        components.add(str(manifest.get("producer_component", "")))
    if evaluation_union != outer_train:
        raise ContractError(
            "four inner evaluation partitions do not cover outer training sequences"
        )

    outer_training = set(map(str, outer_manifest.get("training_sequences", [])))
    outer_evaluation = set(map(str, outer_manifest.get("evaluation_sequences", [])))
    outer_sequences = set(np.asarray(outer["sequence_id"]).astype(str).tolist())
    if outer_training & held:
        raise ContractError(
            f"outer exposure in refit producer training: {sorted(outer_training & held)}"
        )
    if outer_training != outer_train or outer_evaluation != held or outer_sequences != held:
        raise ContractError("refit producer partition does not match frozen outer split")
    if seen_queries & set(np.asarray(outer["physical_query_id"]).astype(str).tolist()):
        raise ContractError("inner and outer physical query identities overlap")
    feature_widths.add(int(np.asarray(outer["features"]).shape[1]))
    components.add(str(outer_manifest.get("producer_component", "")))
    if len(feature_widths) != 1:
        raise ContractError("producer feature width changes across inner/refit tables")
    if len(components) != 1 or not next(iter(components)):
        raise ContractError("producer component identity changes across inner/refit tables")

    train_tables = [table for table, _ in loaded_inner]
    manifests = [manifest for _, manifest in loaded_inner] + [outer_manifest]
    outer_identity = {name: np.asarray(outer[name]).copy() for name in IDENTITY_FIELDS}
    return PreparedStackInputs(
        train_features=np.concatenate(
            [np.asarray(t["features"], np.float32) for t in train_tables]
        ),
        train_anchor=np.concatenate([np.asarray(t["anchor"], np.float32) for t in train_tables]),
        train_width_base=np.concatenate(
            [np.asarray(t["width_base"], np.float32) for t in train_tables]
        ),
        target_ttc=np.concatenate([np.asarray(t["target_ttc"], np.float64) for t in train_tables]),
        train_sequence_id=np.concatenate(
            [np.asarray(t["sequence_id"]).astype(str) for t in train_tables]
        ),
        outer_features=np.asarray(outer["features"], np.float32),
        outer_anchor=np.asarray(outer["anchor"], np.float32),
        outer_width_base=np.asarray(outer["width_base"], np.float32),
        outer_identity=outer_identity,
        outer_sequence_id=np.asarray(outer["sequence_id"]).astype(str),
        cache_keys=tuple(str(manifest["cache_key"]) for manifest in manifests),
        producer_weight_sha256=tuple(
            str(manifest["producer_weight_sha256"]) for manifest in manifests
        ),
        producer_component=next(iter(components)),
        protocol_id=str(protocol.get("protocol_id", "")),
        protocol_sha256=str(protocol["protocol_sha256"]),
        freeze_receipt_sha256=str(protocol.get("freeze_receipt_sha256", "")),
        outer_fold=outer_fold,
        seed=seed,
        modality=modality,
        history_budget_ms=history_budget_ms,
    )


def generate_outer_predictions(
    prepared: PreparedStackInputs,
    output: Path,
    *,
    updates: int | None = None,
    arm: str | None = None,
) -> dict[str, Any]:
    """Fit the common head on inner OOF rows and predict outer rows without labels."""
    import torch

    from operational.phase_geometry.heads import fit_head, parameter_count, predict_head

    if prepared.outer_labels_read:
        raise ContractError("outer labels were exposed before prediction generation")
    comparison_arm = prepared.producer_component if arm is None else arm
    if not comparison_arm:
        raise ContractError("comparison arm must be non-empty")
    mass = band_mass(prepared.target_ttc)
    fit = fit_head(
        prepared.train_features,
        prepared.train_anchor,
        prepared.train_width_base,
        ttc_to_phase(prepared.target_ttc).astype(np.float32),
        mass,
        seed=prepared.seed,
        updates=updates,
    )
    prediction = predict_head(
        fit.state_dict,
        prepared.outer_features,
        prepared.outer_anchor,
        prepared.outer_width_base,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    weight_path = output.with_suffix(".head.pt")
    torch.save(fit.state_dict, weight_path)
    head_hash = _sha256(weight_path)
    np.savez_compressed(
        output,
        **prepared.outer_identity,
        outer_fold=np.full(len(prepared.outer_sequence_id), prepared.outer_fold, np.int64),
        ttc=prediction["ttc"],
        location=prediction["location"],
        phase=prediction["phase"],
    )
    receipt = {
        "schema": PREDICTION_SCHEMA,
        "protocol_id": prepared.protocol_id,
        "protocol_sha256": prepared.protocol_sha256,
        "freeze_receipt_sha256": prepared.freeze_receipt_sha256,
        "outer_fold": prepared.outer_fold,
        "seed": prepared.seed,
        "arm": comparison_arm,
        "producer_component": prepared.producer_component,
        "modality": prepared.modality,
        "history_budget_ms": prepared.history_budget_ms,
        "producer_weight_sha256": list(prepared.producer_weight_sha256),
        "input_cache_keys": list(prepared.cache_keys),
        "head_weight_sha256": head_hash,
        "head_cache_key": cache_key(
            prepared.protocol_sha256,
            prepared.outer_fold,
            "refit",
            prepared.seed,
            head_hash,
            f"{prepared.modality}+common_head",
            prepared.history_budget_ms,
        ),
        "training_sequences": sorted(set(prepared.train_sequence_id.tolist())),
        "outer_sequences": sorted(set(prepared.outer_sequence_id.tolist())),
        "rows": len(prepared.outer_sequence_id),
        "identity_sha256": identity_digest(prepared.outer_identity),
        "parameters": parameter_count(prepared.train_features.shape[1]),
        "updates": fit.updates,
        "prediction_sha256": _sha256(output),
        "weight_path": weight_path.as_posix(),
        "outer_labels_read": False,
        "score_computed": False,
    }
    receipt_path = output.with_suffix(".receipt.json")
    receipt_path.write_text(
        json.dumps(json_safe(receipt), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return receipt


def score_five_folds(
    prediction_paths: list[Path],
    label_path: Path,
    output: Path | None = None,
    *,
    protocol_path: Path = Path("docs/sota_20261121/matched_outer/PROTOCOL.json"),
    freeze_receipt_path: Path = Path("docs/sota_20261121/matched_outer/FREEZE_RECEIPT.json"),
    evidence_index_path: Path | None = Path("docs/sota_20261121/matched_outer/EVIDENCE_INDEX.json"),
) -> dict[str, Any]:
    """Score only a complete five-fold prediction set against an explicit label table."""
    if len(prediction_paths) != 5:
        raise ContractError("scoring requires exactly five exterior prediction folds")
    protocol = load_frozen_protocol(protocol_path, freeze_receipt_path)
    design = protocol["outer_design"]
    if int(design["folds"]) != 5:
        raise ContractError("scoring requires the frozen five-fold outer protocol")
    if (
        protocol.get("protocol_id") == "PHASE_TTC_MATCHED_OUTER_V1_20261121"
        and int(design["held_out_sequences_per_fold"]) != 8
    ):
        raise ContractError("frozen matched-outer protocol must retain eight sequences per fold")
    all_sequences = {str(sequence) for fold in range(5) for sequence in design[f"fold_{fold}"]}
    expected_rows: int | None = None
    aliases_expected: int | None = None
    evidence_hash: str | None = None
    if evidence_index_path is not None:
        evidence = json.loads(evidence_index_path.read_text(encoding="utf-8"))
        if evidence.get("protocol_sha256") != protocol["protocol_sha256"]:
            raise ContractError("evidence index is not bound to the frozen protocol")
        validation = evidence.get("query_contract_validation", {})
        if validation.get("status") != "pass":
            raise ContractError("evidence index query universe did not pass validation")
        expected_rows = int(validation.get("physical_queries", -1))
        aliases_expected = int(validation.get("aliases", -1))
        if expected_rows <= 0 or aliases_expected < 0:
            raise ContractError("evidence index has no valid expected universe")
        evidence_hash = _sha256(evidence_index_path)
    loaded: list[tuple[int, dict[str, NDArray[Any]]]] = []
    folds: set[int] = set()
    metadata: dict[str, set[Any]] = {
        name: set()
        for name in ("seed", "modality", "history_budget_ms", "producer_component", "arm")
    }
    for path in prediction_paths:
        receipt_path = path.with_suffix(".receipt.json")
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        if (
            receipt.get("schema") != PREDICTION_SCHEMA
            or receipt.get("outer_labels_read") is not False
        ):
            raise ContractError(f"{path.name}: invalid label-free prediction receipt")
        if receipt.get("prediction_sha256") != _sha256(path):
            raise ContractError(f"{path.name}: prediction SHA-256 mismatch")
        if (
            receipt.get("protocol_id") != protocol.get("protocol_id")
            or receipt.get("protocol_sha256") != protocol.get("protocol_sha256")
            or receipt.get("freeze_receipt_sha256") != protocol.get("freeze_receipt_sha256")
        ):
            raise ContractError(f"{path.name}: frozen protocol receipt mismatch")
        for name in metadata:
            value = receipt.get(name)
            if value is None or value == "":
                raise ContractError(f"{path.name}: receipt misses {name} metadata")
            metadata[name].add(value)
        fold = int(receipt.get("outer_fold", -1))
        if fold in folds:
            raise ContractError("duplicate exterior fold in prediction set")
        folds.add(fold)
        if fold not in range(5):
            raise ContractError(f"{path.name}: invalid exterior fold {fold}")
        expected_outer = set(map(str, design[f"fold_{fold}"]))
        expected_training = all_sequences - expected_outer
        if set(map(str, receipt.get("outer_sequences", []))) != expected_outer:
            raise ContractError(f"{path.name}: outer sequences do not match frozen fold {fold}")
        if set(map(str, receipt.get("training_sequences", []))) != expected_training:
            raise ContractError(f"{path.name}: training sequences do not match frozen fold {fold}")
        if (
            len(receipt.get("input_cache_keys", [])) != 5
            or len(receipt.get("producer_weight_sha256", [])) != 5
        ):
            raise ContractError(f"{path.name}: incomplete common-head input lineage")
        table = _npz(path)
        if "target_ttc" in table:
            raise ContractError(f"{path.name}: prediction artifact contains labels")
        missing = [name for name in (*IDENTITY_FIELDS, "ttc", "outer_fold") if name not in table]
        if missing:
            raise ContractError(f"{path.name}: prediction fields missing {missing}")
        rows = len(np.asarray(table["ttc"]))
        if rows == 0:
            raise ContractError(f"{path.name}: exterior fold is empty")
        if int(receipt.get("rows", -1)) != rows or any(
            len(np.asarray(table[name])) != rows for name in (*IDENTITY_FIELDS, "outer_fold")
        ):
            raise ContractError(f"{path.name}: receipt or prediction row count mismatch")
        if not np.all(np.asarray(table["outer_fold"]) == fold):
            raise ContractError(f"{path.name}: row fold identity mismatch")
        if receipt.get("identity_sha256") != identity_digest(table):
            raise ContractError(f"{path.name}: prediction identity order mismatch")
        if not np.isfinite(np.asarray(table["ttc"], dtype=np.float64)).all():
            raise ContractError(f"{path.name}: predictions must be finite")
        table_sequences = set(np.asarray(table["sequence_id"]).astype(str).tolist())
        if table_sequences != expected_outer:
            raise ContractError(f"{path.name}: prediction rows do not cover frozen fold sequences")
        loaded.append((fold, table))
    if folds != set(range(5)):
        raise ContractError("prediction set does not cover frozen folds 0..4")
    mixed = sorted(name for name, values in metadata.items() if len(values) != 1)
    if mixed:
        raise ContractError(f"prediction receipts mix incompatible metadata: {mixed}")
    seed = int(next(iter(metadata["seed"])))
    if seed not in set(map(int, design["seeds"])):
        raise ContractError(f"prediction seed {seed} is outside frozen protocol")
    loaded.sort(key=lambda pair: pair[0])
    prediction = {
        name: np.concatenate([np.asarray(table[name]) for _, table in loaded])
        for name in (*IDENTITY_FIELDS, "ttc")
    }
    if len(set(np.asarray(prediction["physical_query_id"]).astype(str).tolist())) != len(
        prediction["ttc"]
    ):
        raise ContractError("five-fold predictions duplicate physical queries")
    if expected_rows is not None and len(prediction["ttc"]) != expected_rows:
        raise ContractError(
            f"prediction universe has {len(prediction['ttc'])} rows, expected {expected_rows}"
        )
    if aliases_expected == 0 and len(
        set(np.asarray(prediction["official_alias"]).astype(str).tolist())
    ) != len(prediction["ttc"]):
        raise ContractError("zero-alias evidence requires unique official aliases")

    # This is the first label read in the scoring path, after completeness checks above.
    labels = _npz(label_path)
    truth = exact_identity_join(prediction, labels)
    ttc = np.asarray(prediction["ttc"], dtype=np.float64)
    groups = np.asarray(prediction["sequence_id"]).astype(str)
    mid = row_mid(truth, ttc)
    result = {
        "schema": "matched_outer_stack_score_v1",
        "status": "five_folds_scored",
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": protocol["protocol_sha256"],
        "freeze_receipt_sha256": protocol["freeze_receipt_sha256"],
        "evidence_index_sha256": evidence_hash,
        "seed": seed,
        "modality": next(iter(metadata["modality"])),
        "history_budget_ms": int(next(iter(metadata["history_budget_ms"]))),
        "producer_component": next(iter(metadata["producer_component"])),
        "arm": next(iter(metadata["arm"])),
        "rows": len(truth),
        "sequences": len(set(groups.tolist())),
        "metrics": summarize(truth, ttc),
        "sequence_bootstrap": bootstrap_overall(
            mid, band_index(truth), groups, replicates=10_000, seed=20261121
        ),
        "labels_sha256": _sha256(label_path),
        "prediction_sha256": {path.name: _sha256(path) for path in prediction_paths},
    }
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(json_safe(result), indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    generate = sub.add_parser(
        "generate", help="fit one common head and emit label-free outer predictions"
    )
    generate.add_argument("--protocol", type=Path, required=True)
    generate.add_argument("--freeze-receipt", type=Path, required=True)
    generate.add_argument(
        "--inner", nargs=2, action="append", metavar=("NPZ", "MANIFEST"), required=True
    )
    generate.add_argument("--outer", nargs=2, metavar=("NPZ", "MANIFEST"), required=True)
    generate.add_argument("--outer-fold", type=int, required=True)
    generate.add_argument("--seed", type=int, required=True)
    generate.add_argument("--modality", default="rgb")
    generate.add_argument("--history-budget-ms", type=int, default=600)
    generate.add_argument("--arm", required=True)
    generate.add_argument("--output", type=Path, required=True)
    score = sub.add_parser("score", help="open labels only after five prediction folds exist")
    score.add_argument("--prediction", type=Path, action="append", required=True)
    score.add_argument("--labels", type=Path, required=True)
    score.add_argument("--output", type=Path, required=True)
    score.add_argument(
        "--protocol",
        type=Path,
        default=Path("docs/sota_20261121/matched_outer/PROTOCOL.json"),
    )
    score.add_argument(
        "--freeze-receipt",
        type=Path,
        default=Path("docs/sota_20261121/matched_outer/FREEZE_RECEIPT.json"),
    )
    score.add_argument(
        "--evidence-index",
        type=Path,
        default=Path("docs/sota_20261121/matched_outer/EVIDENCE_INDEX.json"),
    )
    args = parser.parse_args()
    if args.command == "generate":
        protocol = load_frozen_protocol(args.protocol, args.freeze_receipt)
        prepared = prepare_stack_inputs(
            [(Path(table), Path(manifest)) for table, manifest in args.inner],
            (Path(args.outer[0]), Path(args.outer[1])),
            protocol=protocol,
            outer_fold=args.outer_fold,
            seed=args.seed,
            modality=args.modality,
            history_budget_ms=args.history_budget_ms,
        )
        result = generate_outer_predictions(prepared, args.output, arm=args.arm)
    else:
        result = score_five_folds(
            args.prediction,
            args.labels,
            args.output,
            protocol_path=args.protocol,
            freeze_receipt_path=args.freeze_receipt,
            evidence_index_path=args.evidence_index,
        )
    print(json.dumps(json_safe(result), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()


__all__ = [
    "PreparedStackInputs",
    "exact_identity_join",
    "generate_outer_predictions",
    "identity_digest",
    "prepare_stack_inputs",
    "score_five_folds",
]
