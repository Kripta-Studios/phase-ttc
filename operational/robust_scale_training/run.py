"""Train and evaluate clean versus scale-jitter GEO_LEARNED heads OOF."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from operational.box_tolerance.perturb import perturb_histories
from operational.box_tolerance.run import cluster_mean_ci, sha256, validate_histories
from operational.phase_geometry.geometry import compute_table, learned_inputs, raw_column
from operational.phase_geometry.heads import StackMember, fit_heads_stacked, predict_head
from operational.phase_geometry.metrics import (
    band_index,
    bootstrap_overall,
    failed,
    json_safe,
    row_mid,
    summarize,
    ttc_to_phase,
)
from operational.phase_geometry.variants import VARIANTS, training_mass

TRAIN_JITTER_SEED = 2026112901
EVAL_JITTER_SEED = 2026112902
BOOTSTRAP_SEED = 2026112903
FIT_SEEDS = (7, 13, 21)
FOLDS = tuple(range(5))
BOOTSTRAPS = 10_000
JITTER_CV = 0.05
VARIANT = VARIANTS["GEO_LEARNED"]


def load_partition_before_data(path: Path) -> tuple[set[str], set[str], str]:
    """Validate the identity-only partition before any content source is opened."""
    partition = json.loads(path.read_text(encoding="utf-8"))
    development = set(map(str, partition["development_sequence_ids"]))
    sealed = set(map(str, partition["sealed_sequence_ids"]))
    if len(development) != 32 or len(sealed) != 8:
        raise ValueError("partition must contain exactly 32 development and 8 sealed IDs")
    if development & sealed or len(development | sealed) != 40:
        raise ValueError("development and sealed identities must be disjoint TRAIN40")
    return development, sealed, sha256(path)


def development_folds(path: Path, development: set[str]) -> dict[int, set[str]]:
    """Intersect frozen outer blocks with development; preserve five-fold identity OOF."""
    protocol = json.loads(path.read_text(encoding="utf-8"))
    folds = {
        fold: set(map(str, protocol["outer_design"][f"fold_{fold}"])) & development
        for fold in FOLDS
    }
    flattened = [item for fold in FOLDS for item in folds[fold]]
    if set(flattened) != development or len(flattened) != len(set(flattened)):
        raise ValueError("development folds do not partition the 32 allowed sequences")
    if any(not folds[fold] for fold in FOLDS):
        raise ValueError("every development fold must be nonempty")
    return folds


def _canonical_hash(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _load_development(
    train_data: Path,
    annotations_path: Path,
    development: set[str],
    sealed: set[str],
) -> tuple[pd.DataFrame, NDArray[np.float64]]:
    columns = [
        "sample_token",
        "sequence_id",
        "track_id",
        "timestamp_us",
        "frame_timestamps_us",
        "boxes_xyxy",
    ]
    predicate = [("sequence_id", "in", sorted(development))]
    frame = pd.read_parquet(train_data, columns=columns, filters=predicate)
    annotations = pd.read_parquet(
        annotations_path,
        columns=["sample_token", "sequence_id", "ttc"],
        filters=predicate,
    )
    data_ids = set(frame["sequence_id"].astype(str))
    target_ids = set(annotations["sequence_id"].astype(str))
    if data_ids != development or target_ids != development:
        raise ValueError("filtered sources do not contain exactly the 32 development IDs")
    if data_ids & sealed or target_ids & sealed:
        raise RuntimeError("sealed identity entered a content source")
    if annotations["sample_token"].duplicated().any():
        raise ValueError("development target tokens are not unique")
    indexed = annotations.set_index("sample_token")
    tokens = frame["sample_token"].astype(str)
    truth = indexed.loc[tokens, "ttc"].to_numpy(np.float64)
    if not np.isfinite(truth).all():
        raise ValueError("development targets must be finite")
    return frame, truth


def _geometry_cache(
    frame: pd.DataFrame,
    truth: NDArray[np.float64],
    output: Path,
    binding: dict[str, str],
) -> dict[str, NDArray[Any]]:
    tokens = frame["sample_token"].astype(str).to_numpy()
    sequences = frame["sequence_id"].astype(str).tolist()
    tracks = frame["track_id"].astype(str).tolist()
    row_times = frame["timestamp_us"].to_numpy(np.int64)
    histories_t = [np.asarray(value, dtype=np.int64) for value in frame["frame_timestamps_us"]]
    clean_boxes = [np.stack(value).astype(np.float64) for value in frame["boxes_xyxy"]]
    validate_histories(row_times, histories_t, clean_boxes)
    print(json.dumps({"stage": "histories_validated", "rows": len(frame)}), flush=True)
    token_hash = _canonical_hash(tokens.tolist())
    receipt_path = output.with_suffix(".json")
    expected_binding = {**binding, "ordered_tokens_sha256": token_hash}
    if output.is_file() and receipt_path.is_file():
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        if receipt.get("binding") == expected_binding and receipt.get("sha256") == sha256(output):
            with np.load(output, allow_pickle=False) as archive:
                return {name: archive[name] for name in archive.files}
        raise ValueError("existing development geometry cache has a different binding")
    train_boxes = perturb_histories(
        sequences,
        tracks,
        histories_t,
        clean_boxes,
        family="independent_frame",
        level=JITTER_CV,
        seed=TRAIN_JITTER_SEED,
    )
    print(json.dumps({"stage": "training_jitter_materialized"}), flush=True)
    eval_boxes = perturb_histories(
        sequences,
        tracks,
        histories_t,
        clean_boxes,
        family="independent_frame",
        level=JITTER_CV,
        seed=EVAL_JITTER_SEED,
    )
    print(json.dumps({"stage": "evaluation_jitter_materialized"}), flush=True)
    tables: dict[str, NDArray[Any]] = {
        "sample_token": tokens,
        "sequence_id": np.asarray(sequences),
        "track_id": np.asarray(tracks),
        "timestamp_us": row_times,
        "target_ttc": truth,
    }
    for name, boxes in (
        ("clean", clean_boxes),
        ("train_jitter", train_boxes),
        ("eval_jitter", eval_boxes),
    ):
        raw, disagreements = compute_table(sequences, tracks, row_times, histories_t, boxes)
        if disagreements:
            raise ValueError(f"{name} contains {disagreements} repeated-frame disagreements")
        tables[f"raw_{name}"] = raw
        tables[f"g_{name}"] = learned_inputs(raw)
        print(json.dumps({"stage": "geometry_complete", "condition": name}), flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **tables)
    receipt_path.write_text(
        json.dumps(
            {
                "status": "COMPLETE_DEVELOPMENT_ONLY",
                "binding": expected_binding,
                "sha256": sha256(output),
                "rows": len(frame),
                "sequences": len(set(sequences)),
                "sealed_rows": 0,
                "train_jitter_seed": TRAIN_JITTER_SEED,
                "eval_jitter_seed": EVAL_JITTER_SEED,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return tables


def _design(
    raw: NDArray[Any], g: NDArray[Any], rows: NDArray[Any]
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    x = np.asarray(g[rows], dtype=np.float32)
    anchor = np.clip(raw_column(raw[rows], "phi_area"), -0.5, 0.5).astype(np.float32)
    return x, anchor


def _fit_fold_seed(
    cache: dict[str, NDArray[Any]],
    groups: NDArray[Any],
    train_rows: NDArray[np.int64],
    seed: int,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    clean_x, clean_anchor = _design(cache["raw_clean"], cache["g_clean"], train_rows)
    jitter_x, jitter_anchor = _design(
        cache["raw_train_jitter"], cache["g_train_jitter"], train_rows
    )
    clean_duplicate_x = np.concatenate((clean_x, clean_x), axis=0)
    mixed_x = np.concatenate((clean_x, jitter_x), axis=0)
    x_full = np.concatenate((clean_duplicate_x, mixed_x), axis=1)
    anchors = np.column_stack(
        (
            np.concatenate((clean_anchor, clean_anchor)),
            np.concatenate((clean_anchor, jitter_anchor)),
        )
    ).astype(np.float32)
    target_ttc = np.asarray(cache["target_ttc"])[train_rows]
    target_phase = ttc_to_phase(target_ttc).astype(np.float32)
    target_duplicate = np.concatenate((target_phase, target_phase))
    group_duplicate = np.concatenate((groups[train_rows], groups[train_rows]))
    truth_duplicate = np.concatenate((target_ttc, target_ttc))
    mass = training_mass(VARIANT, group_duplicate, truth_duplicate)
    columns = np.arange(10, dtype=np.int64)
    members = [
        StackMember(columns=columns, anchor_column=0, use_width=False, mass=mass, seed=seed),
        StackMember(
            columns=columns + 10,
            anchor_column=1,
            use_width=False,
            mass=mass,
            seed=seed,
        ),
    ]
    results = fit_heads_stacked(
        x_full,
        anchors,
        np.zeros((len(x_full), 2), dtype=np.float32),
        target_duplicate,
        members,
    )
    audit = {
        "seed": seed,
        "training_rows_physical": len(train_rows),
        "training_rows_exposure": len(target_duplicate),
        "updates": results[0].updates,
        "clean_final_loss_last100": results[0].final_loss_mean_last100,
        "robust_final_loss_last100": results[1].final_loss_mean_last100,
        "clean_seconds": results[0].seconds,
        "robust_seconds": results[1].seconds,
        "same_updates": results[0].updates == results[1].updates,
        "same_initialization_and_minibatch_seed": True,
    }
    return results[0].state_dict, results[1].state_dict, audit


def _predict(
    state: dict[str, Any],
    cache: dict[str, NDArray[Any]],
    condition: str,
    rows: NDArray[Any],
) -> NDArray[np.float64]:
    raw = cache[f"raw_{condition}"]
    g = cache[f"g_{condition}"]
    x, anchor = _design(raw, g, rows)
    return predict_head(state, x, anchor, np.zeros((len(rows), 2), dtype=np.float32))["ttc"]


def _coverage(truth: NDArray[Any], prediction: NDArray[Any]) -> NDArray[np.float64]:
    mid = row_mid(truth, prediction)
    return (~failed(prediction) & np.isfinite(mid)).astype(np.float64)


def _summarize(
    truth: NDArray[Any], prediction: NDArray[Any], groups: NDArray[Any]
) -> dict[str, Any]:
    mids = row_mid(truth, prediction)
    coverage = _coverage(truth, prediction)
    return {
        "official": summarize(truth, prediction),
        "overall": bootstrap_overall(
            mids,
            band_index(truth),
            groups,
            replicates=BOOTSTRAPS,
            seed=BOOTSTRAP_SEED,
        ),
        "coverage_percent": cluster_mean_ci(
            coverage * 100.0, groups, seed=BOOTSTRAP_SEED
        ),
    }


def _paired(
    truth: NDArray[Any],
    robust: NDArray[Any],
    control: NDArray[Any],
    groups: NDArray[Any],
) -> dict[str, Any]:
    metric = bootstrap_overall(
        row_mid(truth, robust) - row_mid(truth, control),
        band_index(truth),
        groups,
        replicates=BOOTSTRAPS,
        seed=BOOTSTRAP_SEED,
    )
    coverage = cluster_mean_ci(
        (_coverage(truth, robust) - _coverage(truth, control)) * 100.0,
        groups,
        seed=BOOTSTRAP_SEED,
    )
    return {
        "overall_mid_robust_minus_control": metric,
        "coverage_pp_robust_minus_control": coverage,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-data", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument(
        "--partition", type=Path, default=Path("docs/sota_20261121/detector/PARTITION.json")
    )
    parser.add_argument(
        "--outer-protocol",
        type=Path,
        default=Path("docs/sota_20261121/matched_outer/PROTOCOL.json"),
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("docs/sota_20261121/robust_scale_training/PROTOCOL.md"),
    )
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/sota_20261121/robust_scale_training")
    )
    parser.add_argument(
        "--docs", type=Path, default=Path("docs/sota_20261121/robust_scale_training")
    )
    args = parser.parse_args()
    os.environ.update(
        {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    )
    import torch

    torch.set_num_threads(1)
    started = time.time()
    development, sealed, partition_hash = load_partition_before_data(args.partition)
    folds = development_folds(args.outer_protocol, development)
    protocol_hash = sha256(args.protocol)
    binding = {
        "protocol_sha256": protocol_hash,
        "partition_sha256": partition_hash,
        "train_data_sha256": sha256(args.train_data),
        "annotations_sha256": sha256(args.annotations),
    }
    frame, truth = _load_development(args.train_data, args.annotations, development, sealed)
    print(
        json.dumps(
            {"stage": "development_loaded", "rows": len(frame), "sequences": 32},
            sort_keys=True,
        ),
        flush=True,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    args.docs.mkdir(parents=True, exist_ok=True)
    cache_path = args.output / "development_geometry.npz"
    cache = _geometry_cache(frame, truth, cache_path, binding)
    tokens = frame["sample_token"].astype(str).to_numpy()
    groups = frame["sequence_id"].astype(str).to_numpy()
    if not np.array_equal(tokens, cache["sample_token"].astype(str)):
        raise ValueError("development cache row order differs")
    fold_index = np.full(len(frame), -1, dtype=np.int64)
    for fold in FOLDS:
        fold_index[np.isin(groups, sorted(folds[fold]))] = fold
    if (fold_index < 0).any():
        raise ValueError("some development row lacks an OOF fold")
    predictions = {
        f"{arm}_{condition}": np.zeros((len(FIT_SEEDS), len(frame)), dtype=np.float64)
        for arm in ("control", "robust")
        for condition in ("clean", "eval_jitter")
    }
    fits: list[dict[str, Any]] = []
    for seed_index, seed in enumerate(FIT_SEEDS):
        for fold in FOLDS:
            train_rows = np.flatnonzero(fold_index != fold)
            eval_rows = np.flatnonzero(fold_index == fold)
            clean_state, robust_state, fit_audit = _fit_fold_seed(
                cache, groups, train_rows, seed
            )
            state_dir = args.output / "states" / f"seed{seed}"
            state_dir.mkdir(parents=True, exist_ok=True)
            clean_path = state_dir / f"fold{fold}_control.state.pt"
            robust_path = state_dir / f"fold{fold}_robust.state.pt"
            torch.save(clean_state, clean_path)
            torch.save(robust_state, robust_path)
            for arm, state in (("control", clean_state), ("robust", robust_state)):
                for condition in ("clean", "eval_jitter"):
                    predictions[f"{arm}_{condition}"][seed_index, eval_rows] = _predict(
                        state, cache, condition, eval_rows
                    )
            fold_audit = {
                **fit_audit,
                "fold": fold,
                "train_sequences": len(set(groups[train_rows])),
                "eval_sequences": sorted(folds[fold]),
                "eval_rows": len(eval_rows),
                "control_state_sha256": sha256(clean_path),
                "robust_state_sha256": sha256(robust_path),
            }
            fits.append(fold_audit)
            print(
                json.dumps(
                    {
                        "seed": seed,
                        "fold": fold,
                        "updates": fit_audit["updates"],
                        "seconds_per_arm": fit_audit["clean_seconds"],
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
    mean_predictions = {name: values.mean(axis=0) for name, values in predictions.items()}
    arms = {
        name: _summarize(truth, prediction, groups)
        for name, prediction in mean_predictions.items()
    }
    paired = {
        condition: _paired(
            truth,
            mean_predictions[f"robust_{condition}"],
            mean_predictions[f"control_{condition}"],
            groups,
        )
        for condition in ("clean", "eval_jitter")
    }
    clean_upper = paired["clean"]["overall_mid_robust_minus_control"]["ci95_high"]
    jitter_upper = paired["eval_jitter"]["overall_mid_robust_minus_control"]["ci95_high"]
    coverage_clean_low = paired["clean"]["coverage_pp_robust_minus_control"]["ci95_low"]
    coverage_jitter_low = paired["eval_jitter"]["coverage_pp_robust_minus_control"]["ci95_low"]
    gates = {
        "clean_upper95_at_most_plus3": bool(clean_upper <= 3.0),
        "jitter_upper95_at_most_minus20": bool(jitter_upper <= -20.0),
        "clean_coverage_lower95_nonnegative": bool(coverage_clean_low >= -1e-12),
        "jitter_coverage_lower95_nonnegative": bool(coverage_jitter_low >= -1e-12),
    }
    historical = json.loads(
        Path("docs/sota_20261121/box_tolerance/FOLLOWUP_RESULTS.json").read_text(
            encoding="utf-8"
        )
    )
    historical_by_arm = {item["arm"]: item for item in historical["arms"]}
    result = {
        "schema": "phase_ttc_robust_scale_training_v1",
        "status": "COMPLETE",
        "claim_boundary": "preregistered development OOF follow-up; not independent confirmation",
        "protocol_sha256": protocol_hash,
        "partition_sha256": partition_hash,
        "development_sequence_ids": sorted(development),
        "sealed_sequence_ids_read": [],
        "sealed_overlap": 0,
        "population": {
            "rows": len(frame),
            "sequences": len(set(groups)),
            "folds": {str(fold): sorted(folds[fold]) for fold in FOLDS},
        },
        "seeds": {
            "fit": list(FIT_SEEDS),
            "training_jitter": TRAIN_JITTER_SEED,
            "evaluation_jitter": EVAL_JITTER_SEED,
            "bootstrap": BOOTSTRAP_SEED,
        },
        "same_evaluation_rows_and_jitter_tensor": True,
        "target_unchanged_across_arms_and_conditions": True,
        "arms": arms,
        "paired": paired,
        "decision": {"success": all(gates.values()), "gates": gates},
        "fits": fits,
        "historical_reference_descriptive_only": {
            "source": "docs/sota_20261121/box_tolerance/FOLLOWUP_RESULTS.json",
            "source_sha256": sha256(
                Path("docs/sota_20261121/box_tolerance/FOLLOWUP_RESULTS.json")
            ),
            "clean_control_overall": historical_by_arm["clean_control"]["overall"],
            "jitter5_control_overall": historical_by_arm["jitter5_control"]["overall"],
        },
        "inputs": {**binding, "development_geometry_sha256": sha256(cache_path)},
        "threads": {"omp": 1, "mkl": 1, "openblas": 1, "torch": 1},
        "elapsed_seconds": time.time() - started,
        "private_test_read": False,
    }
    result_path = args.docs / "RESULTS.json"
    result_path.write_text(
        json.dumps(json_safe(result), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    prediction_path = args.output / "predictions.npz"
    np.savez_compressed(
        prediction_path,
        sample_token=tokens,
        sequence_id=groups,
        target_ttc=truth,
        fold=fold_index,
        **predictions,
        **{f"mean_{key}": value for key, value in mean_predictions.items()},
    )
    receipt_path = args.output / "RECEIPT.json"
    receipt_path.write_text(
        json.dumps(
            {
                "status": "COMPLETE",
                "results_sha256": sha256(result_path),
                "predictions_sha256": sha256(prediction_path),
                "geometry_cache_sha256": sha256(cache_path),
                "protocol_sha256": protocol_hash,
                "partition_sha256": partition_hash,
                "sealed_sequence_ids_read": [],
                "sealed_overlap": 0,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"decision": result["decision"], "paired": paired}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
