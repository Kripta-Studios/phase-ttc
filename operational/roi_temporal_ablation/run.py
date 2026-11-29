"""Prepare and score the frozen causal within-ROI event-timing ablation."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from e_jepa_ttc.data.eap import EAPEventReader
from operational.clean_ttc_boost.run import fit_boost
from operational.phase_geometry.geometry import compute_table, learned_inputs
from operational.phase_geometry.metrics import (
    band_index,
    bootstrap_overall,
    json_safe,
    row_mid,
    summarize,
)
from operational.phase_geometry.weights import band_mass
from operational.roi_temporal_ablation.features import expansion_feature

N_PER_SEQUENCE = 64
BOOTSTRAP_SEED = 2026112904
ARMS = ("REAL_TIMES", "PERMUTED_TIMES", "BRANCH_OFF")


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(json_safe(value), indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def load_protocol(path: Path, expected: str) -> dict[str, Any]:
    if sha256(path) != expected.lower():
        raise ValueError("protocol hash differs from the external freeze")
    protocol = json.loads(path.read_text(encoding="utf-8"))
    if protocol.get("status") != "FROZEN_BEFORE_TARGET_READ_MODEL_FIT_OR_SCORING":
        raise ValueError("protocol is not frozen")
    return protocol


def partition(path: Path) -> tuple[set[str], set[str]]:
    value = json.loads(path.read_text(encoding="utf-8"))
    development = set(map(str, value["development_sequence_ids"]))
    sealed = set(map(str, value["sealed_sequence_ids"]))
    if len(development) != 32 or len(sealed) != 8 or development & sealed:
        raise ValueError("expected disjoint dev32 and sealed8")
    return development, sealed


def token_rank(token: str) -> bytes:
    return hashlib.sha256(f"roi-temporal-v1\0{token}".encode()).digest()


def select_queries(frame: pd.DataFrame, development: set[str], sealed: set[str]) -> pd.DataFrame:
    identities = set(frame.sequence_id.astype(str))
    if identities != development or identities & sealed:
        raise ValueError("parquet scan is not exactly dev32")
    if frame.sample_token.duplicated().any():
        raise ValueError("duplicate sample token")
    selected = []
    for sequence, group in frame.groupby("sequence_id", sort=True):
        order = sorted(range(len(group)), key=lambda i: token_rank(str(group.iloc[i].sample_token)))
        if len(order) < N_PER_SEQUENCE:
            raise ValueError(f"{sequence} has fewer than {N_PER_SEQUENCE} queries")
        selected.append(group.iloc[order[:N_PER_SEQUENCE]])
    result = pd.concat(selected, ignore_index=True).sort_values(
        ["sequence_id", "timestamp_us", "sample_token"], kind="stable"
    )
    if len(result) != 32 * N_PER_SEQUENCE:
        raise ValueError("unexpected selected query count")
    return result.reset_index(drop=True)


def prepare(
    *,
    protocol_path: Path,
    protocol_hash: str,
    partition_path: Path,
    data_path: Path,
    event_root: Path,
    output: Path,
) -> None:
    """Materialize label-free matched arm inputs and seal them before scoring."""
    started = time.time()
    load_protocol(protocol_path, protocol_hash)
    development, sealed = partition(partition_path)
    columns = [
        "sample_token",
        "sequence_id",
        "track_id",
        "timestamp_us",
        "frame_timestamps_us",
        "boxes_xyxy",
        "event_windows_us",
    ]
    frame = pd.read_parquet(
        data_path, columns=columns, filters=[("sequence_id", "in", sorted(development))]
    )
    frame = select_queries(frame, development, sealed)
    tokens = frame.sample_token.astype(str).to_numpy()
    groups = frame.sequence_id.astype(str).to_numpy()
    row_times = frame.timestamp_us.to_numpy(np.int64)
    histories_t = [np.asarray(v, dtype=np.int64) for v in frame.frame_timestamps_us]
    histories_b = [np.stack(v).astype(np.float64) for v in frame.boxes_xyxy]
    geometry_raw, disagreements = compute_table(
        groups.tolist(),
        frame.track_id.astype(str).tolist(),
        row_times,
        histories_t,
        histories_b,
    )
    if disagreements:
        raise ValueError(f"causal box history has {disagreements} disagreements")
    geometry = learned_inputs(geometry_raw)
    real = np.zeros((len(frame), 2), dtype=np.float32)
    permuted = np.zeros_like(real)
    event_counts = np.zeros(len(frame), dtype=np.int64)
    for sequence, members in frame.groupby("sequence_id", sort=True).groups.items():
        path = event_root / "data" / "train" / str(sequence) / "events.h5"
        with EAPEventReader(path) as reader:
            for index in members:
                row = frame.loc[index]
                event_window = np.asarray(row.event_windows_us[-1], dtype=np.int64)
                end = int(event_window[1])
                start = max(int(event_window[0]), end - 100_000)
                packet = reader.read_window(start, end)
                event_counts[index] = len(packet["t"])
                box = np.asarray(row.boxes_xyxy[-1], dtype=np.float64)
                real[index] = expansion_feature(
                    packet["x"], packet["y"], packet["t"], box,
                    sample_token=str(row.sample_token), permuted=False,
                )
                permuted[index] = expansion_feature(
                    packet["x"], packet["y"], packet["t"], box,
                    sample_token=str(row.sample_token), permuted=True,
                )
        print(f"prepared {sequence}", flush=True)
    all_finite = (
        np.isfinite(geometry).all()
        and np.isfinite(real).all()
        and np.isfinite(permuted).all()
    )
    if not all_finite:
        raise ValueError("non-finite feature")
    output.mkdir(parents=True, exist_ok=True)
    feature_path = output / "FEATURES.npz"
    np.savez_compressed(
        feature_path,
        sample_token=tokens,
        sequence_id=groups,
        geometry=geometry,
        real_times=real,
        permuted_times=permuted,
        branch_off=np.zeros_like(real),
        event_count_full_window=event_counts,
    )
    source_stats = {}
    for sequence in sorted(development):
        path = event_root / "data" / "train" / sequence / "events.h5"
        stat = path.stat()
        source_stats[sequence] = {"size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    seal = {
        "schema": "phase_ttc_roi_temporal_input_seal_v1",
        "status": "FEATURES_SEALED_BEFORE_TARGET_READ",
        "protocol_sha256": protocol_hash.lower(),
        "features_sha256": sha256(feature_path),
        "rows": len(frame),
        "sequences": sorted(development),
        "sealed_sequences_materialized": sorted(set(groups) & sealed),
        "valid_event_features": {
            "REAL_TIMES": int(real[:, 1].sum()),
            "PERMUTED_TIMES": int(permuted[:, 1].sum()),
            "BRANCH_OFF": 0,
        },
        "selection": {"rows_per_sequence": N_PER_SEQUENCE, "identity_only": True},
        "targets_read": False,
        "event_h5_local_stat": source_stats,
        "data_parquet_sha256": sha256(data_path),
        "elapsed_seconds": time.time() - started,
    }
    if seal["sealed_sequences_materialized"]:
        raise ValueError("sealed sequence reached feature materialization")
    write_json(output / "INPUT_SEAL.json", seal)


def fold_vector(groups: np.ndarray, outer_path: Path, development: set[str]) -> np.ndarray:
    value = json.loads(outer_path.read_text(encoding="utf-8"))
    mapping: dict[str, int] = {}
    for fold in range(5):
        for sequence in set(map(str, value["outer_design"][f"fold_{fold}"])) & development:
            if sequence in mapping:
                raise ValueError("sequence occurs in multiple folds")
            mapping[sequence] = fold
    if set(mapping) != development:
        raise ValueError("outer folds do not cover exactly dev32")
    return np.asarray([mapping[str(group)] for group in groups], dtype=np.int64)


def score(
    *,
    protocol_path: Path,
    protocol_hash: str,
    partition_path: Path,
    outer_path: Path,
    annotation_path: Path,
    prepared: Path,
    output: Path,
) -> None:
    """Fit all fixed outer-fold states, then perform the first and only scoring pass."""
    started = time.time()
    protocol = load_protocol(protocol_path, protocol_hash)
    development, sealed = partition(partition_path)
    seal_path = prepared / "INPUT_SEAL.json"
    seal = json.loads(seal_path.read_text(encoding="utf-8"))
    feature_path = prepared / "FEATURES.npz"
    seal_matches = sha256(feature_path) == seal.get("features_sha256")
    if seal.get("status") != "FEATURES_SEALED_BEFORE_TARGET_READ" or not seal_matches:
        raise ValueError("feature seal mismatch")
    numeric_names = (
        "geometry",
        "real_times",
        "permuted_times",
        "branch_off",
        "event_count_full_window",
    )
    with np.load(feature_path, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in numeric_names}
    # The authenticated NPZ was created from pandas object-string vectors. Read only
    # those two identity arrays with pickle after checking the seal above; learned or
    # numeric inputs never use pickle.
    with np.load(feature_path, allow_pickle=True) as archive:  # noqa: S301
        arrays["sample_token"] = archive["sample_token"]
        arrays["sequence_id"] = archive["sequence_id"]
    tokens = arrays["sample_token"].astype(str)
    groups = arrays["sequence_id"].astype(str)
    if set(groups) != development or set(groups) & sealed or len(tokens) != 2048:
        raise ValueError("prepared population is not exact dev32 subset")
    targets = pd.read_parquet(
        annotation_path,
        columns=["sample_token", "sequence_id", "ttc"],
        filters=[("sample_token", "in", tokens.tolist())],
    )
    if set(targets.sample_token.astype(str)) != set(tokens):
        raise ValueError("target token coverage differs from sealed inputs")
    targets = targets.set_index("sample_token").loc[tokens]
    if not np.array_equal(targets.sequence_id.to_numpy(str), groups):
        raise ValueError("target sequence identity differs")
    truth = targets.ttc.to_numpy(np.float64)
    folds = fold_vector(groups, outer_path, development)
    recipe = protocol["estimator"]
    predictions = {arm: np.full(len(truth), np.nan, np.float64) for arm in ARMS}
    models: dict[str, Any] = {}
    fit_records = []
    for fold in range(5):
        train = np.flatnonzero(folds != fold)
        evaluate = np.flatnonzero(folds == fold)
        if set(groups[train]) & set(groups[evaluate]):
            raise ValueError("outer sequence leakage")
        weight = band_mass(truth[train])
        for arm, key in zip(ARMS, ("real_times", "permuted_times", "branch_off"), strict=True):
            design_train = np.concatenate((arrays["geometry"][train], arrays[key][train]), axis=1)
            design_eval = np.concatenate(
                (arrays["geometry"][evaluate], arrays[key][evaluate]), axis=1
            )
            before = time.time()
            model = fit_boost(design_train, truth[train], weight, recipe)
            predictions[arm][evaluate] = model.predict_ttc(design_eval)
            models[f"{arm}_fold{fold}"] = model
            fit_records.append({
                "arm": arm,
                "fold": fold,
                "train_rows": len(train),
                "eval_rows": len(evaluate),
                "train_sequences": len(set(groups[train])),
                "eval_sequences": sorted(set(groups[evaluate])),
                "fit_seconds": time.time() - before,
            })
    if not all(np.isfinite(value).all() for value in predictions.values()):
        raise ValueError("OOF coverage is incomplete")
    output.mkdir(parents=True, exist_ok=True)
    model_path = output / "OUTER_MODELS.joblib"
    joblib.dump(models, model_path, compress=3)
    np.savez_compressed(
        output / "PREDICTIONS.npz",
        sample_token=tokens,
        sequence_id=groups,
        truth_ttc=truth,
        fold=folds,
        **{arm.lower(): value for arm, value in predictions.items()},
    )
    rows = []
    for sequence in sorted(development):
        member = groups == sequence
        for arm in ARMS:
            mid = row_mid(truth[member], predictions[arm][member])
            rows.append({
                "sequence_id": sequence,
                "fold": int(folds[member][0]),
                "arm": arm,
                "rows": int(member.sum()),
                "MAE_seconds": float(np.mean(np.abs(truth[member] - predictions[arm][member]))),
                "mean_row_MiD": float(np.mean(mid)),
            })
    pd.DataFrame(rows).to_csv(output / "PER_SEQUENCE.csv", index=False)
    summaries = {}
    for arm in ARMS:
        summary = summarize(truth, predictions[arm])
        summary["MAE_seconds"] = float(np.mean(np.abs(truth - predictions[arm])))
        summaries[arm] = summary
    contrasts = {}
    for control in ("PERMUTED_TIMES", "BRANCH_OFF"):
        values = row_mid(truth, predictions["REAL_TIMES"]) - row_mid(truth, predictions[control])
        contrasts[f"REAL_TIMES_minus_{control}"] = {
            "MiD": bootstrap_overall(
                values, band_index(truth), groups, replicates=10_000, seed=BOOTSTRAP_SEED
            ),
            "delta_MAE_seconds": (
                summaries["REAL_TIMES"]["MAE_seconds"]
                - summaries[control]["MAE_seconds"]
            ),
        }
    result = {
        "schema": "phase_ttc_roi_temporal_ablation_results_v1",
        "scope": protocol["claim_boundary"],
        "population": {"rows": len(truth), "sequences": len(development), "rows_per_sequence": 64},
        "summaries": summaries,
        "contrasts": contrasts,
        "valid_event_features": seal["valid_event_features"],
        "training_integrity": {
            "outer_sequence_oof": True,
            "hyperparameter_or_checkpoint_selection": False,
            "target_read_after_input_seal": True,
            "sealed8_or_test12_opened": False,
            "fit_records": fit_records,
            "pre_target_failed_attempt": (
                "NPZ object-string identity vectors rejected by allow_pickle=False; "
                "no target read or fit occurred. Retry reads only authenticated identity vectors."
            ),
        },
        "artifacts": {
            "protocol_sha256": protocol_hash.lower(),
            "input_seal_sha256": sha256(seal_path),
            "features_sha256": sha256(feature_path),
            "models_sha256": sha256(model_path),
            "predictions_sha256": sha256(output / "PREDICTIONS.npz"),
            "per_sequence_sha256": sha256(output / "PER_SEQUENCE.csv"),
        },
        "runtime": {
            "elapsed_seconds": time.time() - started,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "cpu_threads_requested": int(os.environ.get("OMP_NUM_THREADS", "0") or 0),
        },
    }
    write_json(output / "RESULTS.json", result)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("prepare", "score"))
    p.add_argument("--protocol", type=Path, required=True)
    p.add_argument("--protocol-sha256", required=True)
    p.add_argument(
        "--partition",
        type=Path,
        default=Path("docs/sota_20261121/detector/PARTITION.json"),
    )
    p.add_argument(
        "--outer",
        type=Path,
        default=Path("docs/sota_20261121/matched_outer/PROTOCOL.json"),
    )
    p.add_argument("--data", type=Path, default=Path("E:/GarlTTC_dataset/data/train.parquet"))
    p.add_argument(
        "--annotations",
        type=Path,
        default=Path("E:/GarlTTC_dataset/annotations/train.parquet"),
    )
    p.add_argument("--events", type=Path, default=Path("E:/eAP_dataset"))
    p.add_argument(
        "--prepared",
        type=Path,
        default=Path("artifacts/sota_20261121/roi_temporal_ablation/prepared"),
    )
    p.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/sota_20261121/roi_temporal_ablation/results"),
    )
    return p


def main() -> None:
    args = parser().parse_args()
    if args.command == "prepare":
        prepare(
            protocol_path=args.protocol, protocol_hash=args.protocol_sha256,
            partition_path=args.partition, data_path=args.data, event_root=args.events,
            output=args.prepared,
        )
    else:
        score(
            protocol_path=args.protocol, protocol_hash=args.protocol_sha256,
            partition_path=args.partition, outer_path=args.outer,
            annotation_path=args.annotations, prepared=args.prepared, output=args.output,
        )


if __name__ == "__main__":
    main()
