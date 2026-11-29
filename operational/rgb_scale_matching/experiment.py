"""Prepare label-blind RGB scale features, then fit and score dev32 OOF heads."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any

import cv2
import joblib
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.ensemble import HistGradientBoostingRegressor

from e_jepa_ttc.evaluation.garl_ttc_protocol import sequence_macro_signed_metrics
from e_jepa_ttc.rgb_port.data import TarFrameReader, decode_query, history_observations
from operational.phase_geometry.metrics import (
    band_index,
    bootstrap_overall,
    json_safe,
    phase_to_ttc,
    row_mid,
    summarize,
    ttc_to_phase,
)
from operational.rgb_scale_matching.core import (
    ScaleMeasurement,
    history_features,
    measure_cached_batch,
    measure_crops,
    observation_signature,
)

ARMS = ("PHOTO_MS", "BOX_MS")
THREADS = 2
SEED = 20261129


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _load_protocol(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("status") != "FROZEN_BEFORE_TARGET_READ_OR_SCORE":
        raise ValueError("RGB scale-matching protocol is not frozen")
    return value


def _load_correction(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("status") != "FROZEN_BEFORE_CORRECTED_TARGET_READ_OR_SCORE":
        raise ValueError("implementation-parity correction is not frozen")
    return value


def _partition(path: Path) -> tuple[set[str], set[str]]:
    value = json.loads(path.read_text(encoding="utf-8"))
    dev = set(map(str, value["development_sequence_ids"]))
    sealed = set(map(str, value["sealed_sequence_ids"]))
    if len(dev) != 32 or len(sealed) != 8 or dev & sealed:
        raise ValueError("expected disjoint dev32/sealed8 partition")
    return dev, sealed


def _area(box: NDArray[Any]) -> float:
    value = np.asarray(box, dtype=np.float64).reshape(4)
    return max(0.0, value[2] - value[0]) * max(0.0, value[3] - value[1])


class SafePreparedCatalog:
    """Read only prepared shards whose manifest token list is wholly dev32."""

    def __init__(self, roots: list[Path], dev_tokens: set[str]) -> None:
        self.lookup: dict[str, tuple[dict[str, Any], int]] = {}
        self.manifests: dict[str, str] = {}
        self.safe_shards: set[str] = set()
        self.mixed_shards: set[str] = set()
        for root in roots:
            path = root / "CACHE_MANIFEST.json"
            manifest = json.loads(path.read_text(encoding="utf-8"))
            if manifest.get("status") != "COMPLETE" or not manifest.get("decode_parity_verified"):
                raise ValueError(f"prepared RGB cache is not admitted: {root}")
            self.manifests[str(path)] = sha256(path)
            for shard in manifest["shards"]:
                tokens = list(map(str, shard["tokens"]))
                safe = set(tokens) <= dev_tokens
                target = self.safe_shards if safe else self.mixed_shards
                target.add(str(shard["path"]))
                if safe:
                    for local, token in enumerate(tokens):
                        if token in self.lookup:
                            raise ValueError("prepared token appears in multiple caches")
                        self.lookup[token] = (shard, local)

    def groups(self) -> dict[str, list[tuple[str, dict[str, Any], int]]]:
        grouped: dict[str, list[tuple[str, dict[str, Any], int]]] = defaultdict(list)
        for token, (shard, local) in self.lookup.items():
            grouped[str(shard["path"])].append((token, shard, local))
        return grouped


def _measurement_from_cache(
    arrays: dict[str, NDArray[Any]], local: int, anchor_us: int
) -> ScaleMeasurement:
    pixels = np.asarray(arrays["rgb_uint8"][local])[-2:].transpose(0, 2, 3, 1)
    boxes = np.asarray(arrays["boxes_in_crop_xyxy"][local])[-2:]
    times = np.asarray(arrays["sensor_frame_times_us"][local])[-2:]
    effective = np.asarray(arrays["roi_xyxy"][local])
    requested = np.asarray(arrays["requested_roi_xyxy"][local])
    retained = min(1.0, _area(effective) / max(_area(requested), 1e-9))
    return measure_crops(pixels, boxes, times, anchor_us=anchor_us, roi_retained=retained)


def _measure_projected_batch(
    rgb_uint8: NDArray[np.uint8],
    boxes_in_crop_xyxy: NDArray[np.floating],
    sensor_frame_times_us: NDArray[np.integer],
    anchors_us: NDArray[np.integer],
    effective_roi_xyxy: NDArray[np.floating],
    requested_roi_xyxy: NDArray[np.floating],
) -> list[ScaleMeasurement]:
    """Single PyTorch backend shared by prepared and raw-decoded 128 px routes."""

    effective = np.asarray(effective_roi_xyxy)
    requested = np.asarray(requested_roi_xyxy)
    retained = np.asarray(
        [
            min(1.0, _area(a) / max(_area(b), 1e-9))
            for a, b in zip(effective, requested, strict=True)
        ],
        dtype=np.float64,
    )
    return measure_cached_batch(
        np.asarray(rgb_uint8),
        np.asarray(boxes_in_crop_xyxy),
        np.asarray(sensor_frame_times_us),
        np.asarray(anchors_us, dtype=np.int64),
        retained,
    )


def verify_real_specimen(
    *,
    query_index: Path,
    partition: Path,
    correction_protocol: Path,
    eap_root: Path,
    cache_root: Path,
    output: Path,
) -> dict[str, Any]:
    """Prove raw decode and prepared cache yield the same projected matcher input/output."""

    correction = _load_correction(correction_protocol)
    dev, _ = _partition(partition)
    dev_rows = pd.read_parquet(
        query_index, columns=["sample_token"], filters=[("sequence_id", "in", sorted(dev))]
    )
    dev_tokens = set(dev_rows.sample_token.astype(str))
    manifest = json.loads((cache_root / "CACHE_MANIFEST.json").read_text(encoding="utf-8"))
    admitted = next(
        shard
        for shard in manifest["shards"]
        if set(map(str, shard["tokens"])) <= dev_tokens and "T3" in Path(shard["path"]).parts
    )
    token = str(admitted["tokens"][0])
    row_frame = pd.read_parquet(query_index, filters=[("sample_token", "==", token)])
    if len(row_frame) != 1 or str(row_frame.iloc[0]["sequence_id"]) not in dev:
        raise ValueError("parity specimen is not one exact dev32 query")
    row = row_frame.iloc[0].to_dict()
    reader = TarFrameReader(eap_root, max_open=2, max_frame_cache_bytes=128 * 1024**2)
    try:
        raw = decode_query(row, eap_root=eap_root, reader=reader)
    finally:
        reader.close()
    shard_path = Path(admitted["path"])
    if sha256(shard_path) != str(admitted["sha256"]):
        raise ValueError("parity specimen shard hash changed")
    with np.load(shard_path, allow_pickle=False) as archive:
        tokens = archive["tokens"].astype(str)
        matches = np.flatnonzero(tokens == token)
        if len(matches) != 1:
            raise ValueError("parity specimen token alignment changed")
        local = int(matches[0])
        cached = {name: archive[name][local] for name in archive.files if name != "tokens"}

    array_keys = (
        "rgb_uint8",
        "boxes_in_crop_xyxy",
        "sensor_frame_times_us",
        "roi_xyxy",
        "requested_roi_xyxy",
    )
    equality = {
        key: bool(np.array_equal(np.asarray(raw[key]), np.asarray(cached[key])))
        for key in array_keys
    }

    def measure(values: dict[str, Any]) -> ScaleMeasurement:
        return _measure_projected_batch(
            np.asarray(values["rgb_uint8"])[None],
            np.asarray(values["boxes_in_crop_xyxy"])[None],
            np.asarray(values["sensor_frame_times_us"])[None],
            np.asarray([int(row["rgb_anchor_us"])], dtype=np.int64),
            np.asarray(values["roi_xyxy"])[None],
            np.asarray(values["requested_roi_xyxy"])[None],
        )[0]

    raw_result, cached_result = measure(raw), measure(cached)
    exact_measurement = asdict(raw_result) == asdict(cached_result)
    result = {
        "schema": "phase_rgb_scale_matching_real_parity_specimen_v1",
        "status": "PASS" if all(equality.values()) and exact_measurement else "FAIL",
        "sample_token": token,
        "sequence_id": str(row["sequence_id"]),
        "prepared_shard": str(shard_path.resolve()),
        "array_exact_equality": equality,
        "raw_measurement": asdict(raw_result),
        "cached_measurement": asdict(cached_result),
        "measurement_exact_equality": exact_measurement,
        "backend": "measure_cached_batch_PyTorch",
        "correction_protocol_sha256": sha256(correction_protocol),
        "classification": correction["classification"],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if result["status"] != "PASS":
        raise ValueError(f"raw/cache real specimen parity failed: {result}")
    return result


def prepare(
    *,
    query_index: Path,
    partition: Path,
    protocol: Path,
    correction_protocol: Path,
    eap_root: Path,
    cache_roots: list[Path],
    work: Path,
) -> dict[str, Any]:
    """Seal matched RGB/box histories without opening a target column."""

    cv2.setNumThreads(THREADS)
    os.environ["OMP_NUM_THREADS"] = str(THREADS)
    os.environ["MKL_NUM_THREADS"] = str(THREADS)
    recipe = _load_protocol(protocol)
    correction = _load_correction(correction_protocol)
    dev, sealed = _partition(partition)
    rows = pd.read_parquet(query_index, filters=[("sequence_id", "in", sorted(dev))])
    if len(rows) != recipe["population"]["expected_rows"] or set(rows.sequence_id) != dev:
        raise ValueError("query index does not materialize exact dev32")
    if set(rows.sequence_id) & sealed or rows.sample_token.duplicated().any():
        raise ValueError("reserved or duplicate query identity reached preparation")
    rows = rows.sort_values("ordinal", kind="stable").reset_index(drop=True)
    records = rows.to_dict(orient="records")
    dev_tokens = set(map(str, rows.sample_token))
    catalog = SafePreparedCatalog(cache_roots, dev_tokens)

    required: dict[str, dict[str, Any]] = {}
    current: dict[str, tuple[str, dict[str, Any]]] = {}
    for row in records:
        observations = history_observations(row)
        for observation in observations:
            required.setdefault(observation_signature(observation), observation)
        latest = observations[-1]
        signature = observation_signature(latest)
        current.setdefault(signature, (str(row["sample_token"]), latest))
    measurements: dict[str, ScaleMeasurement] = {}
    started = time.perf_counter()
    cache_rows = 0
    token_to_current = {
        token: (signature, observation) for signature, (token, observation) in current.items()
    }
    shard_groups = list(catalog.groups().items())
    for chunk_start in range(0, len(shard_groups), 8):
        batch_entries: list[tuple[str, dict[str, Any], int]] = []
        rgb, boxes, times, anchors, effective, requested = [], [], [], [], [], []
        for shard_path, entries in shard_groups[chunk_start : chunk_start + 8]:
            wanted = [item for item in entries if item[0] in token_to_current]
            if not wanted:
                continue
            path = Path(shard_path)
            if sha256(path) != str(wanted[0][1]["sha256"]):
                raise ValueError(f"prepared shard hash changed: {path}")
            with np.load(path, allow_pickle=False) as archive:
                arrays = {name: archive[name] for name in archive.files}
            stored_tokens = arrays["tokens"].astype(str)
            for token, shard, local in wanted:
                if str(stored_tokens[local]) != token:
                    raise ValueError("prepared cache token alignment changed")
                batch_entries.append((token, shard, local))
                rgb.append(arrays["rgb_uint8"][local])
                boxes.append(arrays["boxes_in_crop_xyxy"][local])
                times.append(arrays["sensor_frame_times_us"][local])
                anchors.append(int(token_to_current[token][1]["anchor_us"]))
                effective.append(arrays["roi_xyxy"][local])
                requested.append(arrays["requested_roi_xyxy"][local])
        if not batch_entries:
            continue
        batch_measurements: list[ScaleMeasurement | None] = [None] * len(batch_entries)
        frame_counts = np.asarray([len(value) for value in rgb], dtype=np.int64)
        for frame_count in sorted(set(frame_counts.tolist())):
            selected = np.flatnonzero(frame_counts == frame_count)
            values = _measure_projected_batch(
                np.stack([rgb[index] for index in selected]),
                np.stack([boxes[index] for index in selected]),
                np.stack([times[index] for index in selected]),
                np.asarray([anchors[index] for index in selected], dtype=np.int64),
                np.stack([effective[index] for index in selected]),
                np.stack([requested[index] for index in selected]),
            )
            for index, value in zip(selected, values, strict=True):
                batch_measurements[int(index)] = value
        for (token, _, _), measurement in zip(batch_entries, batch_measurements, strict=True):
            if measurement is None:
                raise RuntimeError("prepared batch measurement is missing")
            signature, observation = token_to_current[token]
            if measurement.anchor_us != int(observation["anchor_us"]):
                raise ValueError("cached observation anchor changed")
            measurements[signature] = measurement
            cache_rows += 1
        if cache_rows % 2048 < len(batch_entries):
            print(
                f"RGB_SCALE cached={cache_rows}/{len(current)}",
                flush=True,
            )
    reader = TarFrameReader(eap_root, max_open=3, max_frame_cache_bytes=384 * 1024**2)
    raw_rows = 0
    try:
        missing = [
            (signature, observation)
            for signature, observation in required.items()
            if signature not in measurements
        ]
        for start in range(0, len(missing), 64):
            chunk = missing[start : start + 64]
            decoded = [
                decode_query(observation, eap_root=eap_root, reader=reader)
                for _, observation in chunk
            ]
            values: list[ScaleMeasurement | None] = [None] * len(chunk)
            frame_counts = np.asarray(
                [len(value["sensor_frame_times_us"]) for value in decoded], dtype=np.int64
            )
            for frame_count in sorted(set(frame_counts.tolist())):
                selected = np.flatnonzero(frame_counts == frame_count)
                measured = _measure_projected_batch(
                    np.stack([decoded[index]["rgb_uint8"] for index in selected]),
                    np.stack([decoded[index]["boxes_in_crop_xyxy"] for index in selected]),
                    np.stack([decoded[index]["sensor_frame_times_us"] for index in selected]),
                    np.asarray(
                        [int(chunk[index][1]["anchor_us"]) for index in selected],
                        dtype=np.int64,
                    ),
                    np.stack([decoded[index]["roi_xyxy"] for index in selected]),
                    np.stack([decoded[index]["requested_roi_xyxy"] for index in selected]),
                )
                for index, value in zip(selected, measured, strict=True):
                    values[int(index)] = value
            for (signature, _), value in zip(chunk, values, strict=True):
                if value is None:
                    raise RuntimeError("raw batch measurement is missing")
                measurements[signature] = value
            raw_rows += len(chunk)
            if raw_rows % 512 < len(chunk):
                print(
                    f"RGB_SCALE raw={raw_rows} measured={len(measurements)}/{len(required)}",
                    flush=True,
                )
    finally:
        reader.close()
    photo = np.stack([history_features(row, measurements, arm="PHOTO_MS") for row in records])
    box = np.stack([history_features(row, measurements, arm="BOX_MS") for row in records])
    tokens = rows.sample_token.astype(str).to_numpy(dtype=np.str_)
    sequences = rows.sequence_id.astype(str).to_numpy(dtype=np.str_)
    output = work / "INPUTS.npz"
    work.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output, sample_token=tokens, sequence_id=sequences, PHOTO_MS=photo, BOX_MS=box
    )
    receipt = {
        "schema": "phase_rgb_scale_matching_inputs_v1",
        "status": "COMPLETE_LABEL_BLIND",
        "rows": len(rows),
        "sequences": len(dev),
        "reserved_intersection": sorted(set(sequences) & sealed),
        "targets_read": False,
        "observations": len(measurements),
        "prepared_observations": cache_rows,
        "raw_observations": raw_rows,
        "safe_prepared_shards": len(catalog.safe_shards),
        "mixed_shards_never_opened": len(catalog.mixed_shards),
        "threads": THREADS,
        "seconds": time.perf_counter() - started,
        "protocol_sha256": sha256(protocol),
        "correction_protocol_sha256": sha256(correction_protocol),
        "correction_classification": correction["classification"],
        "raw_backend": "measure_cached_batch_PyTorch_after_decode_query_128px",
        "full_feature_rebuild": True,
        "partition_sha256": sha256(partition),
        "query_index_sha256": sha256(query_index),
        "cache_manifests": catalog.manifests,
        "inputs_sha256": sha256(output),
    }
    (work / "INPUT_RECEIPT.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return receipt


def _folds(path: Path, sequences: NDArray[np.str_], dev: set[str]) -> NDArray[np.int64]:
    value = json.loads(path.read_text(encoding="utf-8"))["outer_design"]
    mapping: dict[str, int] = {}
    for fold in range(5):
        for sequence in set(map(str, value[f"fold_{fold}"])) & dev:
            if sequence in mapping:
                raise ValueError("sequence appears in multiple outer folds")
            mapping[sequence] = fold
    if set(mapping) != dev:
        raise ValueError("outer folds do not cover exact dev32")
    return np.asarray([mapping[str(value)] for value in sequences], dtype=np.int64)


def _targets(owner: Path, dev: set[str], tokens: NDArray[np.str_]) -> NDArray[np.float64]:
    frames = []
    for role in "PHV":
        manifest = json.loads((owner / f"{role}_MANIFEST.json").read_text(encoding="utf-8"))
        frames.append(
            pd.read_parquet(
                manifest["rows_path"],
                columns=["sample_token", "sequence_id", "target_ttc"],
                filters=[("sequence_id", "in", sorted(dev))],
            )
        )
    frame = pd.concat(frames, ignore_index=True)
    if len(frame) != len(tokens) or frame.sample_token.duplicated().any():
        raise ValueError("filtered dev32 target population differs")
    lookup = frame.set_index("sample_token")
    if set(tokens.astype(str)) != set(lookup.index.astype(str)):
        raise ValueError("input and target token sets differ")
    return lookup.loc[tokens.astype(str), "target_ttc"].to_numpy(np.float64)


def _model() -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        loss="squared_error",
        learning_rate=0.05,
        max_iter=160,
        max_leaf_nodes=15,
        l2_regularization=1.0,
        min_samples_leaf=64,
        random_state=SEED,
    )


def score(
    *,
    work: Path,
    protocol: Path,
    correction_protocol: Path,
    partition: Path,
    folds: Path,
    owner: Path,
    docs: Path,
) -> dict[str, Any]:
    """Open dev32 targets after the seal, fit complete-route OOF heads, and score."""

    recipe = _load_protocol(protocol)
    correction = _load_correction(correction_protocol)
    receipt = json.loads((work / "INPUT_RECEIPT.json").read_text(encoding="utf-8"))
    if (
        receipt.get("status") != "COMPLETE_LABEL_BLIND"
        or receipt.get("targets_read") is not False
        or receipt.get("protocol_sha256") != sha256(protocol)
        or receipt.get("correction_protocol_sha256") != sha256(correction_protocol)
        or receipt.get("inputs_sha256") != sha256(work / "INPUTS.npz")
    ):
        raise ValueError("label-blind input seal differs")
    dev, sealed = _partition(partition)
    with np.load(work / "INPUTS.npz", allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    tokens = arrays["sample_token"].astype(str)
    sequences = arrays["sequence_id"].astype(str)
    if set(sequences) != dev or set(sequences) & sealed:
        raise ValueError("prepared population is not exact dev32")
    truth = _targets(owner, dev, tokens)
    target_phase = ttc_to_phase(truth)
    fold_id = _folds(folds, sequences, dev)
    predictions: dict[str, NDArray[np.float64]] = {}
    model_dir = work / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    model_records: list[dict[str, Any]] = []
    for arm in ARMS:
        phase = np.full(len(truth), np.nan, dtype=np.float64)
        for fold in range(5):
            train, held = fold_id != fold, fold_id == fold
            if set(sequences[train]) & set(sequences[held]):
                raise ValueError("OOF route leakage")
            model = _model()
            model.fit(arrays[arm][train], target_phase[train])
            phase[held] = model.predict(arrays[arm][held])
            model_path = model_dir / f"{arm}_fold{fold}.joblib"
            joblib.dump(model, model_path, compress=3)
            model_records.append(
                {
                    "arm": arm,
                    "fold": fold,
                    "path": str(model_path.resolve()),
                    "sha256": sha256(model_path),
                    "training_sequences": sorted(set(sequences[train].tolist())),
                    "held_sequences": sorted(set(sequences[held].tolist())),
                    "training_rows": int(train.sum()),
                    "held_rows": int(held.sum()),
                }
            )
        if not np.isfinite(phase).all():
            raise ValueError(f"{arm} lacks complete OOF coverage")
        predictions[arm] = phase_to_ttc(phase)
    summaries = {arm: summarize(truth, predictions[arm]) for arm in ARMS}
    diagnostics = {
        arm: {
            "mae_seconds": float(np.mean(np.abs(predictions[arm] - truth))),
            "median_absolute_error_seconds": float(np.median(np.abs(predictions[arm] - truth))),
            "sequence_macro": sequence_macro_signed_metrics(truth, predictions[arm], sequences),
        }
        for arm in ARMS
    }
    difference = row_mid(truth, predictions["PHOTO_MS"]) - row_mid(truth, predictions["BOX_MS"])
    paired = bootstrap_overall(
        difference, band_index(truth), sequences, replicates=10_000, seed=SEED
    )
    docs.mkdir(parents=True, exist_ok=True)
    prediction_path = docs / "PREDICTIONS.npz"
    np.savez_compressed(
        prediction_path,
        sample_token=tokens,
        sequence_id=sequences,
        truth_ttc=truth,
        PHOTO_MS=predictions["PHOTO_MS"],
        BOX_MS=predictions["BOX_MS"],
        fold=fold_id,
    )
    model_receipt = {
        "schema": "phase_rgb_scale_matching_oof_models_v1",
        "status": "COMPLETE",
        "variant": recipe["variant"],
        "models": model_records,
        "protocol_sha256": sha256(protocol),
        "correction_protocol_sha256": sha256(correction_protocol),
        "uniform_backend": receipt["raw_backend"],
        "inputs_sha256": receipt["inputs_sha256"],
        "fit_unit": "complete eAP route; held routes never enter their fold model",
    }
    model_receipt_path = work / "MODEL_RECEIPT.json"
    model_receipt_path.write_text(
        json.dumps(model_receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    result = {
        "schema": "phase_rgb_scale_matching_results_v1",
        "status": "COMPLETE_EXPLORATORY_DEV32",
        "variant": recipe["variant"],
        "distinct_from_S7": True,
        "rows": len(truth),
        "sequences": len(dev),
        "same_support": True,
        "reserved_rows_materialized": False,
        "input_support": {
            arm: {
                "queries_with_at_least_one_valid_observation": int(np.sum(arrays[arm][:, -1] > 0)),
                "queries_without_valid_observation": int(np.sum(arrays[arm][:, -1] == 0)),
                "mean_valid_observations": float(np.mean(arrays[arm][:, -1] * 5.0)),
                "all_feature_values_finite": bool(np.isfinite(arrays[arm]).all()),
            }
            for arm in ARMS
        },
        "input_route": {
            key: receipt[key]
            for key in (
                "observations",
                "prepared_observations",
                "raw_observations",
                "safe_prepared_shards",
                "mixed_shards_never_opened",
                "threads",
            )
        },
        "summaries": summaries,
        "diagnostics": diagnostics,
        "paired_PHOTO_minus_BOX": paired,
        "protocol_sha256": sha256(protocol),
        "input_receipt_sha256": sha256(work / "INPUT_RECEIPT.json"),
        "predictions_sha256": sha256(prediction_path),
        "model_receipt_sha256": sha256(model_receipt_path),
        "threads": THREADS,
        "runpod": False,
        "claim_boundary": recipe["claim_boundary"],
        "correction": {
            "schema": correction["schema"],
            "classification": correction["classification"],
            "correction_protocol_sha256": sha256(correction_protocol),
            "uniform_backend": receipt["raw_backend"],
            "full_feature_rebuild": receipt["full_feature_rebuild"],
            "control_trace_audit_sha256": sha256(docs / "CONTROL_TRACE_AUDIT.json"),
        },
    }
    (docs / "RESULTS.json").write_text(
        json.dumps(json_safe(result), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    _report(result, docs / "REPORT.md")
    original_docs = docs / "original_v1"
    original_artifacts = work / "original_v1"
    original_result = json.loads((original_docs / "RESULTS.json").read_text(encoding="utf-8"))
    correction_receipt = {
        "schema": "phase_rgb_scale_matching_correction_receipt_v1",
        "status": "COMPLETE_CORRECTED_FULL_REBUILD",
        "correction_protocol_sha256": sha256(correction_protocol),
        "classification": correction["classification"],
        "control_trace": json.loads(
            (docs / "CONTROL_TRACE_AUDIT.json").read_text(encoding="utf-8")
        ),
        "original": {
            "INPUTS.npz": sha256(original_artifacts / "INPUTS.npz"),
            "INPUT_RECEIPT.json": sha256(original_artifacts / "INPUT_RECEIPT.json"),
            "MODEL_RECEIPT.json": sha256(original_artifacts / "MODEL_RECEIPT.json"),
            "PREDICTIONS.npz": sha256(original_docs / "PREDICTIONS.npz"),
            "RESULTS.json": sha256(original_docs / "RESULTS.json"),
        },
        "corrected": {
            "INPUTS.npz": sha256(work / "INPUTS.npz"),
            "INPUT_RECEIPT.json": sha256(work / "INPUT_RECEIPT.json"),
            "MODEL_RECEIPT.json": sha256(model_receipt_path),
            "PREDICTIONS.npz": sha256(prediction_path),
            "RESULTS.json": sha256(docs / "RESULTS.json"),
            "CONTROL_TRACE_AUDIT.json": sha256(docs / "CONTROL_TRACE_AUDIT.json"),
        },
        "metric_change": {
            arm: {
                "original_overall_MiD": original_result["summaries"][arm]["overall_MiD"],
                "corrected_overall_MiD": result["summaries"][arm]["overall_MiD"],
                "original_MAE_s": original_result["diagnostics"][arm]["mae_seconds"],
                "corrected_MAE_s": result["diagnostics"][arm]["mae_seconds"],
            }
            for arm in ARMS
        },
        "reserved_rows_materialized": False,
        "paid_gpu": False,
    }
    (work / "CORRECTION_RECEIPT.json").write_text(
        json.dumps(correction_receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return result


def _report(result: dict[str, Any], path: Path) -> None:
    lines = [
        "# Correspondencia fotométrica RGB multiescala · dev32",
        "",
        f"Estado: **{result['status']}**. Variante `{result['variant']}`, distinta de S7.",
        "",
        "| Brazo | Overall MiD | MAE (s) | MedAE (s) | FR (%) |",
        "|---|---:|---:|---:|---:|",
    ]
    for arm in ARMS:
        summary = result["summaries"][arm]
        diagnostic = result["diagnostics"][arm]
        lines.append(
            f"| {arm} | {summary['overall_MiD']:.6f} | {diagnostic['mae_seconds']:.6f} | "
            f"{diagnostic['median_absolute_error_seconds']:.6f} | {summary['failed_rate']:.3f} |"
        )
    paired = result["paired_PHOTO_minus_BOX"]
    lines.extend(
        [
            "",
            "## Contraste pareado",
            "",
            f"Δ MiD PHOTO_MS − BOX_MS: **{paired['point']:.6f}** "
            "(bootstrap por recorrido 95 % "
            f"[{paired['ci95_low']:.6f}, {paired['ci95_high']:.6f}]).",
            "",
            "Ambos brazos cubren exactamente las mismas 69.448 filas y usan los mismos folds, "
            "historial, tiempos y cabeza. Los recortes preparados se abrieron solo cuando su shard "
            "era íntegramente dev32; los shards mixtos se evitaron y se recurrió a "
            "lectura raw puntual.",
            f"Observaciones preparadas: {result['input_route']['prepared_observations']}; "
            f"raw puntuales: {result['input_route']['raw_observations']}; shards mixtos no "
            f"abiertos: {result['input_route']['mixed_shards_never_opened']}.",
            f"PHOTO_MS tuvo al menos una correspondencia válida en "
            f"{result['input_support']['PHOTO_MS']['queries_with_at_least_one_valid_observation']} "
            "consultas; los casos restantes conservaron fila y máscara de invalidez.",
            "",
            "## Corrección de paridad de implementación",
            "",
            "Esta evidencia canónica es la reconstrucción corregida: tanto observaciones "
            "preparadas como raw usan `measure_cached_batch` (PyTorch) después de la misma "
            "proyección de ROI compartida a 128 px. No hubo ajuste, selección ni promoción.",
            "La ejecución original se preserva bajo `original_v1/`; el protocolo previo, "
            "el espécimen real de paridad y el recibo comparativo están en "
            "`CORRECTION_PROTOCOL.json`, `PARITY_SPECIMEN.json` y "
            "`artifacts/rgb_scale_matching_20261129/CORRECTION_RECEIPT.json`.",
            "La rama BOX_MS cambió en 1.932 filas de features (1.901 con cambio directo "
            "de slot). No cambió ningún `dt`, edad ni bit de validez. De 2.565 celdas "
            "de fase BOX distintas, 2.527 son diferencias <=1e-6 de la proyección "
            "float32; las 38 restantes (13 filas) corresponden todas a cajas que cruzan "
            "el ROI y por tanto son recortadas en el marco común de 128 px. También "
            "cambiaron 1.381 celdas de `roi_retained` por el cálculo de ROI efectivo "
            "entero. La auditoría reproducible está en `CONTROL_TRACE_AUDIT.json`.",
            "",
            "## Alcance",
            "",
            result["claim_boundary"],
            "La fórmula y el barrido se basan en el artículo y baseline Pixel MSE "
            "oficiales de TSTTC; esta implementación CPU es una adaptación, no una "
            "reproducción numérica del CUDA oficial.",
            "La trazabilidad y las diferencias exactas están documentadas en `SOURCES.md`.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    parity_parser = commands.add_parser("parity")
    parity_parser.add_argument("--query-index", type=Path, required=True)
    parity_parser.add_argument("--partition", type=Path, required=True)
    parity_parser.add_argument("--correction-protocol", type=Path, required=True)
    parity_parser.add_argument("--eap-root", type=Path, required=True)
    parity_parser.add_argument("--cache-root", type=Path, required=True)
    parity_parser.add_argument("--output", type=Path, required=True)
    prepare_parser = commands.add_parser("prepare")
    prepare_parser.add_argument("--query-index", type=Path, required=True)
    prepare_parser.add_argument("--partition", type=Path, required=True)
    prepare_parser.add_argument("--protocol", type=Path, required=True)
    prepare_parser.add_argument("--correction-protocol", type=Path, required=True)
    prepare_parser.add_argument("--eap-root", type=Path, required=True)
    prepare_parser.add_argument("--cache-root", type=Path, action="append", required=True)
    prepare_parser.add_argument("--work", type=Path, required=True)
    score_parser = commands.add_parser("score")
    score_parser.add_argument("--work", type=Path, required=True)
    score_parser.add_argument("--protocol", type=Path, required=True)
    score_parser.add_argument("--correction-protocol", type=Path, required=True)
    score_parser.add_argument("--partition", type=Path, required=True)
    score_parser.add_argument("--folds", type=Path, required=True)
    score_parser.add_argument("--owner", type=Path, required=True)
    score_parser.add_argument("--docs", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "parity":
        result = verify_real_specimen(
            query_index=args.query_index,
            partition=args.partition,
            correction_protocol=args.correction_protocol,
            eap_root=args.eap_root,
            cache_root=args.cache_root,
            output=args.output,
        )
    elif args.command == "prepare":
        result = prepare(
            query_index=args.query_index,
            partition=args.partition,
            protocol=args.protocol,
            correction_protocol=args.correction_protocol,
            eap_root=args.eap_root,
            cache_roots=args.cache_root,
            work=args.work,
        )
    else:
        result = score(
            work=args.work,
            protocol=args.protocol,
            correction_protocol=args.correction_protocol,
            partition=args.partition,
            folds=args.folds,
            owner=args.owner,
            docs=args.docs,
        )
    print(json.dumps(result, indent=2, sort_keys=True)[:12_000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
