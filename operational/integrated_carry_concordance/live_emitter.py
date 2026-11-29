"""Emit strict OOF RGB/carry/concordance predictions from live detector rows.

This is a label-free adapter.  It deliberately does not import a scorer or read
annotation/target paths.  The development panels are integration QA, not an
independent confirmation cohort.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from e_jepa_ttc.data.stage61_pair_feature_cache import PairFeatureBatch
from e_jepa_ttc.rgb_port.data import TarFrameReader, crop_uint8, square_from_current_box
from e_jepa_ttc.rgb_port.features import pair133, rgb_phase17
from e_jepa_ttc.simplex_t.model import TemporalConfig, TemporalRefiner
from e_jepa_ttc.training.stage61_pair_head import CachedPairDirectPhase
from operational.agreement_blend.evaluate import agreement_mask, phase_blend
from operational.clean_ttc_boost.run import BoostModel
from operational.dev32_outer.dev32_history import _sha256
from operational.final_refit.features import frozen_context_state
from operational.phase_geometry.geometry import RAW_FIELDS, learned_inputs, window_features
from operational.phase_geometry.heads import predict_head
from operational.phase_geometry.variants import scaled_phase20
from operational.rgb_port.infer_experts import clock_features
from operational.rgb_port.recipe import resolved_recipe
from operational.rgb_port.train_producers import build_producer, producer_features

ROOT = Path(__file__).resolve().parents[2]
FORBIDDEN = frozenset(
    {"target", "target_ttc", "truth", "truth_ttc", "annotation", "annotations", "labels_path"}
)
MANIFEST_KEYS = frozenset(
    {
        "cohort_id",
        "acquisition_group_id",
        "sequence_id",
        "query_id",
        "query_timestamp_us",
        "sensor_frame_timestamp_us",
        "rgb_source",
        "event_source",
        "calibration_source",
    }
)
SOURCE_KEYS = frozenset({"identity", "path", "sha256"})


def _canonical(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _member_sha256(root: Path, shard: str, member: str) -> str:
    with tarfile.open(root / shard, "r") as archive:
        stream = archive.extractfile(member)
        if stream is None:
            raise FileNotFoundError(member)
        with stream:
            return hashlib.sha256(stream.read()).hexdigest()


def _reject_forbidden(value: object) -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            if str(key).lower() in FORBIDDEN:
                raise ValueError(f"label-bearing key is forbidden: {key}")
            _reject_forbidden(child)
    elif isinstance(value, list):
        for child in value:
            _reject_forbidden(child)


def validate_manifest(payload: dict[str, Any]) -> list[dict[str, Any]]:
    if (
        set(payload) != {"schema", "rows"}
        or payload["schema"] != "phase_ttc_label_free_live_manifest_v1"
    ):
        raise ValueError("unknown manifest envelope")
    _reject_forbidden(payload)
    rows = payload["rows"]
    if not isinstance(rows, list) or not rows:
        raise ValueError("manifest rows must be a nonempty list")
    seen: set[tuple[str, str, str]] = set()
    for row in rows:
        if not isinstance(row, dict) or set(row) != MANIFEST_KEYS:
            raise ValueError("manifest row has missing or unknown keys")
        for field in ("rgb_source", "event_source", "calibration_source"):
            source = row[field]
            if (
                not isinstance(source, dict)
                or set(source) != SOURCE_KEYS
                or len(str(source["sha256"])) != 64
            ):
                raise ValueError(f"invalid {field}")
        key = (str(row["cohort_id"]), str(row["sequence_id"]), str(row["query_id"]))
        if key in seen:
            raise ValueError(f"duplicate row key: {key}")
        seen.add(key)
        # Sensor exposure and query clocks are distinct registered eAP/Garl
        # domains.  Their raw integer values must not be ordered directly.
        int(row["sensor_frame_timestamp_us"])
        int(row["query_timestamp_us"])
    return rows


def prepare_manifest(
    *, panel: str, timing: Path, tokens: Path, eap_root: Path, output: Path
) -> dict[str, Any]:
    """Build a target-free source manifest for every scheduled live query."""
    measured = json.loads(timing.read_text(encoding="utf-8"))
    event_receipt = json.loads(
        (ROOT / "docs/sota_20261121/event_detector226/TRAINING_RECEIPT.json").read_text(
            encoding="utf-8"
        )
    )
    event_inventory = event_receipt["source_hdf5_identity"]["files"]
    frozen = json.loads(tokens.read_text(encoding="utf-8"))
    emissions = measured["emissions"]["carry_previous"]
    index = pd.read_parquet(
        eap_root / "data/train.parquet",
        columns=[
            "sample_token",
            "sequence_id",
            "rgb_shard_path",
            "rgb_member_path",
            "events_path",
            "rgb_exposure_start_timestamp_us",
            "rgb_exposure_end_timestamp_us",
        ],
        filters=[("sequence_id", "in", list(frozen["sequence_ids"]))],
    )
    by_token = {str(row.sample_token): row for row in index.itertuples(index=False)}
    prior_by_token: dict[str, tuple[Any, Any]] = {}
    for _, sequence_rows in index.groupby(index.sequence_id.astype(str)):
        ordered = sequence_rows.sort_values("rgb_exposure_end_timestamp_us")
        records = list(ordered.itertuples(index=False))
        for older, prior, current in zip(records[:-2], records[1:-1], records[2:], strict=True):
            if int(prior.rgb_exposure_end_timestamp_us) <= int(
                current.rgb_exposure_start_timestamp_us
            ) and int(older.rgb_exposure_end_timestamp_us) <= int(
                prior.rgb_exposure_start_timestamp_us
            ):
                prior_by_token[str(current.sample_token)] = (older, prior)
    token_lookup: dict[tuple[str, int], Any] = {}
    offset = 0
    for sequence in frozen["sequence_ids"]:
        sequence_tokens = frozen["sample_tokens"][
            offset : offset + len(frozen["calendar"][sequence])
        ]
        offset += len(sequence_tokens)
        for calendar_row, token in zip(frozen["calendar"][sequence], sequence_tokens, strict=True):
            if str(token) not in prior_by_token:
                raise ValueError(f"no two fully exposed causal RGB predecessors for {token}")
            token_lookup[(str(sequence), int(calendar_row[0]))] = (
                by_token[str(token)],
                *prior_by_token[str(token)],
            )
    calibration = Path(measured["inputs"]["calibration_path"])
    calibration_hash = str(measured["inputs"]["calibration_sha256"])
    rows = []
    member_hashes: dict[tuple[str, str], str] = {}
    for sequence, ticks in emissions.items():
        for query_text, query_emissions in ticks.items():
            query = int(query_text)
            mapped, older, source = token_lookup[(str(sequence), query)]
            member_keys = [
                (str(item.rgb_shard_path), str(item.rgb_member_path)) for item in (older, source)
            ]
            for member_key in member_keys:
                member_hashes.setdefault(member_key, _member_sha256(eap_root, *member_key))
            rgb_identity = "||".join(f"{shard}::{member}" for shard, member in member_keys)
            rgb_digest = _canonical([member_hashes[key] for key in member_keys])
            for emission in query_emissions:
                track_id = str(emission["id"])
                rows.append(
                    {
                        "cohort_id": f"dev{panel}_development_exposed",
                        "acquisition_group_id": str(sequence),
                        "sequence_id": str(sequence),
                        "query_id": f"{sequence}:{query}:{track_id}",
                        "query_timestamp_us": query,
                        "sensor_frame_timestamp_us": int(source.rgb_exposure_end_timestamp_us),
                        "rgb_source": {
                            "identity": rgb_identity,
                            "path": "two_causal_rgb_members",
                            "sha256": rgb_digest,
                        },
                        "event_source": {
                            "identity": str(source.events_path),
                            "path": str(source.events_path),
                            "sha256": str(
                                event_inventory[str(sequence)]["prior_manifest"]["sha256"]
                            ),
                        },
                        "calibration_source": {
                            "identity": "pilot12_isotonic_GEO_LEARNED",
                            "path": str(calibration),
                            "sha256": calibration_hash,
                        },
                    }
                )
    payload = {"schema": "phase_ttc_label_free_live_manifest_v1", "rows": rows}
    validate_manifest(payload)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload


def _fold_map(panel_path: Path) -> dict[str, int]:
    panel = json.loads(panel_path.read_text(encoding="utf-8"))["folds"]
    mapping: dict[str, int] = {}
    for fold_text, roles in panel.items():
        for sequence in roles["V"]["sequences"]:
            if sequence in mapping:
                raise ValueError("sequence is V in multiple folds")
            mapping[str(sequence)] = int(fold_text)
    return mapping


def _models(
    checkpoint: dict[str, Any], recipe_path: Path, device: torch.device
) -> tuple[dict[str, torch.nn.Module], CachedPairDirectPhase, TemporalRefiner]:
    producers = {}
    for name in ("R_A5", "R_C2F"):
        recipe = resolved_recipe(
            recipe_path,
            fit_id=name,
            producer_population=1,
            role_manifest_sha256="0" * 64,
            microbatch_size=1,
        )
        model = build_producer(recipe).to(device).eval()
        model.load_state_dict(checkpoint["producer"][name], strict=True)
        producers[name] = model
    pair = CachedPairDirectPhase(dropout=0.05).eval()
    pair.load_state_dict(checkpoint["pair"], strict=True)
    context = TemporalRefiner(TemporalConfig(17, 160, "gru", "residual")).to(device).eval()
    context.load_state_dict(checkpoint["context"], strict=True)
    return producers, pair, context


def _geometry(times: list[int], boxes: list[list[float]], query: int) -> np.ndarray:
    values = window_features(np.asarray(times, np.int64), np.asarray(boxes, np.float64), query)
    raw = np.asarray([[values[name] for name in RAW_FIELDS]], np.float64)
    return learned_inputs(raw)[0]


def _crop_square(box: list[float]) -> tuple[int, int, int, int]:
    """Preserve finite subpixel detector boxes with an explicit one-pixel crop."""
    try:
        return square_from_current_box(box)
    except ValueError:
        x0, y0, x1, y1 = map(float, box)
        if not all(np.isfinite(box)) or x1 <= x0 or y1 <= y0:
            raise
        cx, cy = int(np.floor((x0 + x1) / 2)), int(np.floor((y0 + y1) / 2))
        return cx, cy, cx + 1, cy + 1


def emit(
    *,
    manifest: Path,
    timing: Path,
    panel_definition: Path,
    checkpoints: Path,
    recipe: Path,
    eap_root: Path,
    output_dir: Path,
    device: torch.device,
) -> dict[str, Any]:
    """Execute RGB weights and frozen concordance, then seal target-free rows."""
    if output_dir.exists():
        raise FileExistsError(output_dir)
    manifest_payload = json.loads(manifest.read_text(encoding="utf-8"))
    manifest_rows = validate_manifest(manifest_payload)
    manifest_lookup = {(r["cohort_id"], r["sequence_id"], r["query_id"]): r for r in manifest_rows}
    timing_payload = json.loads(timing.read_text(encoding="utf-8"))
    live = timing_payload["emissions"]["carry_previous"]
    tokens_hash = str(timing_payload["inputs"]["tokens_sha256"])
    token_candidates = (
        ROOT / "artifacts/sota_20261121/detector/track_followup_dev20/tokens.json",
        ROOT / "artifacts/sota_20261121/detector/track_followup_dev20_temporal/tokens.json",
    )
    token_path = next((path for path in token_candidates if _sha256(path) == tokens_hash), None)
    if token_path is None:
        raise ValueError("timing calendar hash has no admitted local token source")
    token_payload = json.loads(token_path.read_text(encoding="utf-8"))
    acquisition_cutoff = {
        (str(sequence), int(query)): int(cutoff)
        for sequence, calendar in token_payload["calendar"].items()
        for query, cutoff in calendar
    }
    calibration_paths = {Path(row["calibration_source"]["path"]) for row in manifest_rows}
    if any(not path.is_file() for path in calibration_paths):
        raise FileNotFoundError("calibration source is absent")
    for row in manifest_rows:
        if _sha256(Path(row["calibration_source"]["path"])) != row["calibration_source"]["sha256"]:
            raise ValueError("calibration source hash mismatch")
    folds = _fold_map(panel_definition)
    checkpoints_loaded: dict[
        int,
        tuple[
            dict[str, Any], dict[str, torch.nn.Module], CachedPairDirectPhase, TemporalRefiner, str
        ],
    ] = {}
    for fold in sorted(set(folds.values())):
        path = checkpoints / f"natural_concordance_fold{fold}_256/CHECKPOINT.pt"
        saved = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        producers, pair, context = _models(saved, recipe, device)
        checkpoints_loaded[fold] = saved, producers, pair, context, _sha256(path)
    media = pd.read_parquet(
        eap_root / "data/train.parquet",
        columns=[
            "sequence_id",
            "rgb_shard_path",
            "rgb_member_path",
            "rgb_exposure_start_timestamp_us",
            "rgb_exposure_end_timestamp_us",
        ],
        filters=[("sequence_id", "in", sorted(live))],
    )
    media_by_sequence = {
        sequence: frame.sort_values("rgb_exposure_end_timestamp_us")
        for sequence, frame in media.groupby(media.sequence_id.astype(str))
    }
    reader = TarFrameReader(eap_root, max_open=8)
    result_rows: list[dict[str, Any]] = []
    timings: list[float] = []
    verified_rgb_pairs: set[str] = set()
    frame_ages_us: list[int] = []
    pair_deltas_us: list[int] = []
    clock_parity_max_abs = 0.0
    seen_query_clock: set[tuple[str, int]] = set()
    part_dir = output_dir.with_name(output_dir.name + ".part")
    if part_dir.exists():
        raise FileExistsError(part_dir)
    part_dir.mkdir(parents=True)
    try:
        for sequence, ticks in live.items():
            sequence_started = time.perf_counter()
            sequence_row_start = len(result_rows)
            first_tick_seconds: float | None = None
            if sequence not in folds:
                raise ValueError(f"no strict OOF fold for {sequence}")
            fold = folds[sequence]
            saved, producers, pair, context, checkpoint_hash = checkpoints_loaded[fold]
            history: dict[str, list[dict[str, Any]]] = defaultdict(list)
            sequence_media = media_by_sequence[sequence]
            sensor_times = sequence_media.rgb_exposure_end_timestamp_us.to_numpy(np.int64)
            for query_text, emissions in sorted(ticks.items(), key=lambda item: int(item[0])):
                tick_started = time.perf_counter()
                query = int(query_text)
                cohort = next(r["cohort_id"] for r in manifest_rows if r["sequence_id"] == sequence)
                query_manifest = next(
                    r
                    for r in manifest_rows
                    if r["sequence_id"] == sequence and int(r["query_timestamp_us"]) == query
                )
                sensor = int(query_manifest["sensor_frame_timestamp_us"])
                position = int(np.searchsorted(sensor_times, sensor, side="right") - 1)
                if position < 1:
                    raise ValueError("query lacks two causal RGB frames")
                current_media, previous_media = (
                    sequence_media.iloc[position],
                    sequence_media.iloc[position - 1],
                )
                current_frame = reader.read_uint8(
                    str(current_media.rgb_shard_path), str(current_media.rgb_member_path)
                )
                previous_frame = reader.read_uint8(
                    str(previous_media.rgb_shard_path), str(previous_media.rgb_member_path)
                )
                tick_boxes = [list(map(float, emission["box"])) for emission in emissions]
                tick_rgb = np.stack(
                    [
                        np.stack(
                            (
                                crop_uint8(previous_frame, _crop_square(box)),
                                crop_uint8(current_frame, _crop_square(box)),
                            )
                        )
                        for box in tick_boxes
                    ]
                ).astype(np.float32) / np.float32(255.0)
                delta_s = max(1, sensor - int(previous_media.rgb_exposure_end_timestamp_us)) / 1e6
                images_batch = torch.from_numpy(tick_rgb).to(device)
                deltas_batch = torch.full(
                    (len(emissions), 1), float(delta_s), dtype=torch.float32, device=device
                )
                with torch.inference_mode():
                    outputs_batch = {
                        name: producer_features(model, images_batch, deltas_batch)
                        for name, model in producers.items()
                    }
                a5_batch = outputs_batch["R_A5"]
                support_batch = a5_batch["support"]
                pair_x_batch = pair133(
                    a5_batch["token128"],
                    deltas_batch[:, -1],
                    torch.stack(
                        (
                            support_batch[:, -1],
                            torch.minimum(support_batch[:, -2], support_batch[:, -1]),
                        ),
                        -1,
                    ),
                ).cpu()
                with torch.inference_mode():
                    pair_phase_batch = pair(PairFeatureBatch(pair_x_batch))
                experts_batch = torch.stack(
                    (
                        a5_batch["point_phase"].cpu(),
                        outputs_batch["R_C2F"]["point_phase"].cpu(),
                        pair_phase_batch,
                    ),
                    -1,
                )
                diag_a5 = torch.stack(
                    (
                        a5_batch["flow"].cpu(),
                        a5_batch["margin"].cpu(),
                        a5_batch["log_variance"].cpu(),
                    ),
                    -1,
                )
                c2f_batch = outputs_batch["R_C2F"]
                diag_c2f = torch.stack(
                    (
                        c2f_batch["flow"].cpu(),
                        c2f_batch["margin"].cpu(),
                        c2f_batch["log_variance"].cpu(),
                    ),
                    -1,
                )
                phase17_batch = rgb_phase17(
                    images_batch[:, -1].cpu(), diag_a5, diag_c2f, experts_batch
                ).numpy()
                mapped_start_sensor_us = int(
                    sequence_media.iloc[position + 1].rgb_exposure_start_timestamp_us
                )
                mapped_anchor_us = query + sensor - mapped_start_sensor_us
                if mapped_start_sensor_us != acquisition_cutoff[(sequence, query)]:
                    raise ValueError("mapped RGB start differs from calendar acquisition cutoff")
                if (sequence, query) not in seen_query_clock:
                    seen_query_clock.add((sequence, query))
                    frame_ages_us.append(query - mapped_anchor_us)
                    pair_deltas_us.append(
                        sensor - int(previous_media.rgb_exposure_end_timestamp_us)
                    )
                tick_observations: list[dict[str, Any]] = []
                tick_causals: list[list[dict[str, Any]]] = []
                context_x = np.zeros((len(emissions), 8, 17), np.float32)
                context_timing = np.zeros((len(emissions), 8, 4), np.float32)
                context_valid = np.zeros((len(emissions), 8), bool)
                geometry_batch = np.empty((len(emissions), 10), np.float64)
                for emission_index, emission in enumerate(emissions):
                    track = str(emission["id"])
                    observation = {
                        "phase17": phase17_batch[emission_index],
                        "experts": experts_batch[emission_index].numpy(),
                        "anchor_us": mapped_anchor_us,
                        "available_us": query,
                        "box": tick_boxes[emission_index],
                    }
                    causal = (history[track] + [observation])[-8:]
                    tick_observations.append(observation)
                    tick_causals.append(causal)
                    length = len(causal)
                    context_x[emission_index, -length:] = [
                        (o["phase17"] - saved["normalization_mean"]) / saved["normalization_scale"]
                        for o in causal
                    ]
                    context_valid[emission_index, -length:] = True
                    context_timing[emission_index, -length:] = clock_features(
                        [o["anchor_us"] for o in causal],
                        [o["available_us"] for o in causal],
                        query,
                    )
                    independent_timing = np.asarray(
                        [
                            [
                                (query - int(o["anchor_us"])) / 1e6,
                                (query - int(o["available_us"])) / 1e6,
                                (
                                    0.0
                                    if causal_index == 0
                                    else (
                                        int(o["anchor_us"])
                                        - int(causal[causal_index - 1]["anchor_us"])
                                    )
                                    / 1e6
                                ),
                                (int(o["available_us"]) - int(o["anchor_us"])) / 1e6,
                            ]
                            for causal_index, o in enumerate(causal)
                        ],
                        dtype=np.float32,
                    )
                    clock_parity_max_abs = max(
                        clock_parity_max_abs,
                        float(
                            np.max(
                                np.abs(
                                    context_timing[emission_index, -length:] - independent_timing
                                )
                            )
                        ),
                    )
                    geometry_batch[emission_index] = _geometry(
                        [o["available_us"] for o in causal],
                        [o["box"] for o in causal],
                        query,
                    )
                with torch.inference_mode():
                    block, width, _ = frozen_context_state(
                        context,
                        torch.from_numpy(context_x).to(device),
                        torch.from_numpy(context_timing).to(device),
                        torch.from_numpy(context_valid).to(device),
                        experts_batch.to(device),
                    )
                state_batch = block[:, 160:170].cpu().numpy()
                design_batch = np.concatenate(
                    (scaled_phase20(state_batch)[:, :10], geometry_batch), axis=1
                )
                control_batch = predict_head(
                    saved["head"], design_batch, state_batch[:, 0], width.cpu().numpy()
                )["ttc"]
                boost_batch = BoostModel(saved["boost_estimator"]).predict_ttc(geometry_batch)
                activated_batch = agreement_mask(control_batch, boost_batch, 2.0)
                candidate_batch = np.where(
                    activated_batch, phase_blend(control_batch, boost_batch), control_batch
                )
                for emission_index, emission in enumerate(emissions):
                    began = time.perf_counter_ns()
                    track = str(emission["id"])
                    manifest_key = (cohort, sequence, f"{sequence}:{query}:{track}")
                    if manifest_key not in manifest_lookup:
                        raise ValueError("live emission is absent from sealed manifest")
                    manifest_row = manifest_lookup[manifest_key]
                    actual_identity = "||".join(
                        (
                            f"{previous_media.rgb_shard_path}::{previous_media.rgb_member_path}",
                            f"{current_media.rgb_shard_path}::{current_media.rgb_member_path}",
                        )
                    )
                    if actual_identity != manifest_row["rgb_source"]["identity"]:
                        raise ValueError("consumed RGB pair differs from sealed source")
                    if actual_identity not in verified_rgb_pairs:
                        actual_rgb_hash = _canonical(
                            [
                                _member_sha256(
                                    eap_root,
                                    str(previous_media.rgb_shard_path),
                                    str(previous_media.rgb_member_path),
                                ),
                                _member_sha256(
                                    eap_root,
                                    str(current_media.rgb_shard_path),
                                    str(current_media.rgb_member_path),
                                ),
                            ]
                        )
                        if actual_rgb_hash != manifest_row["rgb_source"]["sha256"]:
                            raise ValueError("consumed RGB pair hash differs from sealed source")
                        verified_rgb_pairs.add(actual_identity)
                    box = tick_boxes[emission_index]
                    causal = tick_causals[emission_index]
                    control = float(control_batch[emission_index])
                    boost = float(boost_batch[emission_index])
                    activated = bool(activated_batch[emission_index])
                    candidate = float(candidate_batch[emission_index])
                    features = design_batch[emission_index].astype(float).tolist()
                    decision = "phase_blend" if activated else "control"
                    history[track].append(tick_observations[emission_index])
                    capture_us, available_us = query, query
                    if not (capture_us <= available_us <= query):
                        raise ValueError("noncausal emission clock")
                    timings.append((time.perf_counter_ns() - began) / 1e6)
                    result_rows.append(
                        {
                            "cohort_id": cohort,
                            "sequence_id": sequence,
                            "query_id": f"{sequence}:{query}:{track}",
                            "capture_us": capture_us,
                            "available_us": available_us,
                            "sensor_frame_timestamp_us": sensor,
                            "mapped_sensor_anchor_us": mapped_anchor_us,
                            "mapped_current_frame_start_sensor_us": mapped_start_sensor_us,
                            "mapped_current_frame_identity": (
                                f"{sequence_media.iloc[position + 1].rgb_shard_path}::"
                                f"{sequence_media.iloc[position + 1].rgb_member_path}"
                            ),
                            "route_fold": fold,
                            "checkpoint_sha256": checkpoint_hash,
                            "track_id": track,
                            "carried_box_xyxy": box,
                            "concordance_features": features,
                            "concordance_activated": activated,
                            "concordance_decision": decision,
                            "control_ttc_s": control,
                            "boost_ttc_s": boost,
                            "candidate_ttc_s": candidate,
                            "original_geo_learned_ttc_s": (
                                float(emission["ttc"]["GEO_LEARNED"])
                                if emission.get("ttc", {}).get("GEO_LEARNED") is not None
                                else None
                            ),
                        }
                    )
                tick_seconds = time.perf_counter() - tick_started
                if first_tick_seconds is None:
                    first_tick_seconds = tick_seconds
                    print(
                        json.dumps(
                            {
                                "sequence_id": sequence,
                                "first_tick_seconds": first_tick_seconds,
                                "rows": len(emissions),
                            }
                        ),
                        flush=True,
                    )
            sequence_rows = result_rows[sequence_row_start:]
            (part_dir / f"{sequence}.jsonl").write_text(
                "".join(
                    json.dumps(row, sort_keys=True, allow_nan=False) + "\n" for row in sequence_rows
                ),
                encoding="utf-8",
            )
            print(
                json.dumps(
                    {
                        "sequence_id": sequence,
                        "status": "PART_COMPLETE",
                        "rows": len(sequence_rows),
                        "seconds": time.perf_counter() - sequence_started,
                    }
                ),
                flush=True,
            )
    finally:
        reader.close()
    output_dir.mkdir(parents=True)
    predictions = output_dir / "PREDICTIONS.jsonl"
    predictions.write_text(
        "".join(json.dumps(row, sort_keys=True, allow_nan=False) + "\n" for row in result_rows),
        encoding="utf-8",
    )
    age_reference_path = ROOT / "docs/sota_20261121/integrated_carry_concordance/FRAME_AGE.json"
    age_reference = json.loads(age_reference_path.read_text(encoding="utf-8"))
    expected_clock = next(
        row
        for row in age_reference["calendars_in_input_order"]
        if row["calendar_sha256"] == tokens_hash
    )
    observed_age_ms = (
        np.asarray(
            [
                np.min(frame_ages_us),
                np.median(frame_ages_us),
                np.percentile(frame_ages_us, 95),
                np.max(frame_ages_us),
            ]
        )
        / 1000.0
    )
    observed_delta_ms = (
        np.asarray(
            [
                np.min(pair_deltas_us),
                np.median(pair_deltas_us),
                np.percentile(pair_deltas_us, 95),
                np.max(pair_deltas_us),
            ]
        )
        / 1000.0
    )
    clock_reference_pass = bool(
        np.allclose(observed_age_ms, expected_clock["rgb_age_ms_min_p50_p95_max"], atol=1e-9)
        and np.allclose(
            observed_delta_ms,
            expected_clock["rgb_pair_end_interval_ms_min_p50_p95_max"],
            atol=1e-9,
        )
        and len(seen_query_clock) == int(expected_clock["ticks"])
    )
    if not clock_reference_pass:
        raise ValueError("selected RGB clock distribution differs from signed FRAME_AGE reference")
    receipt = {
        "schema": "phase_ttc_live_integrated_carry_concordance_receipt_v1",
        "status": "BLIND_COMPLETE",
        "scope": "development-exposed integration QA; not independent confirmation",
        "panel": next(iter(result_rows))["cohort_id"],
        "rows": len(result_rows),
        "manifest_sha256": _sha256(manifest),
        "timing_source_sha256": _sha256(timing),
        "tokens_sha256": tokens_hash,
        "executed_source_sha256": _sha256(Path(__file__)),
        "panel_definition_sha256": _sha256(panel_definition),
        "producer_recipe_sha256": _sha256(recipe),
        "checkpoint_sha256_by_fold": {
            str(fold): value[4] for fold, value in checkpoints_loaded.items()
        },
        "predictions_sha256": _sha256(predictions),
        "strict_route_oof": True,
        "labels_opened": False,
        "scoring_performed": False,
        "latency_boundary": (
            "per-object post-producer diagnostic only; excludes batched RGB producers, "
            "detector replay and disk source staging; not integrated latency"
        ),
        "clock_contract": (
            "eAP sensor exposure and Garl query are distinct domains; selected RGB exposure "
            "ends before the mapped current exposure starts; capture/available/query are in "
            "the Garl query domain"
        ),
        "clock_fixture": {
            "status": ("PASS" if clock_parity_max_abs == 0.0 and clock_reference_pass else "FAIL"),
            "frame_age_reference_sha256": _sha256(age_reference_path),
            "selected_frame_pairs_sha256": expected_clock["selected_frame_pairs_sha256"],
            "mapped_start_equals_calendar_cutoff_rows": len(seen_query_clock),
            "clock_features_max_abs_difference": clock_parity_max_abs,
            "frame_age_us": {
                "minimum": int(np.min(frame_ages_us)),
                "median": float(np.median(frame_ages_us)),
                "p95": float(np.percentile(frame_ages_us, 95)),
                "maximum": int(np.max(frame_ages_us)),
            },
            "pair_delta_us": {
                "minimum": int(np.min(pair_deltas_us)),
                "median": float(np.median(pair_deltas_us)),
                "p95": float(np.percentile(pair_deltas_us, 95)),
                "maximum": int(np.max(pair_deltas_us)),
            },
            "availability_semantics": (
                "capture_us=available_us=query_us is a logical benchmark availability "
                "assumption, not measured physical arrival or compute latency"
            ),
        },
        "post_producer_diagnostic_ms": {
            "median": float(np.median(timings)),
            "p95": float(np.percentile(timings, 95)),
            "maximum": float(np.max(timings)),
        },
    }
    (output_dir / "SEAL.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "emit"))
    parser.add_argument("--panel", choices=("226", "264"), required=True)
    parser.add_argument("--eap-root", type=Path, default=Path(r"E:\eAP_dataset"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--device",
        type=torch.device,
        default=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
    )
    args = parser.parse_args()
    suffix = "" if args.panel == "226" else "264"
    timing = ROOT / f"docs/sota_20261121/event_detector_memory/TIMING{suffix}_MEASUREMENT.json"
    tokens = ROOT / (
        "artifacts/sota_20261121/detector/track_followup_dev20/tokens.json"
        if args.panel == "226"
        else "artifacts/sota_20261121/detector/track_followup_dev20_temporal/tokens.json"
    )
    manifest = args.output_dir / "MANIFEST.json"
    if args.action == "prepare":
        prepare_manifest(
            panel=args.panel, timing=timing, tokens=tokens, eap_root=args.eap_root, output=manifest
        )
    else:
        receipt = emit(
            manifest=manifest,
            timing=timing,
            panel_definition=ROOT
            / "docs/sota_20261121/dev32_outer/natural_concordance/PANEL/PANEL.json",
            checkpoints=ROOT / "artifacts/dev32_outer",
            recipe=ROOT / "configs/rgb_port/producers.json",
            eap_root=args.eap_root,
            output_dir=args.output_dir / "blind",
            device=args.device,
        )
        print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
