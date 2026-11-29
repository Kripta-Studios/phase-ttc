"""Build, replay, seal and score the frozen detector-association replication on dev20."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from e_jepa_ttc.detection.causal_tracker import (
    CausalMultiObjectTracker,
    TrackAssignment,
)
from operational.detector.partition import validate_manifest
from operational.detector.run_learned_control import select_projected
from operational.detector.run_motion import ARMS, _sequence_counts, paired_sequence_bootstrap
from operational.detector.track_followup.run import (
    TRACKER_CONFIG,
    assert_same_box_multisets,
    observations_from_projected,
    paired_ttc_support,
)
from operational.detector.track_followup.tracker import PersistentCausalTracker

ROOT = Path(__file__).resolve().parents[3]
PARTITION = ROOT / "docs/sota_20261121/detector/PARTITION.json"
PROTOCOL = ROOT / "docs/sota_20261121/detector/track_followup_dev20/PROTOCOL.md"
DESIGN = ROOT / "docs/sota_20261121/detector/track_followup_dev20/DESIGN.md"
TOKENS = ROOT / "artifacts/sota_20261121/detector/track_followup_dev20/tokens.json"
INFERENCE_DIRECTORY = (
    ROOT / "artifacts/sota_20261121/detector/track_followup_dev20/inference_sequences"
)
CHECKPOINT_SHA256 = "dc0ce304ad1c8a791ef66395be85b09f22526bc11a834472dcb18ce16384e338"
SEED = 20261129
REPLICATES = 10_000
LENGTH = 16
WARMUP = 8
STEP_US = 100_000
MAX_REGIONS = 32


def sha256_file(path: Path) -> str:
    """Hash a file incrementally."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def save_json(path: Path, value: object) -> None:
    """Write deterministic finite JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )


def development20(partition: Mapping[str, Any]) -> tuple[str, ...]:
    """Derive the exact non-pilot development population and reject reserved overlap."""
    validate_manifest(partition)
    development = set(map(str, partition["development_sequence_ids"]))
    pilot = set(map(str, partition["pilot_sequence_ids"]))
    sealed = set(map(str, partition["sealed_sequence_ids"]))
    result = tuple(sorted(development - pilot))
    if len(result) != 20 or set(result) & sealed or development != set(result) | pilot:
        raise ValueError("partition does not define an exact disjoint dev20 population")
    return result


def _clock_rows(
    garl_index: Path, sequence_ids: Sequence[str]
) -> dict[str, dict[int, dict[str, Any]]]:
    fields = [
        "sequence_id",
        "timestamp_us",
        "frame_timestamps_us",
        "event_windows_us",
        "rgb_member_paths",
    ]
    allowed = set(sequence_ids)
    rows = pd.read_parquet(
        garl_index,
        columns=fields,
        filters=[("sequence_id", "in", sorted(allowed))],
    )
    clocks: dict[str, dict[int, dict[str, Any]]] = {item: {} for item in sequence_ids}
    for row in rows.loc[rows.sequence_id.isin(allowed)].itertuples(index=False):
        timestamp = int(row.timestamp_us)
        if int(row.frame_timestamps_us[-1]) != timestamp:
            raise ValueError("unexpected current RGB timestamp")
        value = {
            "event_end_us": int(row.event_windows_us[-1][1]),
            "rgb_member_path": str(row.rgb_member_paths[-1]),
        }
        previous = clocks[str(row.sequence_id)].setdefault(timestamp, value)
        if previous != value:
            raise ValueError("inconsistent label-blind clock or RGB identity")
    if any(not values for values in clocks.values()):
        raise ValueError("development sequence missing from public clock index")
    return clocks


def build_tokens(eap_index: Path, garl_index: Path, output: Path) -> dict[str, Any]:
    """Select the dev20 calendar using public clocks only and crosswalk it to RGB tokens."""
    partition = json.loads(PARTITION.read_text(encoding="utf-8"))
    sequence_ids = development20(partition)
    clocks = _clock_rows(garl_index, sequence_ids)
    rng = np.random.default_rng(SEED)
    calendar: dict[str, list[list[int]]] = {}
    members: list[tuple[str, str]] = []
    for sequence_id in sequence_ids:
        stamps = np.asarray(sorted(clocks[sequence_id]), dtype=np.int64)
        starts = np.flatnonzero(
            stamps[LENGTH - 1 :] - stamps[: 1 - LENGTH] == (LENGTH - 1) * STEP_US
        )
        starts = np.asarray(
            [
                index
                for index in starts
                if np.all(np.diff(stamps[index : index + LENGTH]) == STEP_US)
            ],
            dtype=np.int64,
        )
        if not len(starts):
            raise ValueError(f"no valid causal clip for {sequence_id}")
        first = int(rng.choice(starts))
        selected = stamps[first : first + LENGTH]
        calendar[sequence_id] = [
            [int(stamp), int(clocks[sequence_id][int(stamp)]["event_end_us"])]
            for stamp in selected
        ]
        members.extend(
            (sequence_id, clocks[sequence_id][int(stamp)]["rgb_member_path"])
            for stamp in selected
        )

    eap = pd.read_parquet(
        eap_index,
        columns=["sequence_id", "sample_token", "rgb_member_path"],
        filters=[("sequence_id", "in", list(sequence_ids))],
    )
    lookup: dict[tuple[str, str], str] = {}
    for row in eap.loc[eap.sequence_id.isin(sequence_ids)].itertuples(index=False):
        key = (str(row.sequence_id), str(row.rgb_member_path))
        token = str(row.sample_token)
        if key in lookup and lookup[key] != token:
            raise ValueError("ambiguous EAP RGB token crosswalk")
        lookup[key] = token
    missing = [key for key in members if key not in lookup]
    if missing:
        raise ValueError(f"missing EAP token crosswalk ({len(missing)} members)")
    sample_tokens = [lookup[key] for key in members]
    if len(sample_tokens) != 320 or len(set(sample_tokens)) != 320:
        raise ValueError("dev20 must contain 320 unique RGB tokens")
    payload = {
        "schema": "phase_ttc_track_followup_dev20_tokens_v1",
        "selection_seed": SEED,
        "sequence_ids": list(sequence_ids),
        "calendar": calendar,
        "sample_tokens": sample_tokens,
        "history_instants_per_sequence": WARMUP,
        "scored_instants_per_sequence": LENGTH - WARMUP,
        "reserved_overlap": sorted(set(sequence_ids) & set(partition["sealed_sequence_ids"])),
        "source_media_sha256": sha256_file(eap_index),
        "sources": {
            "partition_sha256": sha256_file(PARTITION),
            "eap_index_sha256": sha256_file(eap_index),
            "garl_public_index_sha256": sha256_file(garl_index),
            "fields_read_from_garl": [
                "sequence_id",
                "timestamp_us",
                "frame_timestamps_us",
                "event_windows_us",
                "rgb_member_paths",
            ],
            "reference_fields_read": [],
        },
    }
    if payload["reserved_overlap"]:
        raise ValueError("reserved sequence reached dev20 calendar")
    save_json(output, payload)
    sequence_directory = output.parent / "token_sequences"
    for offset, sequence_id in enumerate(sequence_ids):
        sequence_tokens = sample_tokens[offset * LENGTH : (offset + 1) * LENGTH]
        save_json(
            sequence_directory / f"{sequence_id}.json",
            {
                "schema": "phase_ttc_track_followup_dev20_sequence_tokens_v1",
                "sequence_id": sequence_id,
                "sample_tokens": sequence_tokens,
                "source_media_sha256": payload["source_media_sha256"],
                "parent_tokens_sha256": sha256_file(output),
            },
        )
    return payload


def _load_inference_reports(tokens: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, str]]:
    predictions: dict[str, Any] = {}
    hashes: dict[str, str] = {}
    expected_tokens = list(map(str, tokens["sample_tokens"]))
    for sequence_id in tokens["sequence_ids"]:
        path = INFERENCE_DIRECTORY / f"{sequence_id}.json"
        report = json.loads(path.read_text(encoding="utf-8"))
        sequence_tokens = [
            token for token in expected_tokens if token.startswith(sequence_id + ":")
        ]
        if report.get("sample_tokens") != sequence_tokens:
            raise ValueError(f"inference token mismatch for {sequence_id}")
        if report.get("checkpoint_sha256") != CHECKPOINT_SHA256:
            raise ValueError(f"detector checkpoint mismatch for {sequence_id}")
        if (
            report.get("ground_truth_in_output") is not False
            or report.get("model_targets_argument") is not None
        ):
            raise ValueError(f"non-label-free inference report for {sequence_id}")
        if report.get("source_media_sha256") != tokens["source_media_sha256"]:
            raise ValueError(f"media index mismatch for {sequence_id}")
        predictions.update(report["predictions"])
        hashes[sequence_id] = sha256_file(path)
    if list(predictions) != expected_tokens:
        raise ValueError("merged inference order or population mismatch")
    return predictions, hashes


def _contract(heads: Mapping[str, Any], inference_hashes: Mapping[str, str]) -> dict[str, Any]:
    """Bind all label-free producer dependencies before reference loading."""
    return {
        "protocol_sha256": sha256_file(PROTOCOL),
        "design_sha256": sha256_file(DESIGN),
        "runner_sha256": sha256_file(Path(__file__)),
        "persistent_tracker_sha256": sha256_file(
            ROOT / "operational/detector/track_followup/tracker.py"
        ),
        "original_tracker_sha256": sha256_file(
            ROOT / "src/e_jepa_ttc/detection/causal_tracker.py"
        ),
        "partition_sha256": sha256_file(PARTITION),
        "tokens_sha256": sha256_file(TOKENS),
        "inference_report_sha256": dict(sorted(inference_hashes.items())),
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "persistent_tracker_config": TRACKER_CONFIG,
        "original_tracker_config": "CausalMultiObjectTracker defaults",
        "maximum_regions": MAX_REGIONS,
        "ranking": "score_desc_then_serialized_geometry",
        "head_checkpoints": {name: heads[name].sha256 for name in ARMS},
    }


def _run_assignment(
    assignments: Sequence[TrackAssignment],
    histories: dict[str, dict[int, Any]],
    heads: Mapping[str, Any],
    now: int,
    integrals: Mapping[int, np.ndarray],
    *,
    persistent: bool,
    emit_ttc: bool,
) -> list[dict[str, Any]]:
    from operational import per_object_events as pilot

    current = []
    for assignment in assignments:
        track_id = (
            assignment.track.object_id if persistent else assignment.track.track_id
        )
        box = [float(value) for value in assignment.detection.event_square]
        history = histories.setdefault(track_id, {})
        history[now] = box
        ttc = (
            pilot.predict_heads(dict(heads), history, now, dict(integrals))
            if emit_ttc and assignment.phase_admissible
            else {}
        )
        current.append({"id": track_id, "box": box, "ttc": ttc})
    return current


def predict(raw: Path, eap_root: Path, output: Path) -> None:
    """Replay identical detector boxes through both frozen associations and seal outputs."""
    import torch

    from e_jepa_ttc.data.eap import EAPEventReader
    from operational.saturation_scale import content_scale as cs
    from operational.variant_latency.run import HeadRunner

    if output.exists():
        raise FileExistsError("choose a new output directory; prior evidence is immutable")
    tokens = json.loads(TOKENS.read_text(encoding="utf-8"))
    partition = json.loads(PARTITION.read_text(encoding="utf-8"))
    if tuple(tokens["sequence_ids"]) != development20(partition) or tokens["reserved_overlap"]:
        raise ValueError("token population differs from frozen dev20")
    inference, inference_hashes = _load_inference_reports(tokens)
    media = pd.read_parquet(
        eap_root / "data/train.parquet",
        columns=["sample_token", "sequence_id", "K_event", "T_event_ego"],
        filters=[("sequence_id", "in", list(tokens["sequence_ids"]))],
    ).set_index("sample_token")
    heads = {name: HeadRunner(name, ROOT, "cpu") for name in ARMS}
    torch.set_num_threads(1)  # type: ignore[attr-defined]
    token_iterator = iter(tokens["sample_tokens"])
    arms: dict[str, dict[str, Any]] = {"followup": {}, "original": {}}
    timing: dict[str, Any] = {}
    for sequence_id in tokens["sequence_ids"]:
        follow_tracker = PersistentCausalTracker(**TRACKER_CONFIG)
        original_tracker = CausalMultiObjectTracker()
        histories = {"followup": {}, "original": {}}
        integrals: dict[int, np.ndarray] = {}
        for value in arms.values():
            value[sequence_id] = {}
        reader = EAPEventReader(raw / "data/train" / sequence_id / "events.h5")
        began = time.perf_counter()
        reader.open()
        try:
            for step, (now_value, event_end_value) in enumerate(tokens["calendar"][sequence_id]):
                now, event_end = int(now_value), int(event_end_value)
                token = next(token_iterator)
                if not token.startswith(sequence_id + ":"):
                    raise ValueError("token order differs from calendar")
                row = media.loc[token]
                projected = select_projected(inference[token], row.K_event, row.T_event_ego)
                observations = observations_from_projected(projected)
                follow_assignments = follow_tracker.update(now, observations).assignments
                original_assignments = original_tracker.update(now, observations).assignments
                end = event_end // 1000 * 1000
                packet = reader.read_window(end - cs.TAU_US, end)
                integral = cs.integral_image(packet["x"], packet["y"])
                integrals[now] = integral
                integrals.pop(now - 7 * STEP_US, None)
                if step >= WARMUP:
                    arms["followup"][sequence_id][str(now)] = _run_assignment(
                        follow_assignments,
                        histories["followup"],
                        heads,
                        now,
                        integrals,
                        persistent=True,
                        emit_ttc=True,
                    )
                    arms["original"][sequence_id][str(now)] = _run_assignment(
                        original_assignments,
                        histories["original"],
                        heads,
                        now,
                        integrals,
                        persistent=False,
                        emit_ttc=True,
                    )
                else:
                    # Warmup histories are required for the first scored TTC estimate.
                    _run_assignment(
                        follow_assignments, histories["followup"], {}, now, integrals,
                        persistent=True,
                        emit_ttc=False,
                    )
                    _run_assignment(
                        original_assignments, histories["original"], {}, now, integrals,
                        persistent=False,
                        emit_ttc=False,
                    )
        finally:
            reader.close()
        timing[sequence_id] = {"elapsed_seconds": time.perf_counter() - began}
        print(f"{sequence_id}: associated", flush=True)
    try:
        next(token_iterator)
    except StopIteration:
        pass
    else:
        raise ValueError("unused inference token")
    assert_same_box_multisets(arms["followup"], arms["original"])
    payload = {"schedule": tokens["calendar"], "arms": arms, "timing_by_sequence": timing}
    output.mkdir(parents=True)
    predictions_path = output / "predictions.json"
    save_json(predictions_path, payload)
    save_json(
        output / "seal.json",
        {
            "artifact_type": "phase_ttc_track_followup_dev20_seal_v1",
            "predictions_sha256": sha256_file(predictions_path),
            "contract": _contract(heads, inference_hashes),
            "labels_opened": False,
        },
    )
    print(f"sealed {sha256_file(predictions_path)}", flush=True)


def _sequence_error_values(
    frames: Mapping[str, Any], truth: Mapping[str, Any], threshold: float, arm: str
) -> dict[str, list[float]]:
    from operational.detector.track_followup.run import _matched_predictions

    matches = _matched_predictions(frames, truth, threshold)
    values: dict[str, list[float]] = defaultdict(list)
    for key, (prediction, reference_ttc) in matches.items():
        estimate = prediction.get("ttc", {}).get(arm)
        if estimate is not None and math.isfinite(reference_ttc):
            values[key[0]].append(abs(float(estimate) - reference_ttc))
    for sequence_id in truth:
        values.setdefault(sequence_id, [])
    return dict(values)


def _cluster_mae_bootstrap(values: Mapping[str, Sequence[float]]) -> dict[str, Any]:
    sequences = sorted(values)
    pooled = [value for sequence in sequences for value in values[sequence]]
    if not pooled:
        return {"point_seconds": None, "ci95_seconds": [None, None], "denominator": 0}
    rng = np.random.default_rng(SEED)
    estimates = np.empty(REPLICATES, dtype=np.float64)
    for index in range(REPLICATES):
        sampled = rng.choice(sequences, len(sequences), replace=True)
        draw = [value for sequence in sampled for value in values[str(sequence)]]
        estimates[index] = np.mean(draw) if draw else np.nan
    finite = estimates[np.isfinite(estimates)]
    return {
        "point_seconds": float(np.mean(pooled)),
        "ci95_seconds": [float(x) for x in np.quantile(finite, [0.025, 0.975])],
        "denominator": len(pooled),
        "replicates": REPLICATES,
        "finite_replicates": len(finite),
        "seed": SEED,
        "unit": "sequence",
    }


def _paired_common_delta_bootstrap(
    followup: Mapping[str, Any], original: Mapping[str, Any], truth: Mapping[str, Any],
    threshold: float, arm: str,
) -> dict[str, Any]:
    from operational.detector.track_followup.run import _matched_predictions

    left = _matched_predictions(followup, truth, threshold)
    right = _matched_predictions(original, truth, threshold)
    common = sorted(
        key for key in set(left) & set(right)
        if left[key][0].get("ttc", {}).get(arm) is not None
        and right[key][0].get("ttc", {}).get(arm) is not None
        and math.isfinite(left[key][1])
    )
    by_sequence: dict[str, list[float]] = defaultdict(list)
    for key in common:
        truth_ttc = left[key][1]
        follow_error = abs(float(left[key][0]["ttc"][arm]) - truth_ttc)
        original_error = abs(float(right[key][0]["ttc"][arm]) - truth_ttc)
        by_sequence[key[0]].append(follow_error - original_error)
    for sequence_id in truth:
        by_sequence.setdefault(sequence_id, [])
    sequences = sorted(by_sequence)
    pooled = [value for values in by_sequence.values() for value in values]
    if not pooled:
        return {"point_seconds": None, "ci95_seconds": [None, None], "denominator": 0}
    rng = np.random.default_rng(SEED)
    estimates = np.empty(REPLICATES, dtype=np.float64)
    for index in range(REPLICATES):
        sampled = rng.choice(sequences, len(sequences), replace=True)
        draw = [value for sequence in sampled for value in by_sequence[str(sequence)]]
        estimates[index] = np.mean(draw) if draw else np.nan
    finite = estimates[np.isfinite(estimates)]
    return {
        "estimand": "followup_common_mae_minus_original_common_mae_seconds",
        "point_seconds": float(np.mean(pooled)),
        "ci95_seconds": [float(x) for x in np.quantile(finite, [0.025, 0.975])],
        "denominator": len(pooled),
        "replicates": REPLICATES,
        "finite_replicates": len(finite),
        "seed": SEED,
        "unit": "sequence",
    }


def score(output: Path, garl_root: Path, report_directory: Path) -> None:
    """Verify the label-free seal, then load references exactly once and report all outcomes."""
    from operational import per_object_events as pilot
    from operational.variant_latency.run import HeadRunner

    predictions_path, seal_path = output / "predictions.json", output / "seal.json"
    tokens = json.loads(TOKENS.read_text(encoding="utf-8"))
    _, inference_hashes = _load_inference_reports(tokens)
    heads = {name: HeadRunner(name, ROOT, "cpu") for name in ARMS}
    seal = json.loads(seal_path.read_text(encoding="utf-8"))
    if seal.get("predictions_sha256") != sha256_file(predictions_path):
        raise ValueError("prediction seal mismatch")
    if seal.get("contract") != _contract(heads, inference_hashes):
        raise ValueError("label-free contract mismatch")
    predictions = json.loads(predictions_path.read_text(encoding="utf-8"))
    # This is the first call that reads boxes and TTC references.
    truth = pilot.references(garl_root, predictions["schedule"])
    followup = predictions["arms"]["followup"]
    original = predictions["arms"]["original"]
    assert_same_box_multisets(followup, original)
    scores: dict[str, Any] = {}
    support: dict[str, Any] = {}
    coverage_bootstrap: dict[str, Any] = {}
    error_bootstrap: dict[str, Any] = {}
    common_delta_bootstrap: dict[str, Any] = {}
    for threshold in (0.5, 0.3):
        key = str(threshold)
        scores[key] = {
            "followup": pilot.score(followup, truth, threshold),
            "original": pilot.score(original, truth, threshold),
        }
        support[key] = {
            arm: paired_ttc_support(followup, original, truth, threshold, arm) for arm in ARMS
        }
        coverage_bootstrap[key] = {
            arm: paired_sequence_bootstrap(
                _sequence_counts(followup, truth, threshold, arm),
                _sequence_counts(original, truth, threshold, arm),
                seed=SEED,
                replicates=REPLICATES,
            )
            for arm in ARMS
        }
        error_bootstrap[key] = {
            tracker_name: {
                arm: _cluster_mae_bootstrap(
                    _sequence_error_values(frames, truth, threshold, arm)
                )
                for arm in ARMS
            }
            for tracker_name, frames in (("followup", followup), ("original", original))
        }
        common_delta_bootstrap[key] = {
            arm: _paired_common_delta_bootstrap(
                followup, original, truth, threshold, arm
            )
            for arm in ARMS
        }
    localization_identical = all(
        scores[threshold]["followup"][field] == scores[threshold]["original"][field]
        for threshold in ("0.5", "0.3")
        for field in ("objects", "instants", "proposals", "matched")
    )
    positive = all(
        coverage_bootstrap["0.5"][arm]["point_percentage_points"] > 0
        and coverage_bootstrap["0.5"][arm]["ci95_percentage_points"][0] >= 0
        for arm in ARMS
    )
    noninferior = all(
        support["0.5"][arm]["followup_common_mae_seconds"]
        <= support["0.5"][arm]["original_common_mae_seconds"] + 0.5
        for arm in ARMS
    )
    gates = {
        "localization_identical": localization_identical,
        "positive_ttc_coverage_delta_ci_lower_nonnegative": positive,
        "common_support_mae_noninferior_0_5_seconds": noninferior,
        "primary_replication": localization_identical and positive and noninferior,
    }
    results = {
        "artifact_type": "phase_ttc_track_followup_dev20_results_v1",
        "status": "complete_development_exposed_dev20",
        "prediction_sha256": sha256_file(predictions_path),
        "protocol_sha256": sha256_file(PROTOCOL),
        "population": {
            "sequences": len(truth),
            "sequence_ids": list(tokens["sequence_ids"]),
            "scored_instants": len(truth) * (LENGTH - WARMUP),
            "reserved_overlap": [],
        },
        "scores": scores,
        "support": support,
        "paired_ttc_coverage_bootstrap": coverage_bootstrap,
        "mae_sequence_bootstrap": error_bootstrap,
        "paired_common_mae_delta_bootstrap": common_delta_bootstrap,
        "success_gates": gates,
        "timing_by_sequence": predictions["timing_by_sequence"],
        "claim_boundary": "remaining dev20 in historically exposed TRAIN40; not OOF or external",
        "reserved_block_opened": False,
    }
    save_json(report_directory / "RESULTS.json", results)
    lines = [
        "# WP7 · Réplica congelada de asociación en dev20",
        "",
        "Veinte secuencias de desarrollo no piloto; 160 instantes puntuados. No es OOF ni se "
        "abrió el bloque reservado.",
        "",
        "| IoU | Asociación | Localizadas | TTC GEO | MAE GEO (IC95) | TTC CS | "
        "MAE CS (IC95) | Switches/pares |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for threshold in ("0.5", "0.3"):
        for tracker_name in ("followup", "original"):
            row = scores[threshold][tracker_name]
            geo = error_bootstrap[threshold][tracker_name][ARMS[0]]
            cs_result = error_bootstrap[threshold][tracker_name][ARMS[1]]
            lines.append(
                f"| {threshold} | {tracker_name} | {row['matched']}/{row['objects']} | "
                f"{row['arms'][ARMS[0]]['with_ttc']} | {geo['point_seconds']:.3f} "
                f"[{geo['ci95_seconds'][0]:.3f}, {geo['ci95_seconds'][1]:.3f}] | "
                f"{row['arms'][ARMS[1]]['with_ttc']} | {cs_result['point_seconds']:.3f} "
                f"[{cs_result['ci95_seconds'][0]:.3f}, {cs_result['ci95_seconds'][1]:.3f}] | "
                f"{row['id_switches']}/{row['adjacent_pairs']} |"
            )
    lines += ["", "## Soporte y deltas pareados", ""]
    for threshold in ("0.5", "0.3"):
        for arm in ARMS:
            item = support[threshold][arm]
            cov = coverage_bootstrap[threshold][arm]
            delta = common_delta_bootstrap[threshold][arm]
            lines.append(
                f"- IoU {threshold}, {arm}: común {item['common']}, nuevo "
                f"{item['newly_covered']}, perdido {item['lost']}; delta cobertura "
                f"{cov['point_percentage_points']:.3f} pp (IC95 "
                f"{cov['ci95_percentage_points'][0]:.3f}, {cov['ci95_percentage_points'][1]:.3f}); "
                f"delta MAE común follow-up−original {delta['point_seconds']:.3f} s (IC95 "
                f"{delta['ci95_seconds'][0]:.3f}, {delta['ci95_seconds'][1]:.3f}; "
                f"n={delta['denominator']})."
            )
    lines += ["", "## Gates preregistrados", ""]
    lines.extend(f"- {name}: `{value}`." for name, value in gates.items())
    lines += [
        "",
        "Denominadores, errores e intervalos proceden de `RESULTS.json`. El bootstrap remuestrea "
        "secuencias completas; no trata ventanas como observaciones independientes.",
        "",
    ]
    (report_directory / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(results, indent=2), flush=True)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI for the three strictly ordered replication phases."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "predict", "score"))
    parser.add_argument("--eap", type=Path, default=Path(r"E:\eAP_dataset"))
    parser.add_argument("--garl", type=Path, default=Path(r"E:\GarlTTC_dataset"))
    parser.add_argument("--raw", type=Path, default=Path(r"E:\eAP_dataset"))
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "artifacts/sota_20261121/detector/track_followup_dev20/association",
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=ROOT / "docs/sota_20261121/detector/track_followup_dev20",
    )
    args = parser.parse_args(argv)
    if args.action == "prepare":
        build_tokens(args.eap / "data/train.parquet", args.garl / "data/train.parquet", TOKENS)
    elif args.action == "predict":
        predict(args.raw, args.eap, args.out)
    else:
        score(args.out, args.garl, args.report_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
