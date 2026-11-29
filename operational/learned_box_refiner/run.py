"""Fit, seal, and score train-only refinement of frozen carry proposals."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
import zipfile
from collections.abc import Mapping, Sequence
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch.nn import functional

from e_jepa_ttc.detection.causal_tracker import DetectionObservation, box_iou
from operational import per_object_events as pilot
from operational.detector.track_followup.run import TRACKER_CONFIG, _matched_predictions
from operational.detector.track_followup_dev20.run import save_json, sha256_file
from operational.event_detector226 import evaluate as base
from operational.event_detector226.fast_tracker import ScalarCostTracker
from operational.event_detector226.train import CenterDetector, decode
from operational.event_detector_memory.selection import compete, dual_rows, memory_rows
from operational.learned_box_refiner.model import (
    BoxRefiner,
    apply_residual,
    encode_target,
    features_for_box,
)

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = ROOT / "docs/sota_20261121/learned_box_refiner/PROTOCOL.md"
TRAIN_ROOT = Path(r"E:\PHASE_TTC_EVENT226\train")
FROZEN_MODEL = ROOT / "artifacts/sota_20261121/event_detector226/model.pt"
CANDIDATE_MODEL = ROOT / "artifacts/sota_20261121/event_detector_aug/model.pt"
FROZEN_TRAINING = ROOT / "artifacts/sota_20261121/event_detector226/training.json"
CANDIDATE_TRAINING = ROOT / "artifacts/sota_20261121/event_detector_aug/training.json"
TOKENS = {
    "226": ROOT / "artifacts/sota_20261121/detector/track_followup_dev20/tokens.json",
    "264": ROOT / "artifacts/sota_20261121/detector/track_followup_dev20_temporal/tokens.json",
}
CACHES = {
    "226": Path(r"E:\PHASE_TTC_EVENT226\panel"),
    "264": Path(r"E:\PHASE_TTC_EVENT226_TEMPORAL_AUG"),
}
TRUSTED_CARRY = {
    panel: ROOT
    / f"artifacts/sota_20261121/event_detector_memory/panel{panel}_blind/predictions.json"
    for panel in ("226", "264")
}
EXPECTED_OBJECTS = {"226": 226, "264": 264}
ROLES = {
    "fit": [
        "LMHPShQkaU",
        "A1Nhv0KtmL",
        "pakWgyPNTL",
        "q2k6O0X6JY",
        "qoohcdtLDH",
        "2cyv0Oedzg",
        "pzJcg1OCfc",
        "OBneIVg4Cw",
    ],
    "validation": ["t79dBxj1WS", "2JkLL5W891"],
    "calibration": ["eX8t2nGd6O", "Z30i8WuL2N"],
}
SEED = 20261129


def _models() -> tuple[CenterDetector, CenterDetector]:
    result = []
    for path in (FROZEN_MODEL, CANDIDATE_MODEL):
        model = CenterDetector()
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        result.append(model.eval())
    return result[0], result[1]


def _producer_ancestry(path: Path) -> dict[str, Any]:
    receipt = json.loads(path.read_text(encoding="utf-8"))
    train_ids = sorted(
        Path(name).stem for name in receipt["input_sha256"] if "train" in Path(name).parts
    )
    return {
        "receipt": str(path.relative_to(ROOT)),
        "receipt_sha256": sha256_file(path),
        "checkpoint": str(
            (FROZEN_MODEL if path == FROZEN_TRAINING else CANDIDATE_MODEL).relative_to(ROOT)
        ),
        "checkpoint_sha256": sha256_file(
            FROZEN_MODEL if path == FROZEN_TRAINING else CANDIDATE_MODEL
        ),
        "supervised_training_sequence_ids": train_ids,
        "covers_all_refiner_roles": sorted(train_ids) == sorted(sum(ROLES.values(), [])),
    }


def _match(
    rows: Sequence[Sequence[float]], truth: np.ndarray, threshold: float
) -> list[tuple[int, int]]:
    valid_truth = [index for index, box in enumerate(truth) if box[2] > box[0] and box[3] > box[1]]
    if not rows or not valid_truth:
        return []
    overlap = np.asarray(
        [[box_iou(tuple(row[:4]), tuple(truth[j])) for j in valid_truth] for row in rows]
    )
    selected = []
    for i, j in zip(*linear_sum_assignment(overlap, maximize=True), strict=True):
        if overlap[i, j] >= threshold:
            selected.append((int(i), valid_truth[int(j)]))
    return selected


def _selected_by_tick(
    images: np.ndarray, models: tuple[CenterDetector, CenterDetector]
) -> list[list[list[float]]]:
    tensor = torch.from_numpy(images).float() / 255.0
    frozen: list[list[list[float]]] = []
    candidate: list[list[list[float]]] = []
    with torch.inference_mode():
        for batch in tensor.split(64):
            frozen.extend(decode(models[0](batch)))
            candidate.extend(decode(models[1](batch)))
    result = []
    previous: list[list[float]] = []
    for first, second in zip(frozen, candidate, strict=True):
        current = dual_rows(first, second)
        result.append(compete(current, memory_rows(previous)))
        previous = current
    return result


def _role_arrays(
    role: str, models: tuple[CenterDetector, CenterDetector], mirror: bool
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    features: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    counts = {"ticks": 0, "selected_proposals": 0, "matched_pairs_iou_ge_0_10": 0}
    for sequence_id in ROLES[role]:
        with np.load(TRAIN_ROOT / f"{sequence_id}.npz", allow_pickle=False) as values:
            images = values["images"]
            boxes = values["boxes"]
        selected = _selected_by_tick(images, models)
        counts["ticks"] += len(images)
        counts["selected_proposals"] += sum(map(len, selected))
        for raster, rows, truth in zip(images, selected, boxes, strict=True):
            pairs = _match(rows, truth, 0.10)
            counts["matched_pairs_iou_ge_0_10"] += len(pairs)
            for row_index, truth_index in pairs:
                row, target = rows[row_index], truth[truth_index]
                features.append(features_for_box(raster, row))
                targets.append(encode_target(row, target))
                if mirror:
                    mirrored_raster = raster[..., ::-1].copy()
                    mirrored_row = [1279 - row[2], row[1], 1279 - row[0], row[3], row[4]]
                    mirrored_target = [1279 - target[2], target[1], 1279 - target[0], target[3]]
                    features.append(features_for_box(mirrored_raster, mirrored_row))
                    targets.append(encode_target(mirrored_row, mirrored_target))
    return np.stack(features), np.stack(targets), counts


def _residual_metrics(
    model: BoxRefiner, x: np.ndarray, y: np.ndarray, alpha: float
) -> dict[str, float]:
    with torch.inference_mode():
        pred = model(torch.from_numpy(x)).mul(alpha)
        truth = torch.from_numpy(y)
        return {
            "pairs": len(x),
            "smooth_l1": float(functional.smooth_l1_loss(pred, truth)),
            "identity_smooth_l1": float(functional.smooth_l1_loss(torch.zeros_like(truth), truth)),
        }


def _pilot_localization(
    role: str,
    producers: tuple[CenterDetector, CenterDetector],
    model: BoxRefiner,
    alpha: float,
) -> dict[str, int]:
    objects = baseline = refined = 0
    with torch.inference_mode():
        for sequence_id in ROLES[role]:
            with np.load(TRAIN_ROOT / f"{sequence_id}.npz", allow_pickle=False) as values:
                images, truth_by_tick = values["images"], values["boxes"]
            rows_by_tick = _selected_by_tick(images, producers)
            for raster, rows, truth in zip(images, rows_by_tick, truth_by_tick, strict=True):
                valid = np.asarray([box for box in truth if box[2] > box[0] and box[3] > box[1]])
                objects += len(valid)
                baseline += len(_match(rows, valid, 0.5))
                features = np.stack([features_for_box(raster, row) for row in rows])
                residuals = model(torch.from_numpy(features)).numpy()
                refined_rows = [
                    apply_residual(row, residual, alpha)
                    for row, residual in zip(rows, residuals, strict=True)
                ]
                refined += len(_match(refined_rows, valid, 0.5))
    return {"objects": objects, "baseline_iou_0_5": baseline, "refined_iou_0_5": refined}


def train(output: Path) -> None:
    """Fit on pilot identities only and emit a frozen checkpoint/receipt."""
    if output.exists():
        raise FileExistsError("choose a new refiner training output")
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.set_num_threads(4)
    models = _models()
    arrays: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    coverage: dict[str, Any] = {}
    started = time.monotonic()
    for role in ROLES:
        x, y, counts = _role_arrays(role, models, mirror=role == "fit")
        arrays[role] = (x, y)
        coverage[role] = counts
        print(role, x.shape, counts, flush=True)
    x, y = map(torch.from_numpy, arrays["fit"])
    model = BoxRefiner()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 60)
    generator = torch.Generator().manual_seed(SEED)
    history = []
    for epoch in range(60):
        losses = []
        model.train()
        for ids in torch.randperm(len(x), generator=generator).split(256):
            prediction = model(x[ids])
            loss = functional.smooth_l1_loss(prediction, y[ids]) + 0.02 * prediction.square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        scheduler.step()
        history.append(float(np.mean(losses)))
        if (epoch + 1) % 10 == 0:
            print(epoch + 1, history[-1], flush=True)
    model.eval()
    calibration_x, calibration_y = arrays["calibration"]
    candidates = np.arange(0, 1.25001, 0.025)
    calibration_losses = [
        _residual_metrics(model, calibration_x, calibration_y, float(alpha))["smooth_l1"]
        for alpha in candidates
    ]
    alpha = float(candidates[int(np.argmin(calibration_losses))])
    diagnostics = {
        role: _residual_metrics(model, *arrays[role], alpha if role == "calibration" else 1.0)
        for role in ROLES
    }
    localization = {
        role: _pilot_localization(role, models, model, alpha) for role in ROLES
    }
    output.mkdir(parents=True)
    torch.save(model.state_dict(), output / "model.pt")
    receipt = {
        "schema": "phase_ttc_train_only_box_refiner_training_v1",
        "status": "complete_exposed_development",
        "seed": SEED,
        "roles": ROLES,
        "coverage": coverage,
        "loss_history": history,
        "calibration_multiplier": alpha,
        "calibration_grid": candidates.tolist(),
        "calibration_losses": calibration_losses,
        "diagnostics": diagnostics,
        "pilot_localization": localization,
        "producer_ancestry": {
            "frozen": _producer_ancestry(FROZEN_TRAINING),
            "candidate": _producer_ancestry(CANDIDATE_TRAINING),
            "warning": "validation/calibration are refiner-disjoint but upstream-producer-exposed",
        },
        "normalizer": "fixed log1p(x)/log(256); no learned statistics",
        "coordinate_and_clock_contract": {
            "raster_shape": [2, 180, 320],
            "native_event_plane": [720, 1280],
            "raster_to_native_scale": 4,
            "box_coordinate_frame": "native event plane; no RGB projection",
            "tick": "times member; raster causal boundary is ends member",
        },
        "protocol_sha256": sha256_file(PROTOCOL),
        "train_cache_sha256": {
            sid: sha256_file(TRAIN_ROOT / f"{sid}.npz") for sid in sum(ROLES.values(), [])
        },
        "seconds": time.monotonic() - started,
        "claim_boundary": (
            "pilot-label fit/calibration; validation not end-to-end held out because "
            "both proposal producers saw all pilot identities"
        ),
    }
    save_json(output / "training.json", receipt)


def _zip_member_hash(path: Path, member: str) -> str:
    with zipfile.ZipFile(path) as archive:
        return hashlib.sha256(archive.read(member)).hexdigest()


def _observations(rows: Sequence[Sequence[float]]) -> list[DetectionObservation]:
    return [
        DetectionObservation(str(i), "object", float(row[4]), tuple(map(float, row[:4])))
        for i, row in enumerate(rows)
    ]


def predict(panel: str, training: Path, output: Path) -> None:
    """Predict and seal both proposal and fresh tracker/TTC outputs label-free."""
    if output.exists():
        raise FileExistsError("choose a new prediction output")
    tokens_path, cache = TOKENS[panel], CACHES[panel]
    tokens = json.loads(tokens_path.read_text(encoding="utf-8"))
    trusted_payload = json.loads(TRUSTED_CARRY[panel].read_text(encoding="utf-8"))
    if trusted_payload["configuration"].get("references_opened") is not False:
        raise ValueError("trusted carry artifact is not a sealed label-free prediction")
    trusted_frames = trusted_payload["frames"]["carry_previous"]
    model = BoxRefiner()
    model.load_state_dict(torch.load(training / "model.pt", map_location="cpu", weights_only=True))
    model.eval()
    alpha = float(json.loads((training / "training.json").read_text())["calibration_multiplier"])
    calibration = json.loads(base.MODELS.read_text(encoding="utf-8"))["models"][base.HEAD]
    head = base.HeadRunner(base.HEAD, ROOT, "cpu")
    proposals: dict[str, dict[str, dict[str, list[list[float]]]]] = {
        "carry_previous": {},
        "learned_refined": {},
    }
    emissions: dict[str, dict[str, dict[str, list[dict[str, Any]]]]] = {
        "carry_previous": {},
        "learned_refined": {},
    }
    counts = {"carry_previous": 0, "learned_refined": 0}
    member_hashes: dict[str, Any] = {}
    with torch.inference_mode():
        for sequence_id in tokens["sequence_ids"]:
            path = cache / f"{sequence_id}.npz"
            with np.load(path, allow_pickle=False) as values:
                images = values["images"]
                times = values["times"].tolist()
                ends = values["ends"].tolist()
            expected_times = [int(item[0]) for item in tokens["calendar"][sequence_id]]
            expected_ends = [int(item[1]) for item in tokens["calendar"][sequence_id]]
            if (
                times != expected_times
                or ends != expected_ends
                or images.dtype != np.uint8
                or images.shape != (len(times), 2, 180, 320)
                or any(b <= a for a, b in pairwise(times))
                or any(b < a for a, b in pairwise(ends))
            ):
                raise ValueError(f"clock/calendar mismatch for {sequence_id}")
            trackers = {name: ScalarCostTracker(**TRACKER_CONFIG) for name in proposals}
            histories: dict[str, dict[str, Any]] = {name: {} for name in proposals}
            for name in proposals:
                proposals[name][sequence_id] = {}
                emissions[name][sequence_id] = {}
            for step, (now, raster) in enumerate(zip(times, images, strict=True)):
                if step < 8:
                    continue
                trusted = trusted_frames[sequence_id][str(now)]
                if len(trusted) != 32:
                    raise ValueError("trusted carry frame does not contain 32 boxes")
                # Scores are absent from the trusted archive and deliberately excluded
                # from refiner features and tracker association. Use inert metadata.
                rows = [[*map(float, item["box"]), 0.5] for item in trusted]
                features = (
                    np.stack([features_for_box(raster, row) for row in rows])
                    if rows
                    else np.empty((0, 69), np.float32)
                )
                residuals = (
                    model(torch.from_numpy(features)).numpy() if len(rows) else np.empty((0, 4))
                )
                refined = [
                    apply_residual(row, residual, alpha)
                    for row, residual in zip(rows, residuals, strict=True)
                ]
                by_arm = {"carry_previous": rows, "learned_refined": refined}
                for name, arm_rows in by_arm.items():
                    if len(arm_rows) != len(rows):
                        raise AssertionError("refinement changed proposal count")
                    proposals[name][sequence_id][str(now)] = arm_rows
                    counts[name] += len(arm_rows)
                    emitted = base._emit(
                        trackers[name].update(int(now), _observations(arm_rows)).assignments,
                        histories[name],
                        int(now),
                        head,
                        calibration,
                    )
                    emissions[name][sequence_id][str(now)] = emitted
            member_hashes[sequence_id] = {
                "archive_sha256": sha256_file(path),
                "accessed_members": ["images.npy", "times.npy", "ends.npy"],
                "accessed_member_sha256": {
                    member: _zip_member_hash(path, member)
                    for member in ("images.npy", "times.npy", "ends.npy")
                },
                "explicitly_not_accessed": ["boxes.npy"],
            }
            print(panel, sequence_id, flush=True)
    output.mkdir(parents=True)
    payload = {
        "schema": "phase_ttc_learned_box_refiner_predictions_v1",
        "panel": panel,
        "proposal_frames": proposals,
        "fresh_tracker_ttc_frames": emissions,
        "proposal_counts": counts,
        "configuration": {
            "input_arm": "archived trusted carry_previous coordinates after compete",
            "same_count": True,
            "score_lineage": (
                "unavailable in archive; inert 0.5 metadata, excluded from "
                "features/association"
            ),
            "tracker_replay": (
                "fresh cold start at first scored tick; no historical TTC substituted"
            ),
            "calibration_multiplier": alpha,
            "references_opened": False,
        },
    }
    save_json(output / "predictions.json", payload)
    seal = {
        "schema": "phase_ttc_learned_box_refiner_seal_v1",
        "panel": panel,
        "predictions_sha256": sha256_file(output / "predictions.json"),
        "protocol_sha256": sha256_file(PROTOCOL),
        "model_sha256": sha256_file(training / "model.pt"),
        "training_receipt_sha256": sha256_file(training / "training.json"),
        "tokens_sha256": sha256_file(tokens_path),
        "trusted_carry_predictions_sha256": sha256_file(TRUSTED_CARRY[panel]),
        "panel_cache_member_evidence": member_hashes,
        "clock_and_coordinates": (
            "times bound to token calendar; ends preserved; boxes/raster both native "
            "event plane with exact scale 4; no RGB transform"
        ),
        "references_opened": False,
    }
    save_json(output / "seal.json", seal)


def _proposal_matches(
    frames: Mapping[str, Any], truth: Mapping[str, Any]
) -> set[tuple[str, str, int]]:
    result: set[tuple[str, str, int]] = set()
    for sequence_id, by_time in frames.items():
        for timestamp, rows in by_time.items():
            references = truth[sequence_id][timestamp]
            pairs = _match(rows, np.asarray([item["box"] for item in references]), 0.5)
            result.update((sequence_id, timestamp, truth_index) for _, truth_index in pairs)
    return result


def score(panel: str, training: Path, prediction: Path, report: Path, garl: Path) -> None:
    """Verify the blind-run seal, then open exposed development references."""
    seal = json.loads((prediction / "seal.json").read_text())
    if seal.get("schema") != "phase_ttc_learned_box_refiner_seal_v1":
        raise ValueError("unexpected seal schema")
    expected = {
        "predictions_sha256": sha256_file(prediction / "predictions.json"),
        "protocol_sha256": sha256_file(PROTOCOL),
        "model_sha256": sha256_file(training / "model.pt"),
        "training_receipt_sha256": sha256_file(training / "training.json"),
        "tokens_sha256": sha256_file(TOKENS[panel]),
        "trusted_carry_predictions_sha256": sha256_file(TRUSTED_CARRY[panel]),
    }
    if seal.get("references_opened") is not False or any(
        seal.get(key) != value for key, value in expected.items()
    ):
        raise ValueError("seal mismatch before scoring")
    declared_evidence = seal.get("panel_cache_member_evidence", {})
    tokens_payload = json.loads(TOKENS[panel].read_text())
    if set(declared_evidence) != set(tokens_payload["sequence_ids"]):
        raise ValueError("incomplete panel cache evidence")
    for sequence_id, evidence in declared_evidence.items():
        path = CACHES[panel] / f"{sequence_id}.npz"
        if evidence.get("archive_sha256") != sha256_file(path):
            raise ValueError("panel archive hash changed")
        if evidence.get("accessed_members") != ["images.npy", "times.npy", "ends.npy"]:
            raise ValueError("unexpected member access declaration")
        member_hashes = evidence.get("accessed_member_sha256", {})
        if set(member_hashes) != set(evidence["accessed_members"]):
            raise ValueError("incomplete member evidence")
        for member, digest in member_hashes.items():
            if digest != _zip_member_hash(path, member):
                raise ValueError("panel member evidence mismatch")
    data = json.loads((prediction / "predictions.json").read_text())
    tokens = json.loads(TOKENS[panel].read_text())
    schedule = {key: value[8:] for key, value in tokens["calendar"].items()}
    truth = pilot.references(garl, schedule)
    objects = sum(len(rows) for by_time in truth.values() for rows in by_time.values())
    if objects != EXPECTED_OBJECTS[panel]:
        raise ValueError(f"unexpected panel object count {objects}")
    localized = {
        name: _proposal_matches(frames, truth) for name, frames in data["proposal_frames"].items()
    }
    base_keys, refined_keys = localized["carry_previous"], localized["learned_refined"]
    tracker = {}
    for name, frames in data["fresh_tracker_ttc_frames"].items():
        matches = _matched_predictions(frames, truth, 0.5)
        errors = base._bootstrap(base._error_rows(frames, truth))
        tracker[name] = {
            "localized": len(matches),
            "valid_ttc": sum(
                p.get("ttc", {}).get(base.HEAD) is not None
                and math.isfinite(float(p["ttc"][base.HEAD]))
                for p, _ in matches.values()
            ),
            "fresh_refit_errors": errors,
        }
    result = {
        "schema": "phase_ttc_learned_box_refiner_results_v1",
        "status": "complete_exposed_development_no_selection",
        "panel": panel,
        "objects": objects,
        "proposal_count_parity": data["proposal_counts"],
        "proposal_localization": {
            "carry_previous": len(base_keys),
            "learned_refined": len(refined_keys),
            "common": len(base_keys & refined_keys),
            "gained": len(refined_keys - base_keys),
            "lost": len(base_keys - refined_keys),
        },
        "fresh_tracker_ttc_replay": tracker,
        "fresh_tracker_ttc_paired": base._paired_support(
            data["fresh_tracker_ttc_frames"]["learned_refined"],
            data["fresh_tracker_ttc_frames"]["carry_previous"],
            truth,
        ),
        "scorer_sha256": sha256_file(Path(__file__)),
        "lineage": expected,
        "seal_sha256": sha256_file(prediction / "seal.json"),
        "claim_boundary": (
            "train-only coordinate refiner; exposed dev226/dev264; upstream producers "
            "supervised on all 12 pilot IDs; no reserved/server"
        ),
    }
    report.mkdir(parents=True, exist_ok=True)
    save_json(report / f"RESULTS_{panel}.json", result)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "predict", "score"))
    parser.add_argument("--panel", choices=("226", "264"))
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--prediction", type=Path)
    parser.add_argument("--report", type=Path, default=PROTOCOL.parent)
    parser.add_argument("--garl", type=Path, default=Path(r"E:\GarlTTC_dataset"))
    args = parser.parse_args(argv)
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("MKL_NUM_THREADS", "4")
    torch.set_num_threads(4)
    if args.action == "train":
        train(args.training)
    elif args.action == "predict":
        if args.panel is None or args.prediction is None:
            parser.error("predict requires --panel and --prediction")
        predict(args.panel, args.training, args.prediction)
    else:
        if args.panel is None or args.prediction is None:
            parser.error("score requires --panel and --prediction")
        score(args.panel, args.training, args.prediction, args.report, args.garl)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
