"""Describe old association/raw head versus persistent association/pilot calibration."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from operational.detector.track_followup.run import _matched_predictions
from operational.detector.track_followup_dev20.run import save_json, sha256_file

HEADS = ("GEO_LEARNED", "GEO_ROBUST_AUG_CS")
SEED = 20261129
REPLICATES = 10_000


def _verify(path: Path, seal_path: Path, *, calibrated: bool = False) -> dict[str, Any]:
    seal = json.loads(seal_path.read_text(encoding="utf-8"))
    if seal.get("predictions_sha256") != sha256_file(path):
        raise ValueError("prediction seal mismatch")
    if calibrated and seal.get("dev20_references_opened") is not False:
        raise ValueError("calibrated predictions were not sealed label-blind")
    return seal


def _errors_by_key(
    frames: Mapping[str, Any],
    truth: Mapping[str, Any],
    head: str,
    *,
    calibrated: bool,
) -> dict[tuple[str, str, str], float]:
    matches = _matched_predictions(frames, truth, 0.5)
    errors = {}
    for key, (prediction, target) in matches.items():
        value = (
            prediction.get("calibration", {}).get(head, {}).get("isotonic")
            if calibrated
            else prediction.get("ttc", {}).get(head)
        )
        if value is not None and math.isfinite(float(value)) and math.isfinite(float(target)):
            errors[key] = abs(float(value) - float(target))
    return errors


def _bootstrap(
    values: Mapping[str, Sequence[float]], *, point: float
) -> dict[str, Any]:
    sequence_ids = sorted(values)
    rng = np.random.default_rng(SEED)
    estimates = np.full(REPLICATES, np.nan, dtype=np.float64)
    for index in range(REPLICATES):
        selected = rng.choice(sequence_ids, len(sequence_ids), replace=True)
        draw = [value for sequence in selected for value in values[str(sequence)]]
        if draw:
            estimates[index] = float(np.mean(draw))
    finite = estimates[np.isfinite(estimates)]
    if not len(finite):
        raise ValueError("all sequence bootstrap replicates are empty")
    return {
        "point_seconds": point,
        "ci95_seconds": [float(value) for value in np.quantile(finite, [0.025, 0.975])],
        "replicates": REPLICATES,
        "finite_replicates": len(finite),
        "seed": SEED,
        "unit": "whole_sequence",
    }


def _summarize_head(
    old_frames: Mapping[str, Any],
    calibrated_frames: Mapping[str, Any],
    truth: Mapping[str, Any],
    head: str,
) -> dict[str, Any]:
    old = _errors_by_key(old_frames, truth, head, calibrated=False)
    new = _errors_by_key(calibrated_frames, truth, head, calibrated=True)
    common = sorted(set(old) & set(new))
    newly_covered = sorted(set(new) - set(old))
    lost = sorted(set(old) - set(new))
    if not common or not newly_covered:
        raise ValueError("joint contrast requires nonempty common and newly-covered support")
    sequences = sorted(truth)
    common_delta: dict[str, list[float]] = defaultdict(list)
    new_errors: dict[str, list[float]] = defaultdict(list)
    calibrated_all: dict[str, list[float]] = defaultdict(list)
    old_common: dict[str, list[float]] = defaultdict(list)
    calibrated_common: dict[str, list[float]] = defaultdict(list)
    for key in common:
        common_delta[key[0]].append(new[key] - old[key])
        old_common[key[0]].append(old[key])
        calibrated_common[key[0]].append(new[key])
    for key in newly_covered:
        new_errors[key[0]].append(new[key])
    for key, value in new.items():
        calibrated_all[key[0]].append(value)
    for container in (
        common_delta,
        new_errors,
        calibrated_all,
        old_common,
        calibrated_common,
    ):
        for sequence_id in sequences:
            container.setdefault(sequence_id, [])
    delta_values = [value for values in common_delta.values() for value in values]
    newly_values = [value for values in new_errors.values() for value in values]
    all_values = [value for values in calibrated_all.values() for value in values]
    old_values = [value for values in old_common.values() for value in values]
    calibrated_values = [value for values in calibrated_common.values() for value in values]
    return {
        "support": {
            "old_system": len(old),
            "persistent_calibrated_system": len(new),
            "common": len(common),
            "newly_covered": len(newly_covered),
            "lost": len(lost),
        },
        "common_support": {
            "old_system_mae_seconds": float(np.mean(old_values)),
            "persistent_calibrated_mae_seconds": float(np.mean(calibrated_values)),
            "persistent_calibrated_minus_old": _bootstrap(
                common_delta, point=float(np.mean(delta_values))
            ),
            "denominator": len(common),
        },
        "newly_covered": {
            "persistent_calibrated_mae": _bootstrap(
                new_errors, point=float(np.mean(newly_values))
            ),
            "denominator": len(newly_covered),
        },
        "persistent_calibrated_all_support": {
            "mae": _bootstrap(calibrated_all, point=float(np.mean(all_values))),
            "denominator": len(new),
        },
    }


def run(
    association_path: Path,
    association_seal_path: Path,
    calibrated_path: Path,
    calibrated_seal_path: Path,
    garl_root: Path,
    output_json: Path,
    output_markdown: Path,
) -> None:
    """Verify frozen inputs and create a descriptive post-hoc joint-system contrast."""
    from operational import per_object_events as pilot

    _verify(association_path, association_seal_path)
    _verify(calibrated_path, calibrated_seal_path, calibrated=True)
    association = json.loads(association_path.read_text(encoding="utf-8"))
    calibrated = json.loads(calibrated_path.read_text(encoding="utf-8"))
    if association["schedule"] != calibrated["schedule"]:
        raise ValueError("joint contrast calendars differ")
    truth = pilot.references(garl_root, association["schedule"])
    heads = {
        head: _summarize_head(
            association["arms"]["original"], calibrated["frames"], truth, head
        )
        for head in HEADS
    }
    result = {
        "artifact_type": "phase_ttc_track_followup_dev20_joint_system_contrast_v1",
        "status": "complete_descriptive_posthoc",
        "estimand": (
            "old original-association/raw-head system versus persistent-association/"
            "pilot12-isotonic-calibrated system at IoU 0.5"
        ),
        "heads": heads,
        "bootstrap": {"unit": "whole_sequence", "replicates": REPLICATES, "seed": SEED},
        "lineage": {
            "association_predictions_sha256": sha256_file(association_path),
            "association_seal_sha256": sha256_file(association_seal_path),
            "calibrated_predictions_sha256": sha256_file(calibrated_path),
            "calibrated_seal_sha256": sha256_file(calibrated_seal_path),
        },
        "raw_preregistered_verdict_unchanged": True,
        "claim_boundary": "post-hoc internal TRAIN40 dev20 description; not a new gate",
    }
    save_json(output_json, result)
    lines = [
        "# Anexo · Contraste conjunto de sistema en dev20",
        "",
        "Contraste descriptivo post-hoc a IoU 0,5: asociación original con cabeza cruda "
        "frente a asociación persistente con calibración isotónica fijada solo en piloto12. "
        "No modifica el veredicto raw preregistrado.",
        "",
        "| Cabeza | Cobertura antigua | Cobertura persistente+calibrada | ΔMAE común (IC95) | "
        "MAE nuevos (IC95) | MAE total calibrada (IC95) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for head in HEADS:
        item = heads[head]
        support = item["support"]
        common = item["common_support"]["persistent_calibrated_minus_old"]
        new = item["newly_covered"]["persistent_calibrated_mae"]
        total = item["persistent_calibrated_all_support"]["mae"]
        lines.append(
            f"| {head} | {support['old_system']}/226 | "
            f"{support['persistent_calibrated_system']}/226 | "
            f"{common['point_seconds']:.4f} [{common['ci95_seconds'][0]:.4f}, "
            f"{common['ci95_seconds'][1]:.4f}] (n={support['common']}) | "
            f"{new['point_seconds']:.4f} [{new['ci95_seconds'][0]:.4f}, "
            f"{new['ci95_seconds'][1]:.4f}] (n={support['newly_covered']}) | "
            f"{total['point_seconds']:.4f} [{total['ci95_seconds'][0]:.4f}, "
            f"{total['ci95_seconds'][1]:.4f}] (n={support['persistent_calibrated_system']}) |"
        )
    lines += [
        "",
        "Los intervalos remuestrean las 20 secuencias completas (10.000 réplicas, semilla "
        "20261129). En los 111 objetos nuevos no existe error pareado del sistema antiguo "
        "porque no emitió TTC; por eso se informa su MAE calibrado por separado.",
        "",
    ]
    output_markdown.write_text("\n".join(lines), encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--association", type=Path, required=True)
    parser.add_argument("--association-seal", type=Path, required=True)
    parser.add_argument("--calibrated", type=Path, required=True)
    parser.add_argument("--calibrated-seal", type=Path, required=True)
    parser.add_argument("--garl", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-markdown", type=Path, required=True)
    args = parser.parse_args(argv)
    run(
        args.association,
        args.association_seal,
        args.calibrated,
        args.calibrated_seal,
        args.garl,
        args.output_json,
        args.output_markdown,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
