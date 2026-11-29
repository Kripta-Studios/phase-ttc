"""Evaluate frozen agreement-gated compact RGB and geometry controls against S7."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from operational.agreement_blend.evaluate import agreement_mask, phase_blend
from operational.agreement_blend.s7.evaluate import (
    _overall_distribution,
    _pooled_distribution,
    _summary,
)
from operational.phase_geometry import metrics


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def candidate(control: np.ndarray, phase: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    direct = metrics.phase_to_ttc(phase)
    active = agreement_mask(control, direct, 2.0)
    blended = phase_blend(control, direct)
    return np.where(active, blended, control), direct, active


def delta(
    truth: NDArray[np.float64],
    control: NDArray[np.float64],
    prediction: NDArray[np.float64],
    groups: NDArray[np.str_],
    draws: NDArray[np.int64],
) -> tuple[dict[str, object], dict[str, object], bool]:
    mid = _overall_distribution(truth, prediction, groups, draws) - _overall_distribution(
        truth, control, groups, draws
    )
    mae_rows = np.abs(truth - prediction) - np.abs(truth - control)
    mae = _pooled_distribution(mae_rows, groups, draws)
    summary = _summary(truth, prediction)
    ci_mid = np.quantile(mid, [0.025, 0.975])
    ci_mae = np.quantile(mae, [0.025, 0.975])
    return (
        summary,
        {
            "overall_MiD": summary["overall_MiD"] - _summary(truth, control)["overall_MiD"],
            "overall_MiD_ci95": ci_mid.tolist(),
            "MAE_seconds": float(mae_rows.mean()),
            "MAE_seconds_ci95": ci_mae.tolist(),
        },
        bool(
            ci_mid[1] < -0.5
            and ci_mae[1] <= 0
            and summary["failures"] == 0
            and summary["invalid_mid"] == 0
        ),
    )


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--protocol", type=Path, required=True)
    p.add_argument("--protocol-sha256", required=True)
    p.add_argument("--s7-predictions", type=Path, required=True)
    p.add_argument("--oof-phase", type=Path, required=True)
    p.add_argument("--training-receipt", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    a = p.parse_args()
    if sha256(a.protocol) != a.protocol_sha256.lower():
        raise ValueError("protocol hash mismatch")
    protocol = json.loads(a.protocol.read_text(encoding="utf-8"))
    training = json.loads(a.training_receipt.read_text(encoding="utf-8"))
    if (
        training.get("status") != "COMPLETE"
        or training.get("protocol_sha256") != a.protocol_sha256.lower()
    ):
        raise ValueError("training receipt is incomplete or belongs to another protocol")
    if training["outputs_sha256"].get(a.oof_phase.name) != sha256(a.oof_phase):
        raise ValueError("OOF archive differs from training receipt")
    if training["sources_sha256"].get("s7_predictions") != sha256(a.s7_predictions):
        raise ValueError("S7 input differs from training receipt")
    if set(training["folds"]) != {"0", "1", "2", "3", "4"}:
        raise ValueError("training receipt does not cover five folds")
    with np.load(a.s7_predictions, allow_pickle=False) as z:
        tokens = z["sample_token"].astype(str)
        groups = z["sequence_id"].astype(str)
        folds = z["fold"]
        truth = z["truth_ttc"].astype(float)
        control = z["S7_control"].astype(float)
    with np.load(a.oof_phase, allow_pickle=False) as z:
        if not np.array_equal(tokens, z["sample_token"].astype(str)) or not np.array_equal(
            folds, z["fold"]
        ):
            raise ValueError("OOF identity mismatch")
        phases = {name: z[f"{name}_phase"].astype(float) for name in ("geometry", "rgb_geometry")}
    if (
        len(tokens) != 69_448
        or set(folds) != {0, 1, 2, 3, 4}
        or any(not np.isfinite(v).all() for v in phases.values())
    ):
        raise ValueError("incomplete exact OOF coverage")
    names = np.unique(groups)
    b = protocol["bootstrap"]
    draws = np.random.default_rng(b["seed"]).integers(0, len(names), (b["replicates"], len(names)))
    result = {
        "schema": "phase_ttc_compact_rgb_outer_results_v1",
        "status": "COMPLETE",
        "control": _summary(truth, control),
        "arms": {},
        "test12_opened": False,
        "candidate_package_prepared": False,
    }
    arrays = {
        "sample_token": tokens,
        "sequence_id": groups,
        "fold": folds,
        "truth_ttc": truth,
        "S7_control": control,
    }
    for name, phase in phases.items():
        pred, direct, active = candidate(control, phase)
        summary, difference, passed = delta(truth, control, pred, groups, draws)
        result["arms"][name] = {
            "summary": summary,
            "delta_candidate_minus_S7": difference,
            "agreement_rows": int(active.sum()),
            "gates": {
                "MiD_upper_below_minus_0_5": difference["overall_MiD_ci95"][1] < -0.5,
                "MAE_upper_noninferior": difference["MAE_seconds_ci95"][1] <= 0,
                "zero_failures": summary["failures"] == 0 and summary["invalid_mid"] == 0,
                "primary_passed": passed,
            },
        }
        arrays[f"{name}_phase_oof"] = phase
        arrays[f"{name}_direct"] = direct
        arrays[f"{name}_agreement"] = active
        arrays[f"{name}_candidate"] = pred
    rgb_delta = np.abs(truth - arrays["rgb_geometry_candidate"]) - np.abs(
        truth - arrays["geometry_candidate"]
    )
    rgb_mid = _overall_distribution(
        truth, arrays["rgb_geometry_candidate"], groups, draws
    ) - _overall_distribution(truth, arrays["geometry_candidate"], groups, draws)
    result["paired_rgb_minus_geometry"] = {
        "MAE_seconds": float(rgb_delta.mean()),
        "MAE_seconds_ci95": np.quantile(
            _pooled_distribution(rgb_delta, groups, draws), [0.025, 0.975]
        ).tolist(),
        "overall_MiD_ci95": np.quantile(rgb_mid, [0.025, 0.975]).tolist(),
    }
    a.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.output_dir / "PREDICTIONS.npz", **arrays)
    (a.output_dir / "RESULTS.json").write_text(
        json.dumps(metrics.json_safe(result), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(result["arms"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
