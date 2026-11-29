"""Aggregate five clean mixed-panel folds with sequence-cluster intervals."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from operational.phase_geometry.metrics import json_safe, summarize

from .dev32_history import _sha256


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=Path, action="append", required=True)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if len(args.fold) != 5:
        raise ValueError("exactly five corrected folds required")
    parts = []
    receipts = []
    panel = json.loads(args.panel.read_text(encoding="utf-8"))["folds"]
    observed_folds: set[int] = set()
    v_sequence_sets: list[set[str]] = []
    for root in args.fold:
        receipt = json.loads((root / "RESULTS.json").read_text(encoding="utf-8"))
        if not all(
            (
                receipt["status"] == "COMPLETE",
                receipt["parquet_pushdown"] is True,
                receipt["v_targets_loaded_after_prediction"] is True,
                receipt["boost_fit_roles"] == ["P", "H"],
            )
        ):
            raise ValueError("fold is not a corrected clean endpoint")
        blind = root / "BLIND_PREDICTIONS.npz"
        scored = root / "SCORED_PREDICTIONS.npz"
        if (
            _sha256(blind) != receipt["blind_predictions_sha256"]
            or _sha256(scored) != receipt["predictions_sha256"]
        ):
            raise ValueError("fold prediction hash changed")
        with np.load(scored, allow_pickle=False) as archive:
            parts.append({name: archive[name] for name in archive.files})
        with np.load(blind, allow_pickle=False) as archive:
            blind_values = {name: archive[name] for name in archive.files}
        for name in ("sample_token", "control", "boost", "activated", "agreement"):
            if not np.array_equal(parts[-1][name], blind_values[name]):
                raise ValueError(f"scored prediction differs from blind payload: {name}")
        fold_id = int(receipt["fold"])
        expected_tokens = panel[str(fold_id)]["V"]["tokens"]
        if parts[-1]["sample_token"].astype(str).tolist() != expected_tokens:
            raise ValueError("scored V tokens differ from frozen fold panel")
        observed_folds.add(fold_id)
        v_sequence_sets.append(set(panel[str(fold_id)]["V"]["sequences"]))
        receipts.append(receipt)
    if observed_folds != set(range(5)) or any(
        left & right
        for index, left in enumerate(v_sequence_sets)
        for right in v_sequence_sets[index + 1 :]
    ):
        raise ValueError("fold IDs or V sequence disjointness differ")
    values = {name: np.concatenate([part[name] for part in parts]) for name in parts[0]}
    tokens = values["sample_token"].astype(str)
    sequence = np.asarray([token.split("_")[0] for token in tokens])
    if len(tokens) != 1280 or len(set(tokens.tolist())) != 1280 or len(set(sequence)) != 32:
        raise ValueError("five-fold V population is not 1,280 unique rows / 32 sequences")
    truth, control, agreement = values["truth_ttc"], values["control"], values["agreement"]
    unique = np.unique(sequence)
    rng = np.random.default_rng(20261121)
    mid_delta, mae_delta = [], []
    for _ in range(10_000):
        drawn = rng.choice(unique, len(unique), replace=True)
        ids = np.concatenate([np.flatnonzero(sequence == name) for name in drawn])
        mid_delta.append(
            summarize(truth[ids], agreement[ids])["overall_MiD"]
            - summarize(truth[ids], control[ids])["overall_MiD"]
        )
        mae_delta.append(
            np.mean(np.abs(agreement[ids] - truth[ids]))
            - np.mean(np.abs(control[ids] - truth[ids]))
        )
    result = {
        "schema": "phase_ttc_dev32_mixed_fivefold_summary_v1",
        "status": "COMPLETE",
        "rows": len(tokens),
        "sequences": len(unique),
        "folds": 5,
        "t2_fraction": 0.5,
        "dev32_natural_t2_fraction": 3144 / 69448,
        "context_lengths": [1, 5],
        "control": summarize(truth, control),
        "agreement": summarize(truth, agreement),
        "mae_control_seconds": float(np.mean(np.abs(control - truth))),
        "mae_agreement_seconds": float(np.mean(np.abs(agreement - truth))),
        "paired_overall_mid_delta_agreement_minus_control": float(
            summarize(truth, agreement)["overall_MiD"] - summarize(truth, control)["overall_MiD"]
        ),
        "paired_overall_mid_delta_sequence_bootstrap95": np.quantile(
            mid_delta, [0.025, 0.975]
        ).tolist(),
        "paired_mae_delta_sequence_bootstrap95": np.quantile(mae_delta, [0.025, 0.975]).tolist(),
        "activation_rows": int(values["activated"].sum()),
        "failed_rows": int(
            (~np.isfinite(control) | ~np.isfinite(agreement) | ~np.isfinite(truth)).sum()
        ),
        "invalid_mid_control": float(summarize(truth, control)["invalid_mid"]),
        "invalid_mid_agreement": float(summarize(truth, agreement)["invalid_mid"]),
        "fold_seconds": [receipt["seconds"] for receipt in receipts],
        "claim_boundary": (
            "enriched 50% T2 reduced-exposure dev32 panel; "
            "not Test12 or 69,448-row inference"
        ),
    }
    args.output_dir.mkdir(parents=True, exist_ok=False)
    merged = args.output_dir / "OOF_PREDICTIONS.npz"
    np.savez_compressed(merged, sequence_id=sequence, **values)
    result["predictions_sha256"] = _sha256(merged)
    (args.output_dir / "SUMMARY.json").write_text(
        json.dumps(json_safe(result), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(json_safe(result), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
