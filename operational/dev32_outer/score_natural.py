"""Open V truth only after verifying all five natural-fold blind seals."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from operational.phase_geometry.metrics import json_safe, summarize

from .dev32_history import _sha256


def _targets(paths: list[Path], tokens: list[str]) -> np.ndarray:
    frame = pd.concat(
        [
            pd.read_parquet(
                path,
                columns=["sample_token", "target_ttc"],
                filters=[("sample_token", "in", tokens)],
            )
            for path in paths
        ],
        ignore_index=True,
    )
    if len(frame) != len(tokens) or set(frame.sample_token.astype(str)) != set(tokens):
        raise ValueError("target predicate pushdown differs from frozen V tokens")
    lookup = dict(zip(frame.sample_token.astype(str), frame.target_ttc.astype(float), strict=True))
    return np.asarray([lookup[token] for token in tokens], np.float64)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=Path, action="append", required=True)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--role-rows", type=Path, action="append", required=True)
    parser.add_argument("--lineage", type=Path, required=True)
    args = parser.parse_args()
    lineage = json.loads(args.lineage.read_text(encoding="utf-8"))
    if lineage["scorer_sha256"] != _sha256(Path(__file__)):
        raise ValueError("scorer differs from pre-score sealed lineage")
    if lineage["panel_sha256"] != _sha256(args.panel):
        raise ValueError("panel differs from pre-score sealed lineage")
    if len(args.fold) != 5:
        raise ValueError("all five blind folds are required before any V target access")
    panel_sha = _sha256(args.panel)
    panel = json.loads(args.panel.read_text(encoding="utf-8"))["folds"]
    verified: list[tuple[Path, dict[str, object], dict[str, np.ndarray]]] = []
    seen: set[int] = set()
    # This entire loop is target-free. Only after it succeeds are role rows opened for truth.
    for root in args.fold:
        receipt = json.loads((root / "BLIND_RESULTS.json").read_text(encoding="utf-8"))
        fold_id = int(receipt["fold"])
        if fold_id in seen:
            raise ValueError("duplicate blind fold")
        seen.add(fold_id)
        blind, checkpoint = root / "BLIND_PREDICTIONS.npz", root / "CHECKPOINT.pt"
        if not all(
            (
                receipt["status"] == "BLIND_COMPLETE",
                receipt["v_targets_loaded"] is False,
                receipt["panel_sha256_before"] == panel_sha,
                receipt["panel_sha256_after"] == panel_sha,
                _sha256(blind) == receipt["blind_predictions_sha256"],
                _sha256(checkpoint) == receipt["checkpoint_sha256"],
            )
        ):
            raise ValueError("blind fold seal is invalid")
        with np.load(blind, allow_pickle=False) as archive:
            values = {name: archive[name] for name in archive.files}
        if values["sample_token"].astype(str).tolist() != panel[str(fold_id)]["V"]["tokens"]:
            raise ValueError("blind tokens differ from frozen V panel")
        verified.append((root, receipt, values))
    if seen != set(range(5)):
        raise ValueError("blind fold set is incomplete")
    for root, receipt, values in verified:
        fold_id = int(receipt["fold"])
        tokens = values["sample_token"].astype(str).tolist()
        truth = _targets(args.role_rows, tokens)
        scored = root / "SCORED_PREDICTIONS.npz"
        np.savez_compressed(scored, truth_ttc=truth, **values)
        result = dict(receipt)
        result.update(
            {
                "schema": "phase_ttc_dev32_natural_fold_scored_v1",
                "status": "COMPLETE",
                "scores": {
                    "control": summarize(truth, values["control"]),
                    "agreement": summarize(truth, values["agreement"]),
                },
                "predictions_sha256": _sha256(scored),
                "v_targets_loaded_after_prediction": True,
                "v_targets_loaded": True,
                "all_five_blind_folds_verified_before_target_access": True,
                "verified_fold_set": sorted(seen),
                "fold": fold_id,
            }
        )
        (root / "RESULTS.json").write_text(
            json.dumps(json_safe(result), indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    print(
        json.dumps(
            {"status": "ALL_FIVE_SCORED_AFTER_GLOBAL_BLIND_SEAL", "folds": sorted(seen)},
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
