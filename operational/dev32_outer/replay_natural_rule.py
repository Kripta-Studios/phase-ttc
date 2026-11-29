"""Replay the stored geometry model and agreement rule without opening TTC labels."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from operational.agreement_blend.evaluate import agreement_mask, phase_blend
from operational.clean_ttc_boost.run import BoostModel
from operational.dev32_outer.dev32_history import _sha256
from operational.dev32_outer.mixed_fold import _filtered_rows
from operational.dev32_outer.reduced_fold import _geometry


def replay(root: Path, roles: list[Path]) -> dict:
    receipt = json.loads((root / "BLIND_RESULTS.json").read_bytes())
    checkpoint, blind = root / "CHECKPOINT.pt", root / "BLIND_PREDICTIONS.npz"
    if (
        _sha256(checkpoint) != receipt["checkpoint_sha256"]
        or _sha256(blind) != receipt["blind_predictions_sha256"]
    ):
        raise ValueError("Fold files differ from blind receipt")
    # Local research checkpoint contains the fitted sklearn estimator as well as tensors.
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if saved["fold"] != receipt["fold"] or saved["panel_sha256"] != receipt["panel_sha256_before"]:
        raise ValueError("Checkpoint belongs to another panel or fold")
    with np.load(blind, allow_pickle=False) as data:
        tokens = data["sample_token"].astype(str).tolist()
        frame = _filtered_rows(
            roles, ["sample_token", "producer_sensor_times_us", "producer_boxes_xyxy"], tokens
        )
        geometric = _geometry(frame.set_index("sample_token").loc[tokens])
        boost = BoostModel(saved["boost_estimator"]).predict_ttc(geometric)
        control = data["control"]
        active = agreement_mask(control, boost, 2.0)
        candidate = np.where(active, phase_blend(control, boost), control)
        for key, replayed in (("boost", boost), ("activated", active), ("agreement", candidate)):
            if not np.array_equal(replayed, data[key]):
                raise ValueError(f"Replayed {key} differs from the sealed output")
    return {
        "fold": receipt["fold"],
        "rows": len(tokens),
        "checkpoint_sha256": receipt["checkpoint_sha256"],
        "blind_prediction_sha256": receipt["blind_predictions_sha256"],
        "exact": True,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fold", type=Path, action="append", required=True)
    p.add_argument("--role", type=Path, action="append", required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    checks = [replay(root, args.role) for root in args.fold]
    result = {
        "scope": "geometry and agreement replay from sealed control TTC and row-local box history",
        "labels_opened": False,
        "folds": checks,
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
