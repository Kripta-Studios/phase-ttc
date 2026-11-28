"""Create a read-only supplementary provenance receipt for the completed WP6 run."""

from __future__ import annotations

import json
import platform
from pathlib import Path

import numpy as np
import torch

from .run import sha256


def main() -> None:
    torch.set_num_threads(2)
    root = Path.cwd()
    docs = root / "docs/sota_20261121/box_tolerance"
    artifacts = root / "artifacts/sota_20261121/box_tolerance"
    results = json.loads((docs / "RESULTS.json").read_text(encoding="utf-8"))
    index_path = root / "docs/sota_20261121/matched_outer/EVIDENCE_INDEX.json"
    evidence = json.loads(index_path.read_text(encoding="utf-8"))["artifacts"]
    heads: dict[str, dict[str, str]] = {}
    for fold in range(5):
        directory = root / f"operational/matched_outer/run/fold{fold}"
        state = directory / "box_head_seed7.state.pt"
        prediction = directory / "box_head_seed7.npz"
        state_key = state.relative_to(root).as_posix()
        prediction_key = prediction.relative_to(root).as_posix()
        if sha256(state) != evidence[state_key]["sha256"]:
            raise ValueError(f"state differs from evidence index: fold {fold}")
        if sha256(prediction) != evidence[prediction_key]["sha256"]:
            raise ValueError(f"NPZ differs from evidence index: fold {fold}")
        if sha256(state) != results["head_reproduction_audit"]["weight_sha256_by_fold"][str(fold)]:
            raise ValueError(f"result weight binding differs: fold {fold}")
        heads[str(fold)] = {
            "state": state_key,
            "state_sha256": sha256(state),
            "historical_oof_npz": prediction_key,
            "historical_oof_npz_sha256": sha256(prediction),
        }
    sources = [
        "operational/phase_geometry/geometry.py",
        "operational/phase_geometry/heads.py",
        "operational/phase_geometry/metrics.py",
        "operational/phase_geometry/variants.py",
        "operational/box_tolerance/perturb.py",
        "operational/box_tolerance/run.py",
    ]
    quarantine = artifacts / "aborted_refit_quarantine"
    quarantined = {
        path.name: sha256(path) for path in sorted(quarantine.glob("*.state.pt"))
    }
    receipt = {
        "schema": "wp6_box_tolerance_post_audit_v1",
        "supplementary_only": True,
        "execution_receipt_unchanged": True,
        "historical_oof_prediction_parity_max_abs_seconds": results[
            "head_reproduction_audit"
        ]["max_abs_ttc_difference_seconds"],
        "heads": heads,
        "evidence_index": {
            "path": index_path.relative_to(root).as_posix(),
            "sha256": sha256(index_path),
        },
        "sources": {path: sha256(root / path) for path in sources},
        "outputs": {
            "RESULTS.json": sha256(docs / "RESULTS.json"),
            "CURVES.csv": sha256(docs / "CURVES.csv"),
            "predictions.npz": sha256(artifacts / "predictions.npz"),
        },
        "aborted_refit_quarantine": {
            "excluded_from_execution": True,
            "files": quarantined,
        },
        "environment_at_post_audit": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "torch_threads": torch.get_num_threads(),
        },
        "metric_semantics": {
            "iou": "last causal box per query",
            "constant_scale_clipping": "sensor clipping may vary effective scale by frame",
        },
    }
    (artifacts / "POST_AUDIT_RECEIPT.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
