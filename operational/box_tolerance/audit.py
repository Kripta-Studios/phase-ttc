"""Create a read-only supplementary provenance receipt for the completed WP6 run."""

from __future__ import annotations

import argparse
import csv
import json
import platform
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

from operational.phase_geometry.metrics import BAND_WEIGHTS, BANDS, band_index, row_mid

from .run import sha256


def prediction_key(family: str, level: float) -> str:
    """Return the key used by the closed WP6 prediction archive."""
    return f"{family}_{level:g}"


def sequence_band_aggregates(
    groups: NDArray[Any],
    truth: NDArray[Any],
    prediction: NDArray[Any],
    *,
    family: str,
    level: float,
) -> list[dict[str, Any]]:
    """Aggregate MiD into sufficient statistics for sequence bootstrap resampling."""
    names = np.asarray(groups).astype(str)
    mids = row_mid(truth, prediction)
    bands = band_index(truth)
    rows: list[dict[str, Any]] = []
    for sequence in sorted(set(names.tolist())):
        sequence_member = names == sequence
        for band_number, band_name in enumerate(BANDS):
            member = sequence_member & (bands == band_number)
            finite = member & np.isfinite(mids)
            rows.append(
                {
                    "family": family,
                    "level": float(level),
                    "prediction_key": prediction_key(family, level),
                    "sequence_id": sequence,
                    "band": band_name,
                    "band_weight": BAND_WEIGHTS[band_name],
                    "row_count": int(member.sum()),
                    "finite_mid_count": int(finite.sum()),
                    "mid_sum": float(mids[finite].sum()),
                }
            )
    return rows


def write_sequence_aggregates(
    results: dict[str, Any], inputs: Path, predictions_path: Path, output: Path
) -> None:
    """Write compact per-sequence/band sufficient statistics from closed artifacts."""
    with np.load(inputs, allow_pickle=False) as archive:
        groups = archive["group_id"]
        truth = archive["target_ttc"]
    rows: list[dict[str, Any]] = []
    with np.load(predictions_path, allow_pickle=False) as predictions:
        for condition in results["conditions"]:
            family = str(condition["family"])
            level = float(condition["level"])
            key = prediction_key(family, level)
            if key not in predictions.files:
                raise KeyError(f"closed prediction archive lacks {key}")
            condition_rows = sequence_band_aggregates(
                groups,
                truth,
                predictions[key],
                family=family,
                level=level,
            )
            rows.extend(condition_rows)
            totals = {
                band: (
                    sum(r["mid_sum"] for r in condition_rows if r["band"] == band),
                    sum(r["finite_mid_count"] for r in condition_rows if r["band"] == band),
                )
                for band in BANDS
            }
            overall = sum(
                BAND_WEIGHTS[band] * totals[band][0] / totals[band][1] for band in BANDS
            )
            if abs(overall - float(condition["overall"]["point"])) > 1e-9:
                raise ValueError(f"aggregate reconstruction differs for {key}")
    fields = [
        "family",
        "level",
        "prediction_key",
        "sequence_id",
        "band",
        "band_weight",
        "row_count",
        "finite_mid_count",
        "mid_sum",
    ]
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write-sequence-aggregates",
        action="store_true",
        help="derive sequence/band sufficient statistics from the closed prediction archive",
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    root = Path.cwd()
    docs = root / "docs/sota_20261121/box_tolerance"
    artifacts = root / "artifacts/sota_20261121/box_tolerance"
    results = json.loads((docs / "RESULTS.json").read_text(encoding="utf-8"))
    aggregates_path = docs / "SEQUENCE_BAND_AGGREGATES.csv"
    if args.write_sequence_aggregates:
        write_sequence_aggregates(
            results,
            root / "artifacts/sota_20261118/geometry/work/train_inputs.npz",
            artifacts / "predictions.npz",
            aggregates_path,
        )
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
            **(
                {"SEQUENCE_BAND_AGGREGATES.csv": sha256(aggregates_path)}
                if aggregates_path.is_file()
                else {}
            ),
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
