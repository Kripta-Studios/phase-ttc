"""Score the sealed raw associations on the frozen disjoint temporal dev20 panel."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from operational.detector.run_motion import ARMS, _sequence_counts, paired_sequence_bootstrap
from operational.detector.track_followup.run import (
    assert_same_box_multisets,
    paired_ttc_support,
)
from operational.detector.track_followup_dev20 import run as base
from operational.detector.track_followup_dev20_temporal import run as temporal

SEED = 20261130
REPLICATES = 10_000


def score(output: Path, garl_root: Path, report_directory: Path) -> dict[str, Any]:
    """Verify both association seals before loading exact-calendar references."""
    from operational import per_object_events as pilot

    predictions_path = output / "predictions.json"
    base_seal_path = output / "base_seal.json"
    wrapper_seal_path = output / "seal.json"
    wrapper = json.loads(wrapper_seal_path.read_text(encoding="utf-8"))
    base_seal = json.loads(base_seal_path.read_text(encoding="utf-8"))
    prediction_sha = base.sha256_file(predictions_path)
    if wrapper.get("predictions_sha256") != prediction_sha:
        raise ValueError("temporal wrapper prediction seal mismatch")
    if wrapper.get("base_seal_sha256") != base.sha256_file(base_seal_path):
        raise ValueError("temporal base seal hash mismatch")
    if base_seal.get("predictions_sha256") != prediction_sha:
        raise ValueError("temporal base prediction seal mismatch")
    predictions = json.loads(predictions_path.read_text(encoding="utf-8"))
    truth = pilot.references(garl_root, predictions["schedule"])
    followup = predictions["arms"]["followup"]
    original = predictions["arms"]["original"]
    assert_same_box_multisets(followup, original)
    base.SEED = SEED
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
                arm: base._cluster_mae_bootstrap(
                    base._sequence_error_values(frames, truth, threshold, arm)
                )
                for arm in ARMS
            }
            for tracker_name, frames in (("followup", followup), ("original", original))
        }
        common_delta_bootstrap[key] = {
            arm: base._paired_common_delta_bootstrap(
                followup, original, truth, threshold, arm
            )
            for arm in ARMS
        }
    result = {
        "artifact_type": "phase_ttc_track_followup_dev20_temporal_raw_results_v1",
        "status": "complete_same_sequences_disjoint_time",
        "population": {
            "sequences": len(truth),
            "scored_instants": sum(len(values) for values in followup.values()),
            "selection_exclusions": json.loads(temporal.TOKENS.read_text())["exclusions"],
        },
        "scores": scores,
        "support": support,
        "paired_ttc_coverage_bootstrap": coverage_bootstrap,
        "mae_sequence_bootstrap": error_bootstrap,
        "paired_common_mae_delta_bootstrap": common_delta_bootstrap,
        "lineage": {
            "predictions_sha256": prediction_sha,
            "base_seal_sha256": base.sha256_file(base_seal_path),
            "wrapper_seal_sha256": base.sha256_file(wrapper_seal_path),
            "tokens_sha256": base.sha256_file(temporal.TOKENS),
        },
        "claim_boundary": "same dev20 sequences at disjoint time; not external or OOF",
        "first_panel_raw_verdict_unchanged": True,
    }
    base.save_json(report_directory / "RAW_RESULTS.json", result)
    lines = [
        "# Confirmación temporal dev20 · asociaciones crudas",
        "",
        "Segundo clip no solapado en los mismos 20 recorridos. Este resultado no modifica el "
        "gate del primer panel.",
        "",
        "| IoU | Tracker | Localizadas | TTC GEO | TTC CS | Switches/pares |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for threshold in ("0.5", "0.3"):
        for name in ("followup", "original"):
            row = scores[threshold][name]
            lines.append(
                f"| {threshold} | {name} | {row['matched']}/{row['objects']} | "
                f"{row['arms'][ARMS[0]]['with_ttc']} | {row['arms'][ARMS[1]]['with_ttc']} | "
                f"{row['id_switches']}/{row['adjacent_pairs']} |"
            )
    lines += ["", "## IoU 0,5 · intervalos por secuencia", ""]
    for arm in ARMS:
        cov = coverage_bootstrap["0.5"][arm]
        delta = common_delta_bootstrap["0.5"][arm]
        sup = support["0.5"][arm]
        lines.append(
            f"- {arm}: común {sup['common']}, nuevo {sup['newly_covered']}, perdido "
            f"{sup['lost']}; Δ cobertura {cov['point_percentage_points']:.3f} pp "
            f"[{cov['ci95_percentage_points'][0]:.3f}, "
            f"{cov['ci95_percentage_points'][1]:.3f}]; ΔMAE común "
            f"{delta['point_seconds']:.3f} s [{delta['ci95_seconds'][0]:.3f}, "
            f"{delta['ci95_seconds'][1]:.3f}] (n={delta['denominator']})."
        )
    report_directory.mkdir(parents=True, exist_ok=True)
    (report_directory / "RAW_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--association", type=Path, required=True)
    parser.add_argument("--garl", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    score(args.association, args.garl, args.report_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
