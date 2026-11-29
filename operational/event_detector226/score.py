"""Score sealed event-detector predictions on the exact 160-tick panel."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from operational import per_object_events as pilot
from operational.detector.track_followup.run import _matched_predictions
from operational.detector.track_followup_dev20.run import save_json, sha256_file
from operational.event_detector226 import evaluate as producer


def _scored_schedule(predictions: Mapping[str, Any]) -> dict[str, list[Any]]:
    schedule = {
        sequence_id: list(items[8:])
        for sequence_id, items in predictions["schedule"].items()
    }
    if sum(map(len, schedule.values())) != 160:
        raise ValueError("expected exactly 160 scored ticks after warm-up")
    for sequence_id, items in schedule.items():
        expected = [str(int(item[0])) for item in items]
        if expected != list(predictions["frames"]["event_only"][sequence_id]):
            raise ValueError(f"scored frame calendar mismatch for {sequence_id}")
    return schedule


def score(output: Path, garl_root: Path, report_directory: Path) -> None:
    """Verify the producer seal, materialize only scored references, and report."""
    predictions_path, seal_path = output / "predictions.json", output / "seal.json"
    seal = json.loads(seal_path.read_text(encoding="utf-8"))
    if seal.get("predictions_sha256") != sha256_file(predictions_path):
        raise ValueError("event-detector prediction seal mismatch")
    predictions = json.loads(predictions_path.read_text(encoding="utf-8"))
    truth = pilot.references(garl_root, _scored_schedule(predictions))
    object_count = sum(
        len(values) for by_time in truth.values() for values in by_time.values()
    )
    if object_count != 226:
        raise ValueError(f"expected 226 reference objects, received {object_count}")
    arms = {}
    for name, frames in predictions["frames"].items():
        matched = _matched_predictions(frames, truth, 0.5)
        arms[name] = {
            "objects": object_count,
            "instants": sum(len(values) for values in frames.values()),
            "proposals": predictions["proposal_counts_scored_ticks"][name],
            "matched": len(matched),
            "valid_ttc": sum(
                prediction.get("ttc", {}).get(producer.HEAD) is not None
                for prediction, _ in matched.values()
            ),
            "errors": producer._bootstrap(producer._error_rows(frames, truth)),
        }
    support = {
        name: producer._paired_support(
            frames, predictions["frames"]["monodgp"], truth
        )
        for name, frames in predictions["frames"].items()
        if name != "monodgp"
    }
    online_coverage_path = producer.PROTOCOL.parent / "ONLINE_COVERAGE.json"
    online_coverage = json.loads(online_coverage_path.read_text(encoding="utf-8"))
    emitter_differences_path = producer.PROTOCOL.parent / "EMITTER_DIFFERENCES.json"
    emitter_differences = json.loads(
        emitter_differences_path.read_text(encoding="utf-8")
    )
    results = {
        "schema": "phase_ttc_event_detector226_results_v2",
        "status": "complete_development_exposed",
        "arms": arms,
        "support_vs_monodgp": support,
        "lineage": {
            "predictions_sha256": sha256_file(predictions_path),
            "seal_sha256": sha256_file(seal_path),
            "producer_runner_sha256": seal["runner_sha256"],
            "scorer_sha256": sha256_file(Path(__file__)),
            "proposals_sha256": sha256_file(producer.PROPOSALS),
        },
        "scoring_correction": (
            "The first scoring pass included 160 warm-up ticks in the denominator (438). "
            "Predictions and their pre-reference seal remain unchanged. This independent "
            "scorer materializes only schedule[sequence][8:] and enforces 160 ticks/226 objects."
        ),
        "online_event_only_control": {
            **online_coverage,
            "source_sha256": sha256_file(online_coverage_path),
            "offline_comparison": {
                **emitter_differences,
                "source_sha256": sha256_file(emitter_differences_path),
            },
            "boundary": (
                "This timed event-only producer is reported separately from the cached "
                "offline evaluation. No timed hybrid measurement exists."
            ),
        },
        "latency_boundary": (
            "Proposal artifacts contain no per-frame raster/network timings; latency is "
            "reported only from the separately instrumented local runner."
        ),
        "claim_boundary": (
            "dev20 development panel; detector train identities disjoint, not external"
        ),
    }
    report_directory.mkdir(parents=True, exist_ok=True)
    save_json(report_directory / "RESULTS.json", results)
    lines = [
        "# Detector nativo de eventos · panel 226",
        "",
        "Evaluación a IoU 0,5 con tracker persistente, `GEO_LEARNED` y calibración "
        "isotónica piloto12.",
        "",
        "| Brazo | Propuestas | Localizados | TTC válido | Error firmado (IC95) | MAE (IC95) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name in ("monodgp", "event_only", "hybrid"):
        item, errors = arms[name], arms[name]["errors"]
        signed, mae = errors["calibrated_signed"], errors["calibrated_mae"]
        lines.append(
            f"| {name} | {item['proposals']} | {item['matched']}/226 | "
            f"{item['valid_ttc']} | {signed['point_seconds']:.3f} "
            f"[{signed['ci95_seconds'][0]:.3f}, {signed['ci95_seconds'][1]:.3f}] | "
            f"{mae['point_seconds']:.3f} [{mae['ci95_seconds'][0]:.3f}, "
            f"{mae['ci95_seconds'][1]:.3f}] |"
        )
    lines += ["", "## Soporte frente a MonoDGP", ""]
    for name in ("event_only", "hybrid"):
        item, paired = support[name], support[name]["paired_mae"]
        lines.append(
            f"- {name}: común {item['common']}, ganado {item['gained']}, perdido "
            f"{item['lost']}; MAE pareado candidato/MonoDGP "
            f"{paired['candidate_mae_seconds']:.3f}/{paired['baseline_mae_seconds']:.3f} s, "
            f"Δ {paired['delta_mae_seconds']:.3f} "
            f"(IC95 [{paired['delta_mae_ci95_seconds'][0]:.3f}, "
            f"{paired['delta_mae_ci95_seconds'][1]:.3f}])."
        )
    lines += [
        "",
        "## Control online event-only",
        "",
        f"El emisor cronometrado localizó {online_coverage['localized']}/226, emitió "
        f"{online_coverage['with_ttc']} TTC y obtuvo MAE "
        f"{online_coverage['calibrated_mae_seconds']:.3f} s. El caché offline obtuvo "
        f"{arms['event_only']['errors']['calibrated_mae']['point_seconds']:.3f} s. Son "
        "productores distintos y no se mezclan sus métricas. La comparación regenerable "
        f"registró {emitter_differences['over_one_pixel']}/"
        f"{emitter_differences['proposals_compared']} cajas con diferencia >1 px y "
        f"{emitter_differences['availability_disagreements']} discordancias de TTC. No "
        "existe medición online del híbrido.",
        "",
        "El comparador MonoDGP agnóstico a clase emite 144 TTC; el replay histórico "
        "class-aware emitió 145. Son productores distintos y no se sustituyen entre sí.",
        "",
        "Corrección: el primer pase contó warm-up y mostró 438. Las predicciones "
        "selladas no cambiaron; este scorer independiente exige 160 ticks y 226 objetos.",
        "Los IC remuestrean secuencias completas.",
        "",
    ]
    (report_directory / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--garl", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path, default=producer.PROTOCOL.parent)
    args = parser.parse_args(argv)
    score(args.out, args.garl, args.report_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
