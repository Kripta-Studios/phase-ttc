"""Measure the fixed RGB/event proposal complementarity ceiling on dev20."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from operational import per_object_events as pilot
from operational.coverage226 import run as coverage

ROOT = Path(__file__).resolve().parents[2]
EVENT_PROPOSALS = ROOT / "artifacts/sota_20261121/event_detector226/proposals.json"
EVENT_RECEIPT = ROOT / "docs/sota_20261121/event_detector226/TRAINING_RECEIPT.json"
DOCS = ROOT / "docs/sota_20261121/coverage226"
EXPECTED_EVENT_SHA256 = "91329cee22ca12a69999a3dcd9905a336a142f1c33e595c5c4082520b94e0aaf"


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def reference_key(sequence: str, timestamp: str, reference: Mapping[str, Any]) -> str:
    return f"{sequence}/{timestamp}/{reference['id']}"


def matched_reference_keys(
    sequence: str,
    timestamp: str,
    proposals: Sequence[Mapping[str, Any]],
    references: Sequence[Mapping[str, Any]],
) -> set[str]:
    return {
        reference_key(sequence, timestamp, references[right])
        for _, right in coverage.match_indices(proposals, references)
    }


def breakdown(universe: set[str], event_matches: set[str], rgb_matches: set[str]) -> dict[str, int]:
    """Partition reference identities by independent matchability from each modality."""
    if not event_matches <= universe or not rgb_matches <= universe:
        raise ValueError("Match sets must be subsets of the reference universe")
    return {
        "event_only": len(event_matches - rgb_matches),
        "rgb_only": len(rgb_matches - event_matches),
        "both": len(event_matches & rgb_matches),
        "neither": len(universe - (event_matches | rgb_matches)),
    }


def _event_frames(raw: Mapping[str, Any], scored: Mapping[str, Any]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for sequence, by_time in scored.items():
        if sequence not in raw:
            raise ValueError(f"Event proposals missing sequence {sequence}")
        output[sequence] = {}
        for timestamp in by_time:
            if timestamp not in raw[sequence]:
                raise ValueError(f"Event proposals missing {sequence}/{timestamp}")
            rows = raw[sequence][timestamp]
            if len(rows) > 32:
                raise ValueError("Sealed event proposal budget exceeds 32")
            output[sequence][timestamp] = [
                {"box": list(map(float, row[:4])), "score": float(row[4]), "source": "event"}
                for row in rows
            ]
    return output


def _configuration(
    name: str,
    rgb_budget: int,
    truth: Mapping[str, Any],
    rgb: Mapping[str, Any],
    event: Mapping[str, Any],
    small: set[str],
) -> dict[str, Any]:
    universe: set[str] = set()
    event_matches: set[str] = set()
    rgb_matches: set[str] = set()
    union_matches: set[str] = set()
    union_sources = {"event": 0, "rgb": 0}
    proposal_counts = {"event": 0, "rgb": 0, "combined": 0}

    for sequence, by_time in truth.items():
        for timestamp, references in by_time.items():
            event_rows = event[sequence][timestamp][:32]
            rgb_rows = [dict(row, source="rgb") for row in rgb[sequence][timestamp][:rgb_budget]]
            combined = rgb_rows + event_rows
            proposal_counts["event"] += len(event_rows)
            proposal_counts["rgb"] += len(rgb_rows)
            proposal_counts["combined"] += len(combined)
            universe.update(reference_key(sequence, timestamp, row) for row in references)
            event_matches.update(
                matched_reference_keys(sequence, timestamp, event_rows, references)
            )
            rgb_matches.update(matched_reference_keys(sequence, timestamp, rgb_rows, references))
            for left, right in coverage.match_indices(combined, references):
                union_matches.add(reference_key(sequence, timestamp, references[right]))
                union_sources[str(combined[left]["source"])] += 1

    independent = breakdown(universe, event_matches, rgb_matches)
    independent_small = breakdown(small, event_matches & small, rgb_matches & small)
    return {
        "name": name,
        "budgets": {"rgb": rgb_budget, "event": 32},
        "proposals": proposal_counts,
        "references": len(universe),
        "independent_matchability": {
            **independent,
            "union": len(event_matches | rgb_matches),
            "event_total": len(event_matches),
            "rgb_total": len(rgb_matches),
        },
        "joint_one_to_one": {
            "matched": len(union_matches),
            "recall": len(union_matches) / len(universe),
            "assigned_proposal_source": union_sources,
            "difference_from_independent_union": len(union_matches)
            - len(event_matches | rgb_matches),
        },
        "small_references": {
            "definition": "reference box area <= empirical dev20 1/3 quantile",
            "references": len(small),
            "independent_matchability": {
                **independent_small,
                "union": len((event_matches | rgb_matches) & small),
                "event_total": len(event_matches & small),
                "rgb_total": len(rgb_matches & small),
            },
            "joint_one_to_one_matched": len(union_matches & small),
        },
    }


def calculate(eap_root: Path, garl_root: Path) -> dict[str, Any]:
    event_sha = digest(EVENT_PROPOSALS)
    if event_sha != EXPECTED_EVENT_SHA256:
        raise ValueError("Sealed event proposals SHA-256 differs")
    receipt = json.loads(EVENT_RECEIPT.read_text(encoding="utf-8"))
    sealed = receipt["sealed_artifacts"]["proposals"]
    if (
        sealed["sha256"] != event_sha
        or not receipt["integrity_seals"]["proposals_match_training_json"]
    ):
        raise ValueError("Event proposal receipt does not bind the supplied artifact")

    tokens = json.loads(coverage.TOKENS.read_text(encoding="utf-8"))
    baseline = json.loads(coverage.BASELINE.read_text(encoding="utf-8"))["arms"]["followup"]
    rgb, projection = coverage._oracle_frames(tokens, eap_root)
    truth_all = pilot.references(garl_root, tokens["calendar"])
    truth = {
        sequence: {
            timestamp: rows
            for timestamp, rows in by_time.items()
            if timestamp in baseline[sequence]
        }
        for sequence, by_time in truth_all.items()
    }
    event = _event_frames(json.loads(EVENT_PROPOSALS.read_text(encoding="utf-8")), truth)
    references = [
        (sequence, timestamp, row)
        for sequence, by_time in truth.items()
        for timestamp, rows in by_time.items()
        for row in rows
    ]
    if len(references) != 226:
        raise ValueError("Expected the fixed 226-reference dev20 denominator")
    areas = np.asarray(
        [
            max(0.0, float(row["box"][2]) - float(row["box"][0]))
            * max(0.0, float(row["box"][3]) - float(row["box"][1]))
            for _, _, row in references
        ]
    )
    small_threshold = float(np.quantile(areas, 1 / 3))
    small = {
        reference_key(sequence, timestamp, row)
        for (sequence, timestamp, row), area in zip(references, areas, strict=True)
        if area <= small_threshold
    }
    return {
        "schema": "phase_ttc_dev20_rgb_event_complementarity_v1",
        "status": "DIAGNOSTIC_ONLY_NO_SELECTION",
        "protocol": {
            "panel": "fixed first dev20 panel",
            "scored_instants": sum(len(by_time) for by_time in truth.values()),
            "references": len(references),
            "iou_threshold": 0.5,
            "matching": "maximum-cardinality one-to-one Hungarian, then IoU",
            "labels": "DNF helper, exact sequence/timestamp calendar filter before materialization",
            "class_recall_reported": False,
            "class_recall_reason": "DNF reference helper exposes no ground-truth class field",
            "no_training_or_weight_selection": True,
        },
        "source_sha256": {
            "event_proposals": event_sha,
            "event_training_receipt": digest(EVENT_RECEIPT),
            "rgb_tokens": digest(coverage.TOKENS),
            "rgb_association_predictions": digest(coverage.BASELINE),
            "rgb_association_seal": digest(coverage.BASELINE_SEAL),
            "coverage226_protocol": digest(coverage.PROTOCOL),
        },
        "rgb_projection_diagnostics": projection,
        "small_area_threshold_px2": small_threshold,
        "configurations": {
            "rgb_top32_plus_event_top32": _configuration(
                "RGB top32 + event top32", 32, truth, rgb, event, small
            ),
            "rgb_all50_plus_event_top32": _configuration(
                "RGB all available 50 + event top32", 50, truth, rgb, event, small
            ),
        },
        "interpretation_boundary": (
            "Oracle localization complementarity only; it is not deployable TTC coverage, "
            "does not choose fusion weights, and does not alter the frozen panel result."
        ),
    }


def markdown(result: Mapping[str, Any]) -> str:
    rows = []
    for value in result["configurations"].values():
        split = value["independent_matchability"]
        joint = value["joint_one_to_one"]
        small = value["small_references"]
        rows.append(
            f"| {value['name']} | {split['event_only']} | {split['rgb_only']} | "
            f"{split['both']} | {split['neither']} | {joint['matched']}/226 "
            f"({100 * joint['recall']:.1f}%) | {small['joint_one_to_one_matched']}/"
            f"{small['references']} |"
        )
    return "\n".join(
        [
            "# Complementariedad RGB–eventos en dev20",
            "",
            "Diagnóstico de techo, no una selección de modelo. Se combinaron las propuestas "
            "reales selladas del detector de eventos con las propuestas RGB congeladas, en "
            "los mismos 160 instantes y 226 objetos de referencia, con asignación bipartita "
            "one-to-one a IoU ≥ 0,5.",
            "",
            "| Configuración | Sólo evento | Sólo RGB | Ambas | Ninguna | "
            "Unión one-to-one | Pequeños one-to-one |",
            "|---|---:|---:|---:|---:|---:|---:|",
            *rows,
            "",
            "`Sólo evento`, `sólo RGB`, `ambas` y `ninguna` clasifican referencias por "
            "matchability independiente. `Unión one-to-one` vuelve a resolver una única "
            "asignación conjunta, de modo que una propuesta no puede cubrir dos referencias.",
            "",
            f"Pequeño significa área de bbox ≤ {result['small_area_threshold_px2']:.3f} px² "
            "(tercil inferior empírico del panel; 76 referencias). No se informa recall por "
            "clase: el helper DNF entrega id, bbox y TTC, pero no clase ground truth.",
            "",
            "No se reentrenó ningún detector, no se ajustaron pesos/umbrales y no se hicieron "
            "selecciones con dev20. Este es sólo un techo de localización; no equivale a "
            "cobertura TTC desplegable ni modifica el resultado congelado.",
            "",
            "## Integridad",
            "",
            f"- Propuestas de eventos: `{result['source_sha256']['event_proposals']}`",
            "- Predicciones RGB congeladas: "
            f"`{result['source_sha256']['rgb_association_predictions']}`",
            f"- Calendario/tokens RGB: `{result['source_sha256']['rgb_tokens']}`",
            "",
        ]
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eap", type=Path, default=Path(r"E:\eAP_dataset"))
    parser.add_argument("--garl", type=Path, default=Path(r"E:\GarlTTC_dataset"))
    parser.add_argument("--docs", type=Path, default=DOCS)
    args = parser.parse_args()
    result = calculate(args.eap, args.garl)
    args.docs.mkdir(parents=True, exist_ok=True)
    json_path = args.docs / "COMPLEMENTARITY.json"
    md_path = args.docs / "COMPLEMENTARITY.md"
    json_path.write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    md_path.write_text(markdown(result), encoding="utf-8")
    hashes = {
        "COMPLEMENTARITY.json": digest(json_path),
        "COMPLEMENTARITY.md": digest(md_path),
    }
    (args.docs / "COMPLEMENTARITY.SHA256.json").write_text(
        json.dumps(hashes, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(hashes))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
