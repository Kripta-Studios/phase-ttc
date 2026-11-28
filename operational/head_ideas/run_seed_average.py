"""Run the pre-registered WP3 seed-average analysis on existing OOF predictions.

No model is trained.  The command reads only TRAIN40 targets/metadata and the frozen
``RGB_ROBUST_CS`` held-out prediction jobs; it never reads FCWD or Test12.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from operational.geometry_robust import robust
from operational.phase_geometry import metrics
from operational.phase_geometry.metrics import BANDS, band_index, failed, json_safe

from .seed_average import build_results, stitch_oof

ARM = "RGB_ROBUST_CS"
SEEDS = (7, 13, 21)
PUBLISHED_SEED_MEAN_OVERALL = 38.86
REFERENCE_TOLERANCE_MID = 0.1


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _npz(path: Path) -> dict[str, NDArray[Any]]:
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def _fmt(value: float) -> str:
    return f"{value:+.3f}" if value else "0.000"


def _interval(value: dict[str, Any]) -> str:
    return f"{_fmt(value['point'])} [{_fmt(value['ci95'][0])}, {_fmt(value['ci95'][1])}]"


def _render_report(result: dict[str, Any]) -> str:
    scores = result["scores"]
    contrasts = result["contrasts"]
    primary = contrasts["vs_S7"]["NOSAT"]
    decision = result["decision"]
    reference = result["reference_reproduction"]
    reference_text = (
        f"la referencia previa es {reference['expected']:.2f} y la diferencia absoluta "
        f"{reference['absolute_difference']:.3f} MiD"
        if reference["expected"] is not None
        else "el control de referencia publicada no se aplicó a esta ejecución de prueba"
    )
    rows = [
        "# WP3 \u00b7 Promedio de semillas sobre predicciones OOF",
        "",
        (
            "Informe generado desde `RESULTS.json`. Menor es mejor. Protocolo SHA-256 "
            f"`{result['protocol_sha256']}`. No se usaron FCWD ni Test12."
        ),
        "",
        "## Veredicto",
        "",
        (
            f"**{'PASA' if decision['passes'] else 'NO PASA'}** la regla prerregistrada. "
            f"En NOSAT, `MEAN_S7_S13_S21 - S7` = {_interval(primary)} MiD. "
            f"Bandas con empeoramiento concluyente: "
            f"{', '.join(decision['significantly_worse_bands']) or 'ninguna'}. "
            f"Mejora en {decision['sequences_better']} de "
            f"{decision['sequences_total']} secuencias (control descriptivo)."
        ),
        "",
        "La media se hace sobre TTC fila a fila, no sobre pérdidas ni fases. La decisión "
        "excluye las 46 filas SAT, que se muestran aparte.",
        "",
        "## Puntuaciones",
        "",
        "| Brazo | ALL | NOSAT | SAT | FR ALL |",
        "|---|---:|---:|---:|---:|",
    ]
    for arm in ("S7", "S13", "S21", "MEAN_S7_S13_S21"):
        rows.append(
            f"| {arm} | {scores[arm]['ALL']['overall']:.3f} | "
            f"{scores[arm]['NOSAT']['overall']:.3f} | {scores[arm]['SAT']['overall']:.3f} | "
            f"{result['failures'][arm]['ALL']['count']}/{result['counts']['ALL']} "
            f"({100 * result['failures'][arm]['ALL']['rate']:.5f} %) |"
        )
    rows += [
        "",
        "La media de los tres Overall individuales en ALL es "
        f"{reference['observed']:.3f}; {reference_text}.",
        "",
        "## Contraste primario por banda (NOSAT)",
        "",
        "| Componente | Diferencia [IC 95 %] |",
        "|---|---:|",
        f"| Overall | {_interval(primary)} |",
    ]
    for band in BANDS:
        point = primary["band_point"][band]
        lo, hi = primary["band_ci95"][band]
        rows.append(f"| {band} | {_fmt(point)} [{_fmt(lo)}, {_fmt(hi)}] |")
    rows += [
        "",
        "## Controles descriptivos",
        "",
        "| Comparador | ALL | NOSAT | SAT |",
        "|---|---:|---:|---:|",
    ]
    for comparator in ("S7", "S13", "S21"):
        block = contrasts[f"vs_{comparator}"]
        rows.append(
            f"| {comparator} | {_interval(block['ALL'])} | "
            f"{_interval(block['NOSAT'])} | {_interval(block['SAT'])} |"
        )
    rows += [
        "",
        "Hay una sola comparación confirmatoria, frente a S7 en NOSAT. Los controles "
        "frente a S13/S21 no cambian el veredicto y no se interpretan aisladamente.",
        "",
        "## Caveat operativo: tasa de fallo",
        "",
        (
            "La regla estadística PASA sin cambios, pero el promedio crea una salida con "
            "`|TTC| < 0,1 s`, que el contrato oficial marca como fallo operativo. S7 no "
            "tiene fallos. La fila afectada se conserva en `RESULTS.json` y en el parquet."
        ),
        "",
        "| Brazo | Fila | Token | Secuencia | Pliegue | SAT | TTC (s) |",
        "|---|---:|---|---|---:|---:|---:|",
    ]
    for arm, failures in result["failed_rows"].items():
        for row in failures:
            rows.append(
                f"| {arm} | {row['row_index']} | `{row['sample_token']}` | "
                f"`{row['sequence_id']}` | {row['fold']} | {str(row['is_sat']).lower()} | "
                f"{row['prediction_ttc_s']:.7f} |"
            )
    rows += [
        "",
        "## Población, alineación y limitaciones",
        "",
        f"- Filas: ALL {result['counts']['ALL']:,}; NOSAT {result['counts']['NOSAT']:,}; "
        f"SAT {result['counts']['SAT']:,}; {result['sequences']} secuencias.",
        "- Contrato de alineación: los NPZ históricos contienen `rows` y predicciones, "
        "no tokens embebidos. Los tokens, secuencias y pliegues se toman por índice de "
        "`train_inputs.npz`; cada job solo puede escribir filas cuyo `fold` coincide con "
        "su `F`, con cobertura exacta una vez por semilla. NPZ jobs contain row indices, "
        "not sample tokens.",
        f"- Predicciones OOF: `{result['artifact']['relative_path']}`, SHA-256 "
        f"`{result['artifact']['sha256']}`.",
        "- Los productores RGB vieron las secuencias evaluadas; solo la cabeza es OOF. TRAIN40 "
        "es desarrollo expuesto. Esto no confirma generalización ni autoriza un envío al test.",
        "",
        "## Huellas de las fuentes",
        "",
        "| Fuente | SHA-256 |",
        "|---|---|",
        f"| `train_inputs.npz` | `{result['source_sha256']['train_inputs']}` |",
        f"| `robust_work.npz` | `{result['source_sha256']['robust_work']}` |",
    ]
    for name, digest in sorted(result["source_sha256"]["jobs"].items()):
        rows.append(f"| `RGB_ROBUST_CS__{name.replace('_', '__')}.npz` | `{digest}` |")
    for name, digest in sorted(result["source_sha256"]["job_receipts"].items()):
        rows.append(f"| recibo `{name}` | `{digest}` |")
    for name, digest in sorted(result["executed_python_sources"].items()):
        rows.append(f"| código `{name}` | `{digest}` |")
    rows += [
        "",
        "La lista completa y el contrato de alineación también están en "
        "`artifacts/sota_20261121/head_ideas/MANIFEST.json`.",
        "",
        "## Reproducción",
        "",
        "```powershell",
        "$env:OMP_NUM_THREADS='2'; $env:MKL_NUM_THREADS='2'; $env:OPENBLAS_NUM_THREADS='2'",
        ".venv\\Scripts\\python.exe -m operational.head_ideas.run_seed_average",
        "```",
        "",
    ]
    return "\n".join(rows)


def run_experiment(
    *,
    protocol: Path,
    train_inputs: Path,
    robust_work: Path,
    jobs: Path,
    docs: Path,
    artifacts: Path,
    replicates: int = 10_000,
    bootstrap_seed: int = 20261128,
    expected_reference: float | None = PUBLISHED_SEED_MEAN_OVERALL,
) -> dict[str, Any]:
    """Evaluate, validate, fingerprint, and materialize the fixed WP3 experiment."""
    train = _npz(train_inputs)
    robust_data = _npz(robust_work)
    required = {"sample_token", "group_id", "fold", "target_ttc"}
    if not required.issubset(train):
        raise ValueError(f"train inputs missing {sorted(required - set(train))}")
    folds = np.asarray(train["fold"], dtype=np.int64)
    truth = np.asarray(train["target_ttc"], dtype=np.float64)
    groups = np.asarray(train["group_id"]).astype(str)
    tokens = np.asarray(train["sample_token"]).astype(str)
    if not (len(folds) == len(truth) == len(groups) == len(tokens)):
        raise ValueError("TRAIN40 alignment arrays differ in length")
    predictions = {seed: stitch_oof(jobs, ARM, seed, folds) for seed in SEEDS}
    sat = robust.raw_r_column(robust_data["r_short"], "sat") > 0
    if sat.shape != truth.shape:
        raise ValueError("SAT mask differs from TRAIN40 population")
    bands = band_index(truth)
    result = build_results(
        truth,
        bands,
        groups,
        sat,
        predictions,
        replicates=replicates,
        bootstrap_seed=bootstrap_seed,
    )
    candidate = result.pop("candidate_ttc")
    observed_reference = float(
        np.mean([result["scores"][f"S{s}"]["ALL"]["overall"] for s in SEEDS])
    )
    reference_check = {
        "expected": expected_reference,
        "observed": observed_reference,
        "absolute_difference": (
            abs(observed_reference - expected_reference) if expected_reference is not None else None
        ),
        "tolerance": REFERENCE_TOLERANCE_MID,
    }
    if (
        expected_reference is not None
        and reference_check["absolute_difference"] >= REFERENCE_TOLERANCE_MID
    ):
        raise ValueError(f"published reference reproduction failed: {reference_check}")
    docs.mkdir(parents=True, exist_ok=True)
    artifacts.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(
        {
            "row_index": np.arange(len(truth), dtype=np.int64),
            "sample_token": tokens,
            "sequence_id": groups,
            "fold": folds,
            "is_sat": sat,
            "RGB_ROBUST_CS_S7_ttc": predictions[7],
            "RGB_ROBUST_CS_S13_ttc": predictions[13],
            "RGB_ROBUST_CS_S21_ttc": predictions[21],
            "SINGLE_S7_ttc": predictions[7],
            "MEAN_S7_S13_S21_ttc": candidate,
            "SINGLE_S7_failed": failed(predictions[7]),
            "MEAN_S7_S13_S21_failed": failed(candidate),
        }
    )
    parquet = artifacts / "OOF_PREDICTIONS.parquet"
    frame.to_parquet(parquet, index=False, compression="zstd")
    job_hashes = {
        f"F{fold}_S{seed}": _sha256(jobs / f"{ARM}__F{fold}__S{seed}.npz")
        for seed in SEEDS
        for fold in sorted(np.unique(folds).tolist())
    }
    receipt_hashes: dict[str, str] = {}
    expected_jobs = [(fold, seed) for seed in SEEDS for fold in sorted(np.unique(folds).tolist())]
    receipt_paths = [jobs / f"{ARM}__F{fold}__S{seed}.json" for fold, seed in expected_jobs]
    if any(path.exists() for path in receipt_paths):
        if not all(path.is_file() for path in receipt_paths):
            raise ValueError("historical job receipts are only partially present")
        for (fold, seed), path in zip(expected_jobs, receipt_paths, strict=True):
            receipt = json.loads(path.read_text(encoding="utf-8"))
            expected_rows = int((folds == fold).sum())
            if (
                receipt.get("arm") != ARM
                or int(receipt.get("fold", -1)) != fold
                or int(receipt.get("seed", -1)) != seed
                or int(receipt.get("eval_rows", -1)) != expected_rows
            ):
                raise ValueError(f"historical job receipt does not match population: {path.name}")
            receipt_hashes[f"F{fold}_S{seed}"] = _sha256(path)
    protocol_hash = _sha256(protocol)
    source_hashes = {
        "protocol": protocol_hash,
        "train_inputs": _sha256(train_inputs),
        "robust_work": _sha256(robust_work),
        "jobs": job_hashes,
        "job_receipts": receipt_hashes,
    }
    python_sources = {
        "run_seed_average.py": _sha256(Path(__file__)),
        "seed_average.py": _sha256(Path(__file__).with_name("seed_average.py")),
        "phase_geometry/metrics.py": _sha256(Path(metrics.__file__)),
        "geometry_robust/robust.py": _sha256(Path(robust.__file__)),
    }
    runtime = {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "pandas": pd.__version__,
    }
    artifact = {
        "relative_path": "artifacts/sota_20261121/head_ideas/OOF_PREDICTIONS.parquet",
        "sha256": _sha256(parquet),
        "rows": int(len(frame)),
        "columns": frame.columns.tolist(),
        "alignment": (
            "NPZ rows index train_inputs; tokens are not embedded in jobs; job F equals "
            "train fold; exact once per seed"
        ),
    }
    arm_predictions = {
        "S7": predictions[7],
        "S13": predictions[13],
        "S21": predictions[21],
        "MEAN_S7_S13_S21": candidate,
    }
    result["failed_rows"] = {
        arm: [
            {
                "row_index": int(index),
                "sample_token": tokens[index],
                "sequence_id": groups[index],
                "fold": int(folds[index]),
                "is_sat": bool(sat[index]),
                "prediction_ttc_s": float(values[index]),
            }
            for index in result["failed_row_indices"][arm]
        ]
        for arm, values in arm_predictions.items()
    }
    result.update(
        schema="wp3_seed_average_results_v2",
        arm=ARM,
        seeds=list(SEEDS),
        protocol_sha256=protocol_hash,
        bootstrap={"replicates": replicates, "seed": bootstrap_seed, "unit": "whole_sequence"},
        reference_reproduction=reference_check,
        source_sha256=source_hashes,
        executed_python_sources=python_sources,
        runtime=runtime,
        artifact=artifact,
        sequences=int(len(np.unique(groups))),
        test12_read=False,
        fcwd_read=False,
    )
    safe_result = json_safe(result)
    (docs / "RESULTS.json").write_text(
        json.dumps(safe_result, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    manifest = {
        "schema": "wp3_seed_average_artifact_v2",
        "artifact": artifact,
        "source_sha256": source_hashes,
        "protocol_sha256": protocol_hash,
        "executed_python_sources": python_sources,
        "runtime": runtime,
        "receipt_validation": {
            "expected": len(expected_jobs),
            "validated": len(receipt_hashes),
            "scope": "arm/fold/seed/eval_rows metadata; NPZ bytes bound separately by SHA-256",
        },
    }
    (artifacts / "MANIFEST.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (docs / "REPORT.md").write_text(_render_report(safe_result), encoding="utf-8")
    return safe_result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--protocol", type=Path, default=Path("docs/sota_20261121/head_ideas/PROTOCOL.md")
    )
    parser.add_argument(
        "--train-inputs",
        type=Path,
        default=Path("artifacts/sota_20261118/geometry/work/train_inputs.npz"),
    )
    parser.add_argument(
        "--robust-work",
        type=Path,
        default=Path("artifacts/sota_20261118/geometry_robust/work/robust_work.npz"),
    )
    parser.add_argument(
        "--jobs", type=Path, default=Path("artifacts/sota_20261118/saturation_scale/work/jobs")
    )
    parser.add_argument("--docs", type=Path, default=Path("docs/sota_20261121/head_ideas"))
    parser.add_argument(
        "--artifacts", type=Path, default=Path("artifacts/sota_20261121/head_ideas")
    )
    args = parser.parse_args()
    result = run_experiment(
        protocol=args.protocol,
        train_inputs=args.train_inputs,
        robust_work=args.robust_work,
        jobs=args.jobs,
        docs=args.docs,
        artifacts=args.artifacts,
    )
    print(json.dumps({"decision": result["decision"], "artifact": result["artifact"]}, indent=2))


if __name__ == "__main__":
    main()
