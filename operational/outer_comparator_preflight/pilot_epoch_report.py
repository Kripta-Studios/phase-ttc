"""Generate the fail-closed scientific report for the two train-only pilots."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

EXPECTED_ROWS = 53_890
EXPECTED_SEQUENCES = 24
EXPECTED_ROLE = "P"
EXPECTED_GARL_TOKEN_SET_SHA256 = "c1f8cb1dd6328b94065dab202b324c9ffe5803ad0d33371806a8162dcdfdfeb5"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON root must be an object: {path.name}")
    return value


def _verify_receipt(path: Path, expected_sha256: str, label: str) -> dict[str, Any]:
    observed = _sha256(path)
    if observed != expected_sha256.lower():
        raise ValueError(f"{label} receipt SHA-256 differs")
    receipt = _json(path)
    receipt["_receipt_sha256"] = observed
    return receipt


def _verify_checkpoint(receipt_path: Path, expected_sha256: object) -> dict[str, Any]:
    expected = str(expected_sha256)
    matches = [
        path
        for path in receipt_path.parent.glob("*.pt")
        if path.is_file() and _sha256(path) == expected
    ]
    if len(matches) != 1:
        raise ValueError(f"checkpoint seal has {len(matches)} matching files, expected one")
    return {"sha256": expected, "bytes": matches[0].stat().st_size}


def _validate_r(path: Path, receipt: dict[str, Any]) -> dict[str, Any]:
    runtime = receipt.get("runtime", {})
    source = receipt.get("source_identity", {})
    if (
        receipt.get("schema") != "phase_ttc_r_a5_exact_inner_epoch_measurement_v1"
        or receipt.get("status") != "COMPLETE_ONE_TRAIN_ONLY_EPOCH"
        or int(receipt.get("epoch", -1)) != 1
        or int(receipt.get("examples", -1)) != EXPECTED_ROWS
        or int(source.get("population_size", EXPECTED_ROWS)) != EXPECTED_ROWS
        or source.get("role", EXPECTED_ROLE) != EXPECTED_ROLE
        or receipt.get("train_role_opened") != EXPECTED_ROLE
        or receipt.get("validation_role_opened") is not False
        or receipt.get("outer_role_opened") is not False
        or receipt.get("validation_or_outer_target_values_read") is not False
        or receipt.get("precision_evaluated") is not False
    ):
        raise ValueError("R receipt differs from the frozen one-epoch P-only scope")
    if not runtime.get("host") or not receipt.get("gpu_name"):
        raise ValueError("R runtime host or GPU identity is missing")
    role_match = receipt.get("role_match", {})
    sequence_counts = role_match.get("sequence_counts", {})
    if sequence_counts and int(sequence_counts.get("P", -1)) != EXPECTED_SEQUENCES:
        raise ValueError("R sequence population differs")
    return {
        "receipt_sha256": receipt["_receipt_sha256"],
        "checkpoint": _verify_checkpoint(path, receipt.get("checkpoint_sha256")),
        "consumer": str(receipt["consumer"]),
        "population_size": int(receipt["examples"]),
        "sequence_count": EXPECTED_SEQUENCES,
        "updates": int(receipt["updates"]),
        "batch_size": int(receipt["historical_step_parity"]["batch_size"]),
        "wall_seconds": float(receipt["wall_seconds"]),
        "process_wall_seconds": float(receipt["process_wall_seconds"]),
        "examples_per_second": float(receipt["examples_per_second"]),
        "updates_per_second": float(receipt["updates_per_second"]),
        "peak_cuda_bytes": int(receipt["peak_cuda_bytes"]),
        "gpu_name": str(receipt["gpu_name"]),
        "host": str(runtime["host"]),
        "platform": str(runtime.get("platform", "not_recorded")),
        "torch": str(runtime.get("torch", "not_recorded")),
        "cuda": str(runtime.get("cuda", "not_recorded")),
        "seed": int(receipt["seed"]),
        "recipe_sha256": str(receipt["recipe_sha256"]),
        "repository_commit": str(receipt["repository_commit"]),
        "recipe": "R_A5 RGB, AdamW, BF16, DINO relational distillation",
        "sampling": "frozen shard-grouped epoch order; mixed T2/T3 effective batches",
        "checkpoint_resumable": bool(
            receipt.get("checkpoint_resumable_by_producer_checkpoint", False)
        ),
    }


def _validate_g(path: Path, receipt: dict[str, Any]) -> dict[str, Any]:
    if int(receipt.get("train_rows", -1)) != EXPECTED_ROWS:
        raise ValueError("frozen P population differs between real epochs")
    if (
        receipt.get("schema") != "phase_ttc_garl_p_one_epoch_cost_v1"
        or receipt.get("status") != "COMPLETE_ONE_P_ONLY_EPOCH"
        or int(receipt.get("train_sequences", -1)) != EXPECTED_SEQUENCES
        or receipt.get("sample_token_set_sha256") != EXPECTED_GARL_TOKEN_SET_SHA256
        or receipt.get("validation_source_opened") is not False
        or receipt.get("h_v_targets_read") is not False
        or receipt.get("precision_evaluated") is not False
    ):
        raise ValueError("GARL receipt differs from the frozen one-epoch P-only scope")
    if not receipt.get("host") or not receipt.get("gpu_name"):
        raise ValueError("GARL runtime host or GPU identity is missing")
    contract = receipt.get("update_contract", {})
    sampler_order_sha256 = str(receipt.get("sampler_order_sha256", ""))
    if len(sampler_order_sha256) != 64 or any(
        character not in "0123456789abcdef" for character in sampler_order_sha256
    ):
        raise ValueError("GARL sampler order SHA-256 is missing or malformed")
    if not contract.get("batch_boundaries") or not contract.get("sampling_difference"):
        raise ValueError("GARL sampling contract is incomplete")
    return {
        "receipt_sha256": receipt["_receipt_sha256"],
        "checkpoint": _verify_checkpoint(path, receipt.get("checkpoint_sha256")),
        "consumer": "GARL_visual_lhr",
        "population_size": int(receipt["train_rows"]),
        "sequence_count": int(receipt["train_sequences"]),
        "updates": int(receipt["updates"]),
        "batch_size": int(receipt["batch_size"]),
        "wall_seconds": float(receipt["wall_seconds"]),
        "process_wall_seconds": float(receipt["wall_seconds"]),
        "examples_per_second": float(receipt["rows_per_second"]),
        "updates_per_second": float(receipt["updates_per_second"]),
        "peak_cuda_bytes": int(receipt["peak_cuda_bytes"]),
        "gpu_name": str(receipt["gpu_name"]),
        "host": str(receipt["host"]),
        "platform": str(receipt.get("platform", "Linux")),
        "torch": str(receipt.get("torch_version", "not_recorded")),
        "cuda": str(receipt.get("cuda_runtime", "not_recorded")),
        "seed": int(receipt["seed"]),
        "release_commit": str(receipt["release_commit"]),
        "recipe": f"{contract.get('model')}; {contract.get('optimizer')}",
        "sampling": str(contract.get("sampling_difference")),
        "sampler_order_sha256": sampler_order_sha256,
        "batch_boundaries": str(contract["batch_boundaries"]),
        "checkpoint_resumable": False,
    }


def _r_preparation(path: Path) -> dict[str, Any]:
    value = _json(path)
    if (
        value.get("schema") != "phase_ttc_r_a5_linux_transfer_gate_v1"
        or value.get("status") != "COMPLETE"
    ):
        raise ValueError("R preparation receipt is not COMPLETE")
    measurements = value.get("transfer_measurements", {})
    components = {
        name: float(measurements[name])
        for name in (
            "dino_wall_seconds",
            "rgb_local_tar_wall_seconds",
            "rgb_upload_extract_wall_seconds",
        )
    }
    return {
        "receipt_sha256": _sha256(path),
        "measured_operation_seconds_sum": sum(components.values()),
        "components": components,
        "aggregation_limit": "operation sum is not critical-path wall time; operations overlapped",
    }


def _apply_r_host_provenance(
    epoch: dict[str, Any], standalone_path: Path, standalone_sha256: str
) -> None:
    standalone = _verify_receipt(standalone_path, standalone_sha256, "R standalone")
    if (
        standalone.get("schema") != "phase_ttc_r_a5_standalone_run_receipt_v1"
        or standalone.get("status") != "COMPLETE"
    ):
        raise ValueError("R standalone receipt is not COMPLETE")
    linked = [
        output
        for output in standalone.get("outputs", [])
        if isinstance(output, dict)
        and output.get("path") == "epoch/R_A5_INNER_EPOCH_RECEIPT.json"
        and output.get("sha256") == epoch["receipt_sha256"]
    ]
    if len(linked) != 1 or epoch["platform"] != "Linux":
        raise ValueError("R standalone receipt does not bind the Linux epoch receipt")
    epoch["host_receipt_label"] = epoch["host"]
    epoch["host"] = "runpod_linux_x86_64_redacted"
    epoch["platform"] = "Linux x86_64"
    epoch["host_provenance"] = {
        "status": "CORRECTED_STALE_INHERITED_LABEL",
        "standalone_receipt_sha256": standalone["_receipt_sha256"],
        "bound_epoch_receipt_sha256": epoch["receipt_sha256"],
        "basis": "sealed standalone Runpod return binds the epoch; epoch runtime records Linux",
    }


def _g_preparation(path: Path, expected_sha256: str) -> dict[str, Any]:
    if _sha256(path) != expected_sha256:
        raise ValueError("GARL cache manifest SHA-256 differs from epoch receipt")
    value = _json(path)
    if (
        value.get("artifact_type") != "phase_ttc_garl_p_visual_cache_v1"
        or value.get("status") != "COMPLETE"
        or int(value.get("rows", -1)) != EXPECTED_ROWS
        or int(value.get("sequences", -1)) != EXPECTED_SEQUENCES
        or value.get("sample_token_set_sha256") != EXPECTED_GARL_TOKEN_SET_SHA256
    ):
        raise ValueError("GARL preparation manifest differs from frozen P scope")
    shards = value.get("shards", [])
    if sum(int(item["rows"]) for item in shards) != EXPECTED_ROWS:
        raise ValueError("GARL preparation shard coverage differs")
    return {
        "manifest_sha256": expected_sha256,
        "materialized_bytes": int(value["total_bytes"]),
        "producer_wall_seconds_sum": sum(float(item["wall_seconds"]) for item in shards),
        "aggregation_limit": "producer-local operation sum is not critical-path wall time",
    }


def _marginal_budget(r_epoch: dict[str, Any]) -> dict[str, Any]:
    point = float(r_epoch["wall_seconds"])
    return {
        "basis": "R_A5_REAL_EPOCH",
        "same_recipe_population_gpu_point_seconds": point,
        "planning_range_seconds": [point * 0.8, point * 1.2],
        "updates": int(r_epoch["updates"]),
        "examples": int(r_epoch["population_size"]),
        "assumptions": [
            "same RTX 4090 class, recipe, batch size and frozen P population",
            "verified caches remain mounted, so no repeated materialization or transfer",
            "no concurrent GPU workload and no validation, selection or scoring",
        ],
        "excludes": [
            "Runpod account billing and idle/setup time",
            "additional seeds, folds, hyperparameter search and rotation",
        ],
        "usd_cost": None,
    }


def build_report(
    *,
    r_receipt_path: Path,
    r_receipt_sha256: str,
    r_preparation_path: Path,
    r_standalone_path: Path | None = None,
    r_standalone_sha256: str | None = None,
    g_receipt_path: Path | None = None,
    g_receipt_sha256: str | None = None,
    g_cache_manifest_path: Path | None = None,
) -> dict[str, Any]:
    """Build a provisional or final report from sealed real receipts only."""
    r_receipt = _verify_receipt(r_receipt_path, r_receipt_sha256, "R")
    r_epoch = _validate_r(r_receipt_path, r_receipt)
    if (r_standalone_path is None) != (r_standalone_sha256 is None):
        raise ValueError("R standalone receipt and seal must be supplied together")
    if r_standalone_path is not None and r_standalone_sha256 is not None:
        _apply_r_host_provenance(r_epoch, r_standalone_path, r_standalone_sha256)
    report: dict[str, Any] = {
        "schema": "phase_ttc_two_pilot_epoch_report_v1",
        "status": "WAITING_FOR_GARL_REAL_EPOCH",
        "comparison_table_published": False,
        "epochs": {"R_A5": r_epoch},
        "preparation": {"R_A5": _r_preparation(r_preparation_path)},
        "marginal_budget": _marginal_budget(r_epoch),
        "regeneration": {
            "module": "operational.outer_comparator_preflight.pilot_epoch_report",
            "provisional_required_flags": [
                "--r-receipt",
                "--r-receipt-sha256",
                "--r-preparation-receipt",
                "--r-standalone-receipt",
                "--r-standalone-receipt-sha256",
                "--output-json",
                "--output-md",
            ],
            "final_required_flags": [
                "--g-receipt",
                "--g-receipt-sha256",
                "--g-cache-manifest",
            ],
        },
        "scientific_limits": [
            "train-only cost measurement; no validation, outer inference, selection or accuracy",
            "objectives differ between consumers and are not compared numerically",
            "Runpod account billing is intentionally excluded",
        ],
    }
    if g_receipt_path is None:
        if g_receipt_sha256 is not None or g_cache_manifest_path is not None:
            raise ValueError("GARL receipt, seal and cache manifest must be supplied together")
        return report
    if g_receipt_sha256 is None or g_cache_manifest_path is None:
        raise ValueError("GARL receipt, seal and cache manifest must be supplied together")
    g_receipt = _verify_receipt(g_receipt_path, g_receipt_sha256, "GARL")
    g_epoch = _validate_g(g_receipt_path, g_receipt)
    if r_epoch["population_size"] != g_epoch["population_size"]:
        raise ValueError("frozen P population differs between real epochs")
    if r_epoch["sequence_count"] != g_epoch["sequence_count"]:
        raise ValueError("frozen P sequence population differs between real epochs")
    report["epochs"]["GARL"] = g_epoch
    report["preparation"]["GARL"] = _g_preparation(
        g_cache_manifest_path, str(g_receipt["cache_manifest_sha256"])
    )
    report["status"] = "COMPLETE_TWO_REAL_TRAIN_ONLY_EPOCHS"
    report["comparison_table_published"] = True
    report["scope_match"] = {
        "epochs": 1,
        "population_size": EXPECTED_ROWS,
        "role": EXPECTED_ROLE,
        "sequence_count": EXPECTED_SEQUENCES,
        "train_only": True,
    }
    report["recipe_differences"] = {
        "batch_size": {"R_A5": r_epoch["batch_size"], "GARL": g_epoch["batch_size"]},
        "updates": {"R_A5": r_epoch["updates"], "GARL": g_epoch["updates"]},
        "R_A5": {"recipe": r_epoch["recipe"], "sampling": r_epoch["sampling"]},
        "GARL": {"recipe": g_epoch["recipe"], "sampling": g_epoch["sampling"]},
    }
    report["runtime_comparison"] = {
        "same_gpu_name": r_epoch["gpu_name"] == g_epoch["gpu_name"],
        "hosts": {"R_A5": r_epoch["host"], "GARL": g_epoch["host"]},
        "platforms": {"R_A5": r_epoch["platform"], "GARL": g_epoch["platform"]},
        "torch": {"R_A5": r_epoch["torch"], "GARL": g_epoch["torch"]},
        "cuda": {"R_A5": r_epoch["cuda"], "GARL": g_epoch["cuda"]},
    }
    return report


def _markdown(report: dict[str, Any]) -> str:
    lines = ["# Train-only pilot epoch accounting", ""]
    if not report["comparison_table_published"]:
        r_epoch = report["epochs"]["R_A5"]
        marginal_seconds = report["marginal_budget"]["same_recipe_population_gpu_point_seconds"]
        lines.extend(
            [
                "Status: `WAITING_FOR_GARL_REAL_EPOCH`.",
                "",
                "The sealed R_A5 epoch is admitted, but no final comparison table is published.",
                f"R_A5 measured {r_epoch['wall_seconds']:.3f} s for "
                f"{r_epoch['population_size']:,} train-only P examples on {r_epoch['gpu_name']}.",
                f"Throughput: {r_epoch['examples_per_second']:.3f} examples/s; "
                f"Peak CUDA: {r_epoch['peak_cuda_bytes'] / 1024**3:.3f} GiB; "
                f"host: {r_epoch['host']} ({r_epoch['platform']}).",
                f"Recipe: {r_epoch['recipe']}; batch {r_epoch['batch_size']}; "
                f"{r_epoch['updates']} updates.",
                "Preparation has a measured operation sum of "
                f"{report['preparation']['R_A5']['measured_operation_seconds_sum']:.3f} s "
                f"versus the {r_epoch['wall_seconds']:.3f} s epoch; the preparation sum is "
                "not critical-path time because operations overlapped.",
                "No accuracy, validation or outer score was computed.",
                "",
                "## Marginal next adjustment budget",
                "",
                f"Point estimate: {marginal_seconds:.3f} GPU-s; planning range is ±20% "
                "under the stated cache/GPU assumptions. USD billing is excluded.",
                "",
                "Regenerate with `python -m "
                "operational.outer_comparator_preflight.pilot_epoch_report`; the GARL receipt, "
                "its SHA-256 and cache manifest are mandatory for the final table.",
                "",
            ]
        )
        return "\n".join(lines)
    lines.extend(
        [
            "Both sealed real epochs cover the same 53,890-row, 24-sequence P train role.",
            "The table is compute accounting only; objectives differ and no score was measured.",
            "",
            "| Consumer | Batch | Updates | Wall s | Examples/s | Peak CUDA GiB | GPU | Host |",
            "|---|---:|---:|---:|---:|---:|---|---|",
        ]
    )
    for key in ("R_A5", "GARL"):
        epoch = report["epochs"][key]
        lines.append(
            f"| {key} | {epoch['batch_size']} | {epoch['updates']} | "
            f"{epoch['wall_seconds']:.3f} | {epoch['examples_per_second']:.3f} | "
            f"{epoch['peak_cuda_bytes'] / 1024**3:.3f} | {epoch['gpu_name']} | {epoch['host']} |"
        )
    r_preparation = report["preparation"]["R_A5"]["measured_operation_seconds_sum"]
    g_preparation = report["preparation"]["GARL"]["producer_wall_seconds_sum"]
    lines.extend(
        [
            "",
            "| Consumer | Compute wall s | Preparation operation sum s |",
            "|---|---:|---:|",
            f"| R_A5 | {report['epochs']['R_A5']['wall_seconds']:.3f} | "
            f"{r_preparation:.3f} |",
            f"| GARL | {report['epochs']['GARL']['wall_seconds']:.3f} | "
            f"{g_preparation:.3f} |",
            "",
            "## Recipe and preparation limits",
            "",
            "R_A5 uses the frozen RGB A5/DINO-distillation recipe at batch 32; GARL uses "
            "upstream visual_lhr/Adam at batch 128 with shard-local seeded sampling. "
            "Preparation operation sums are reported separately and are not critical-path time.",
            f"GARL sampler: {report['epochs']['GARL']['sampling']}",
            f"Batch boundaries: {report['epochs']['GARL']['batch_boundaries']}.",
            "Sampler order SHA-256: "
            f"`{report['epochs']['GARL']['sampler_order_sha256']}`.",
            "R_A5 host provenance: the receipt's stale inherited host label is retained in "
            "JSON as `host_receipt_label`; the displayed Runpod Linux x86_64 host is bound "
            "by the sealed standalone return receipt.",
            "No accuracy, validation or outer score was computed.",
            "",
        ]
    )
    return "\n".join(lines)


def _write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--r-receipt", type=Path, required=True)
    parser.add_argument("--r-receipt-sha256", required=True)
    parser.add_argument("--r-preparation-receipt", type=Path, required=True)
    parser.add_argument("--r-standalone-receipt", type=Path)
    parser.add_argument("--r-standalone-receipt-sha256")
    parser.add_argument("--g-receipt", type=Path)
    parser.add_argument("--g-receipt-sha256")
    parser.add_argument("--g-cache-manifest", type=Path)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, required=True)
    args = parser.parse_args()
    report = build_report(
        r_receipt_path=args.r_receipt,
        r_receipt_sha256=args.r_receipt_sha256,
        r_preparation_path=args.r_preparation_receipt,
        r_standalone_path=args.r_standalone_receipt,
        r_standalone_sha256=args.r_standalone_receipt_sha256,
        g_receipt_path=args.g_receipt,
        g_receipt_sha256=args.g_receipt_sha256,
        g_cache_manifest_path=args.g_cache_manifest,
    )
    _write_atomic(args.output_json, json.dumps(report, indent=2, sort_keys=True) + "\n")
    _write_atomic(args.output_md, _markdown(report))
    print(json.dumps({"status": report["status"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
