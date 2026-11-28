from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

from operational.outer_comparator_preflight import garl_p_epoch

MODULE = "operational.outer_comparator_preflight.pilot_epoch_report"
TOKEN_SET_SHA256 = "c1f8cb1dd6328b94065dab202b324c9ffe5803ad0d33371806a8162dcdfdfeb5"


def test_garl_runner_records_redacted_host_identity() -> None:
    identity = garl_p_epoch._runtime_identity()
    assert identity["host"] == "runpod_host_redacted"
    assert identity["platform"]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, value: dict[str, object]) -> str:
    path.write_text(json.dumps(value), encoding="utf-8")
    return _sha256(path)


def _r_receipt(tmp_path: Path) -> tuple[Path, str]:
    checkpoint = tmp_path / "r.pt"
    checkpoint.write_bytes(b"r-checkpoint")
    receipt = tmp_path / "r.json"
    digest = _write_json(
        receipt,
        {
            "schema": "phase_ttc_r_a5_exact_inner_epoch_measurement_v1",
            "status": "COMPLETE_ONE_TRAIN_ONLY_EPOCH",
            "consumer": "R_A5_RGB",
            "epoch": 1,
            "examples": 53_890,
            "updates": 1_685,
            "wall_seconds": 500.0,
            "process_wall_seconds": 540.0,
            "examples_per_second": 107.78,
            "updates_per_second": 3.37,
            "peak_cuda_bytes": 1_263_208_448,
            "gpu_name": "NVIDIA GeForce RTX 4090",
            "runtime": {
                "host": "host_redacted",
                "platform": "Linux",
                "torch": "2.11.0+cu128",
                "cuda": "12.8",
            },
            "seed": 7,
            "checkpoint_sha256": _sha256(checkpoint),
            "checkpoint_resumable_by_producer_checkpoint": False,
            "train_role_opened": "P",
            "validation_role_opened": False,
            "outer_role_opened": False,
            "validation_or_outer_target_values_read": False,
            "precision_evaluated": False,
            "p_manifest_sha256": "6" * 64,
            "source_identity": {"population_size": 53_890, "role": "P"},
            "historical_step_parity": {"batch_size": 32},
            "recipe_sha256": "9" * 64,
            "repository_commit": "7" * 40,
        },
    )
    return receipt, digest


def _g_receipt(tmp_path: Path, *, rows: int = 53_890) -> tuple[Path, str, Path]:
    checkpoint = tmp_path / "g.pt"
    checkpoint.write_bytes(b"g-checkpoint")
    manifest = tmp_path / "g_manifest.json"
    _write_json(
        manifest,
        {
            "artifact_type": "phase_ttc_garl_p_visual_cache_v1",
            "status": "COMPLETE",
            "rows": 53_890,
            "sequences": 24,
            "sample_token_set_sha256": TOKEN_SET_SHA256,
            "total_bytes": 1_000,
            "shards": [
                {"rows": 30_000, "bytes": 600, "wall_seconds": 10.0},
                {"rows": 23_890, "bytes": 400, "wall_seconds": 8.0},
            ],
        },
    )
    receipt = tmp_path / "g.json"
    digest = _write_json(
        receipt,
        {
            "schema": "phase_ttc_garl_p_one_epoch_cost_v1",
            "status": "COMPLETE_ONE_P_ONLY_EPOCH",
            "release_commit": "256661242b8a7f5e56aa3c1c02348b30f6e89de6",
            "train_rows": rows,
            "train_sequences": 24,
            "updates": 422,
            "batch_size": 128,
            "seed": 7,
            "wall_seconds": 250.0,
            "rows_per_second": rows / 250.0,
            "updates_per_second": 422 / 250.0,
            "peak_cuda_bytes": 2_000_000_000,
            "gpu_name": "NVIDIA GeForce RTX 4090",
            "host": "host_redacted",
            "platform": "Linux",
            "python_version": "3.11.11",
            "torch_version": "2.11.0+cu128",
            "cuda_runtime": "12.8",
            "checkpoint_sha256": _sha256(checkpoint),
            "validation_source_opened": False,
            "h_v_targets_read": False,
            "precision_evaluated": False,
            "sample_token_set_sha256": TOKEN_SET_SHA256,
            "cache_manifest_sha256": _sha256(manifest),
            "sampler_order_sha256": "f" * 64,
            "update_contract": {
                "batch_boundaries": "4 updates: 2+2",
                "model": "upstream TTCNetwork",
                "optimizer": "upstream Adam",
                "sampling_difference": "shard-local seeded shuffle",
            },
        },
    )
    return receipt, digest, manifest


def _preparation(tmp_path: Path) -> Path:
    path = tmp_path / "prep.json"
    _write_json(
        path,
        {
            "schema": "phase_ttc_r_a5_linux_transfer_gate_v1",
            "status": "COMPLETE",
            "transfer_measurements": {
                "dino_wall_seconds": 352.0,
                "rgb_local_tar_wall_seconds": 70.0,
                "rgb_upload_extract_wall_seconds": 646.0,
            },
        },
    )
    return path


def _standalone(tmp_path: Path, epoch_sha256: str) -> tuple[Path, str]:
    path = tmp_path / "r_standalone.json"
    digest = _write_json(
        path,
        {
            "schema": "phase_ttc_r_a5_standalone_run_receipt_v1",
            "status": "COMPLETE",
            "outputs": [
                {
                    "path": "epoch/R_A5_INNER_EPOCH_RECEIPT.json",
                    "sha256": epoch_sha256,
                    "bytes": 100,
                }
            ],
        },
    )
    return path, digest


def _run(tmp_path: Path, *extra: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            "-m",
            MODULE,
            *extra,
            "--output-json",
            str(tmp_path / "out.json"),
            "--output-md",
            str(tmp_path / "out.md"),
        ],
        capture_output=True,
        text=True,
    )


def test_r_only_emits_provisional_report_without_final_table(tmp_path: Path) -> None:
    r_path, r_sha = _r_receipt(tmp_path)
    result = _run(
        tmp_path,
        "--r-receipt",
        str(r_path),
        "--r-receipt-sha256",
        r_sha,
        "--r-preparation-receipt",
        str(_preparation(tmp_path)),
    )
    assert result.returncode == 0, result.stderr
    output = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))
    report = (tmp_path / "out.md").read_text(encoding="utf-8")
    assert output["status"] == "WAITING_FOR_GARL_REAL_EPOCH"
    assert output["comparison_table_published"] is False
    assert output["epochs"]["R_A5"]["receipt_sha256"] == r_sha
    assert output["marginal_budget"]["basis"] == "R_A5_REAL_EPOCH"
    assert output["regeneration"]["module"] == MODULE
    assert "--g-receipt" in output["regeneration"]["final_required_flags"]
    assert "| Consumer |" not in report
    assert "107.780 examples/s" in report
    assert "Peak CUDA: 1.176 GiB" in report
    assert "host_redacted" in report


def test_rejects_tampered_r_receipt_seal(tmp_path: Path) -> None:
    r_path, _ = _r_receipt(tmp_path)
    result = _run(
        tmp_path,
        "--r-receipt",
        str(r_path),
        "--r-receipt-sha256",
        "0" * 64,
        "--r-preparation-receipt",
        str(_preparation(tmp_path)),
    )
    assert result.returncode != 0
    assert "R receipt SHA-256 differs" in result.stderr


def test_rejects_population_mismatch_before_final_table(tmp_path: Path) -> None:
    r_path, r_sha = _r_receipt(tmp_path)
    g_path, g_sha, g_manifest = _g_receipt(tmp_path, rows=53_889)
    result = _run(
        tmp_path,
        "--r-receipt",
        str(r_path),
        "--r-receipt-sha256",
        r_sha,
        "--r-preparation-receipt",
        str(_preparation(tmp_path)),
        "--g-receipt",
        str(g_path),
        "--g-receipt-sha256",
        g_sha,
        "--g-cache-manifest",
        str(g_manifest),
    )
    assert result.returncode != 0
    assert "frozen P population differs" in result.stderr
    assert not (tmp_path / "out.json").exists()


def test_two_real_epochs_emit_scoped_comparison_table(tmp_path: Path) -> None:
    r_path, r_sha = _r_receipt(tmp_path)
    standalone_path, standalone_sha = _standalone(tmp_path, r_sha)
    g_path, g_sha, g_manifest = _g_receipt(tmp_path)
    result = _run(
        tmp_path,
        "--r-receipt",
        str(r_path),
        "--r-receipt-sha256",
        r_sha,
        "--r-preparation-receipt",
        str(_preparation(tmp_path)),
        "--r-standalone-receipt",
        str(standalone_path),
        "--r-standalone-receipt-sha256",
        standalone_sha,
        "--g-receipt",
        str(g_path),
        "--g-receipt-sha256",
        g_sha,
        "--g-cache-manifest",
        str(g_manifest),
    )
    assert result.returncode == 0, result.stderr
    output = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))
    report = (tmp_path / "out.md").read_text(encoding="utf-8")
    assert output["status"] == "COMPLETE_TWO_REAL_TRAIN_ONLY_EPOCHS"
    assert output["comparison_table_published"] is True
    assert output["scope_match"] == {
        "epochs": 1,
        "population_size": 53_890,
        "role": "P",
        "sequence_count": 24,
        "train_only": True,
    }
    assert output["recipe_differences"]["batch_size"] == {"R_A5": 32, "GARL": 128}
    assert output["epochs"]["GARL"]["sampler_order_sha256"] == "f" * 64
    assert output["epochs"]["GARL"]["batch_boundaries"] == "4 updates: 2+2"
    assert output["runtime_comparison"]["same_gpu_name"] is True
    assert output["runtime_comparison"]["hosts"] == {
        "R_A5": "runpod_linux_x86_64_redacted",
        "GARL": "host_redacted",
    }
    assert output["epochs"]["R_A5"]["host_receipt_label"] == "host_redacted"
    assert (
        output["epochs"]["R_A5"]["host_provenance"]["standalone_receipt_sha256"]
        == standalone_sha
    )
    assert "stale inherited host label" in report
    assert "| Consumer |" in report
    assert "| R_A5 | 500.000 | 1068.000 |" in report
    assert "| GARL | 250.000 | 18.000 |" in report
    assert "Sampler order SHA-256: `" + "f" * 64 + "`" in report
    assert "accuracy" not in output
