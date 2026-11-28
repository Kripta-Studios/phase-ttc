"""CPU contract tests for the opt-in GARL CUDA Graph probe."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest
import torch

from operational.outer_comparator_preflight.garl_cuda_graph_probe import (
    compare_tensor_maps,
    load_verified_shard,
    validate_config_bytes,
    validate_probe_batch,
)
from operational.outer_comparator_preflight.garl_p_visual_cache import _canonical_sha256


def test_compare_tensor_maps_reports_key_mismatch_before_numeric_comparison() -> None:
    reference = {"weight": torch.tensor([1.0])}
    candidate = {"bias": torch.tensor([1.0])}

    result = compare_tensor_maps(reference, candidate, atol=0.0, rtol=0.0)

    assert result["passed"] is False
    assert result["missing"] == ["weight"]
    assert result["unexpected"] == ["bias"]
    assert result["compared_tensors"] == 0


def test_compare_tensor_maps_uses_explicit_tolerance_and_reports_worst_tensor() -> None:
    reference = {
        "exact": torch.tensor([2.0]),
        "near": torch.tensor([1.0, 2.0]),
    }
    candidate = {
        "exact": torch.tensor([2.0]),
        "near": torch.tensor([1.0002, 2.0]),
    }

    rejected = compare_tensor_maps(reference, candidate, atol=1.0e-5, rtol=0.0)
    admitted = compare_tensor_maps(reference, candidate, atol=3.0e-4, rtol=0.0)

    assert rejected["passed"] is False
    assert rejected["worst_tensor"] == "near"
    assert rejected["maximum_absolute"] == pytest.approx(2.0003319e-4)
    assert admitted["passed"] is True
    assert admitted["compared_tensors"] == 2


def test_validate_probe_batch_accepts_only_real_full_garl_signature() -> None:
    valid = {
        "rgb": torch.zeros(128, 2, 3, 128, 128),
        "ttc": torch.ones(128),
        "visible_height": torch.ones(128, 2),
    }
    validate_probe_batch(valid)

    invalid = {**valid, "rgb": torch.zeros(2, 2, 3, 128, 128)}
    with pytest.raises(ValueError, match="exactly B128"):
        validate_probe_batch(invalid)


def test_load_verified_shard_rejects_receipt_hash_mismatch(tmp_path) -> None:
    shard = tmp_path / "shard-00000.npz"
    tokens = np.asarray([f"token-{index}" for index in range(128)])
    np.savez(
        shard,
        rgb_f16=np.zeros((128, 2, 3, 128, 128), dtype=np.float16),
        ttc_s=np.ones(128, dtype=np.float32),
        visible_height=np.ones((128, 2), dtype=np.float32),
        delta_t_s=np.full(128, 0.1, dtype=np.float32),
        sequence_id=np.asarray(["sequence"] * 128),
        sample_token=tokens,
    )
    receipt = tmp_path / "shard-00000.json"
    receipt.write_text(
        json.dumps(
            {
                "status": "COMPLETE",
                "index": 0,
                "start": 0,
                "stop": 128,
                "rows": 128,
                "path": "train/shard-00000.npz",
                "bytes": shard.stat().st_size,
                "sha256": "0" * 64,
                "tokens_sha256": _canonical_sha256(tokens.tolist()),
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="receipt or bytes differ"):
        load_verified_shard(shard, receipt)

    document = json.loads(receipt.read_text(encoding="utf-8"))
    document["sha256"] = hashlib.sha256(shard.read_bytes()).hexdigest()
    receipt.write_text(json.dumps(document), encoding="utf-8")
    batch, verified = load_verified_shard(shard, receipt)
    assert batch["rgb"].shape == (128, 2, 3, 128, 128)
    assert verified["sha256"] == document["sha256"]


def test_validate_config_bytes_accepts_only_line_ending_equivalent_yaml() -> None:
    canonical = b"model:\r\n  pred_mode: height_ratio\r\n"
    expected = hashlib.sha256(canonical).hexdigest()

    receipt = validate_config_bytes(canonical.replace(b"\r\n", b"\n"), expected)
    lf_expected = hashlib.sha256(canonical.replace(b"\r\n", b"\n")).hexdigest()
    lf_receipt = validate_config_bytes(canonical, lf_expected)

    assert receipt["line_ending_normalized_match"] is True
    assert receipt["raw_match"] is False
    assert lf_receipt["line_ending_normalized_match"] is True
    with pytest.raises(ValueError, match="content differs"):
        validate_config_bytes(b"model:\n  pred_mode: baseline\n", expected)
