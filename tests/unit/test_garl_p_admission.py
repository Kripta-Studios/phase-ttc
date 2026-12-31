from __future__ import annotations

import json
from hashlib import sha256

import numpy as np
import pandas as pd
import pytest
import torch

from operational.outer_comparator_preflight import garl_p_epoch
from operational.outer_comparator_preflight.garl_p_admission import (
    audit_p_contract,
    official_visual_square,
    storage_estimates,
)
from operational.outer_comparator_preflight.garl_p_epoch import (
    ShardBatchSampler,
    VisualPCache,
    sampler_order_sha256,
    state_dict_sha256,
    validate_release_config,
)
from operational.outer_comparator_preflight.garl_p_real_probe import compare_arrays
from operational.outer_comparator_preflight.garl_p_visual_cache import load_exact_p_rows


def _rows() -> pd.DataFrame:
    return pd.DataFrame.from_records(
        [
            {
                "sample_token": "a_1",
                "sequence_id": "a",
                "role": "P",
                "rgb_available": True,
                "producer_frame_count": 2,
                "producer_sensor_times_us": [100_000, 200_000],
                "producer_boxes_xyxy": [[0, 0, 10, 8], [1, 0, 11, 8]],
                "roi_xyxy": [-2.5, -3.5, 12.5, 11.5],
            },
            {
                "sample_token": "b_2",
                "sequence_id": "b",
                "role": "P",
                "rgb_available": True,
                "producer_frame_count": 3,
                "producer_sensor_times_us": [0, 100_000, 200_000],
                "producer_boxes_xyxy": [[0, 0, 9, 8], [0, 0, 10, 8], [1, 0, 11, 8]],
                "roi_xyxy": [1, -1, 11, 9],
            },
        ]
    )


def test_official_visual_square_uses_last_endpoint_and_shared_max_edge() -> None:
    assert official_visual_square([[0, 0, 8, 12], [10, 10, 20, 18]]) == (9, 8, 21, 20)


def test_contract_reports_identity_temporal_and_crop_parity_without_labels() -> None:
    rows = _rows()
    manifest = {
        "status": "COMPLETE",
        "role": "P",
        "population_size": 2,
        "group_count": 2,
        "group_ids": ["a", "b"],
    }
    cache = {
        "status": "COMPLETE",
        "population_size": 2,
        "cache_fields": ["rgb_uint8", "visible_heights_px"],
        "stored_pixels": "uint8_RGB",
        "shards": [
            {"T": 2, "indices": [0], "tokens": ["a_1"]},
            {"T": 3, "indices": [1], "tokens": ["b_2"]},
        ],
    }

    result = audit_p_contract(rows, manifest, cache, expected_rows=2, expected_sequences=2)

    assert result["sample_identity"] == {
        "rows": 2,
        "unique_tokens": 2,
        "sequences": 2,
        "exact_manifest_match": True,
        "exact_cache_token_match": True,
    }
    assert result["temporal"] == {
        "t2_rows": 1,
        "t3_rows": 1,
        "last_pair_within_100ms_tolerance_rows": 2,
        "exact_last_pair_cadence": True,
    }
    assert result["crop"]["official_square_equal_rows"] == 1
    assert result["crop"]["prepared_cache_reusable"] is False
    assert result["admission"] == "PREPARED_P_CACHE_REJECTED"
    assert "target_ttc" not in json.dumps(result)


def test_contract_rejects_missing_or_duplicate_p_rows() -> None:
    rows = _rows()
    rows.loc[1, "sample_token"] = "a_1"
    with pytest.raises(ValueError, match="unique"):
        audit_p_contract(
            rows,
            {
                "status": "COMPLETE",
                "role": "P",
                "population_size": 2,
                "group_count": 2,
                "group_ids": ["a", "b"],
            },
            {
                "status": "COMPLETE",
                "population_size": 2,
                "shards": [],
            },
            expected_rows=2,
            expected_sequences=2,
        )


def test_storage_estimates_are_exact_for_visual_pairs() -> None:
    result = storage_estimates(53_890, shard_rows=256)
    assert result["rgb_uint8_full_bytes"] == 5_297_602_560
    assert result["rgb_float16_full_bytes"] == 10_595_205_120
    assert result["rgb_float16_rotating_shard_bytes"] == 50_331_648
    assert result["official_batch_size"] == 128
    assert result["optimizer_updates_per_epoch"] == 422


def test_real_probe_comparison_hashes_arrays_and_rejects_pixel_substitution() -> None:
    official = np.zeros((2, 3, 128, 128), dtype=np.float32)
    prepared = official.copy()
    prepared[0, 0, 0, 0] = 1.0

    result = compare_arrays(official, prepared)

    assert result["allclose"] is False
    assert result["maximum_absolute_difference"] == 1.0
    assert result["official_tensor_sha256"] != result["prepared_tensor_sha256"]


def test_visual_cache_filters_p_before_exposing_supervision(tmp_path) -> None:
    root = tmp_path / "garl"
    (root / "data").mkdir(parents=True)
    (root / "annotations").mkdir()
    keys = {
        "track_id": ["t", "u"],
        "public_track_id": ["pt", "pu"],
        "timestamp_us": [200_000, 300_000],
    }
    data = pd.DataFrame(
        {
            "sequence_id": ["p", "h"],
            "sample_token": ["p_1", "h_1"],
            **keys,
            "boxes_xyxy": [[[0, 0, 10, 10]] * 2] * 2,
            "frame_timestamps_us": [[100_000, 200_000]] * 2,
            "rgb_shard_paths": [["a", "b"]] * 2,
            "rgb_member_paths": [["x", "y"]] * 2,
        }
    )
    annotations = pd.DataFrame(
        {
            "sequence_id": ["p", "h"],
            "sample_token": ["p_1", "h_1"],
            **keys,
            "frame_ttc": [[2.0, 1.0], [999.0, 999.0]],
            "box3d_h": [1.5, 999.0],
            "box3d_Fcam": [[[[0, 0, 5]]] * 2, [[[0, 0, 999]]] * 2],
        }
    )
    data.to_parquet(root / "data/train.parquet", index=False)
    annotations.to_parquet(root / "annotations/train.parquet", index=False)

    selected = load_exact_p_rows(root, ["p"], expected_rows=1)

    assert selected["sample_token"].tolist() == ["p_1"]
    assert selected["box3d_h"].tolist() == [1.5]


def test_epoch_dataset_keeps_batches_shard_local(tmp_path) -> None:
    shards = []
    for shard_index, count in enumerate((3, 2)):
        path = tmp_path / f"shard-{shard_index}.npz"
        np.savez(
            path,
            rgb_f16=np.zeros((count, 2, 3, 128, 128), dtype=np.float16),
            ttc_s=np.ones(count, dtype=np.float32),
            visible_height=np.ones((count, 2), dtype=np.float32),
            delta_t_s=np.full(count, 0.1, dtype=np.float32),
            sequence_id=np.asarray(["p"] * count),
            sample_token=np.asarray([f"p_{shard_index}_{i}" for i in range(count)]),
        )
        shards.append({"path": path.name, "rows": count})
    dataset = VisualPCache(tmp_path / "manifest.json", {"shards": shards})
    sampler = ShardBatchSampler(dataset, batch_size=2, seed=7)

    batches = list(sampler)

    assert len(batches) == 3
    assert all(len({dataset.shard_index(index) for index in batch}) == 1 for batch in batches)
    assert dataset[batches[0][0]]["rgb"].shape == (2, 3, 128, 128)


def test_release_config_accepts_only_official_lf_or_crlf(tmp_path, monkeypatch) -> None:
    # Synthetic bytes: the third-party config is not redistributed with this repository.
    canonical = b"model: visual_lhr\nseed: 7\n"
    monkeypatch.setattr(garl_p_epoch, "EXPECTED_CONFIG_SHA256", sha256(canonical).hexdigest())
    lf = tmp_path / "lf.yaml"
    crlf = tmp_path / "crlf.yaml"
    lf.write_bytes(canonical)
    crlf.write_bytes(canonical.replace(b"\n", b"\r\n"))
    assert validate_release_config(lf)["checkout_newlines"] == "LF"
    assert validate_release_config(crlf)["checkout_newlines"] == "CRLF"
    lf.write_bytes(canonical + b"# mutation\n")
    with pytest.raises(ValueError, match="official visual_lhr config differs"):
        validate_release_config(lf)


def test_epoch_receipt_hashes_sampler_boundaries_and_model_state() -> None:
    first = sampler_order_sha256([[0, 1], [2]])
    assert first == sampler_order_sha256([[0, 1], [2]])
    assert first != sampler_order_sha256([[0], [1, 2]])
    state = {"weight": torch.tensor([1.0, 2.0])}
    initial = state_dict_sha256(state)
    state["weight"][0] = 3.0
    assert initial != state_dict_sha256(state)
