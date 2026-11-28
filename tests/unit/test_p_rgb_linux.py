from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from operational.outer_comparator_preflight.p_rgb_linux import (
    _cache_relative,
    _run_r_a5,
    build_path_map_receipt,
    make_portable_p_source,
    project_query_gate,
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fixture(tmp_path: Path) -> tuple[Path, Path, Path]:
    source = tmp_path / "source"
    bundle = tmp_path / "bundle"
    metadata = bundle / "metadata"
    rgb_root = bundle / "prepared" / "P"
    dino_root = bundle / "dino" / "P"
    for path in (source, metadata, rgb_root, dino_root):
        path.mkdir(parents=True, exist_ok=True)

    rows = pd.DataFrame(
        [
            {
                "sample_token": f"token-{index}",
                "source_ordinal": ordinal,
                "producer_members": ["a", "b"],
                "target_ttc": 1.0 + index,
                "target_phase": 0.1,
                "mass": 1.0,
                "query_time_us": 100 + index,
                "rgb_anchor_us": 90 + index,
                "query_delay_us": 10,
                "ordinal": index,
                "group_id": "g",
                "track_id": f"track-{index}",
                "sequence_id": "sequence",
            }
            for index, ordinal in enumerate((4, 7))
        ]
    )
    rows_path = metadata / "P_ROWS.parquet"
    rows.to_parquet(rows_path, index=False)
    query_path = metadata / "QUERY_INDEX.parquet"
    pd.DataFrame(
        {"role": ["P", "H", "V"], "sequence_id": ["sequence", "held", "outer"]}
    ).to_parquet(query_path, index=False)

    (rgb_root / "T2").mkdir()
    rgb_path = rgb_root / "T2" / "rgb-000.npz"
    rgb = np.arange(2 * 2 * 3 * 2 * 2, dtype=np.uint8).reshape(2, 2, 3, 2, 2)
    np.savez_compressed(
        rgb_path,
        indices=np.asarray([0, 1]),
        tokens=np.asarray(["token-0", "token-1"]),
        rgb_uint8=rgb,
        frame_times_us=np.asarray([[1, 2], [3, 4]], dtype=np.int64),
        sensor_frame_times_us=np.asarray([[1, 2], [3, 4]], dtype=np.int64),
        annotation_frame_times_us=np.asarray([[1, 2], [3, 4]], dtype=np.int64),
        delta_t_s=np.asarray([[0.0, 0.1], [0.0, 0.1]], dtype=np.float32),
        frame_valid=np.ones((2, 2), dtype=np.bool_),
        foreground_mask=np.ones((2, 2, 2, 2), dtype=np.bool_),
        boxes_in_crop_xyxy=np.ones((2, 2, 4), dtype=np.float32),
        visible_heights_px=np.ones((2, 2), dtype=np.float32),
        log_visible_heights=np.zeros((2, 2), dtype=np.float32),
        roi_xyxy=np.ones((2, 4), dtype=np.int32),
        requested_roi_xyxy=np.ones((2, 4), dtype=np.float32),
    )
    dino_path = dino_root / "dino-000.npz"
    np.savez_compressed(
        dino_path,
        ordinals=np.arange(4, 8, dtype=np.int64),
        tokens=np.asarray([f"unused-{i}" for i in range(4, 8)]),
        rgb_sha256=np.asarray([f"rgb-{i}" for i in range(4, 8)]),
        relation_targets=np.arange(16, dtype=np.float16).reshape(4, 2, 2),
        relation_valid=np.ones((4, 2, 2), dtype=np.bool_),
    )
    with np.load(dino_path) as payload:
        tokens = payload["tokens"].copy()
        tokens[0], tokens[3] = "token-0", "token-1"
        arrays = {name: payload[name] for name in payload.files}
    arrays["tokens"] = tokens
    np.savez_compressed(dino_path, **arrays)

    p_manifest = metadata / "P_MANIFEST.json"
    p_manifest.write_text(
        json.dumps(
            {
                "schema": "fixture",
                "status": "COMPLETE",
                "role": "P",
                "population_size": 2,
                "rows_path": r"E:\\private\\P_ROWS.parquet",
                "rows_sha256": _sha(rows_path),
                "split_assignment_sha256": "split",
                "eap_root": r"E:\\private\\eap",
            }
        ),
        encoding="utf-8",
    )
    role_hash = _sha(p_manifest)
    cache_manifest = rgb_root / "CACHE_MANIFEST.json"
    cache_manifest.write_text(
        json.dumps(
            {
                "status": "COMPLETE",
                "decode_parity_verified": True,
                "role_manifest_sha256": role_hash,
                "population_size": 2,
                "shards": [
                    {
                        "path": r"E:\\private\\prepared\\P\\T2\\rgb-000.npz",
                        "sha256": _sha(rgb_path),
                        "bytes": rgb_path.stat().st_size,
                        "indices": [0, 1],
                        "tokens": ["token-0", "token-1"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (metadata / "P_RGB_CACHE_BINDING.json").write_text(
        json.dumps(
            {
                "schema": "rgb_port_cache_binding_v1",
                "status": "COMPLETE",
                "role_manifest_sha256": role_hash,
                "cache_manifest_path": r"E:\\private\\prepared\\CACHE_MANIFEST.json",
                "cache_manifest_sha256": _sha(cache_manifest),
                "equivalence": "exact",
            }
        ),
        encoding="utf-8",
    )
    (metadata / "P_DINO_MANIFEST.json").write_text(
        json.dumps(
            {
                "status": "COMPLETE",
                "role_manifest_sha256": role_hash,
                "input_storage": "raw_uint8_rgb_no_double_divide",
                "all_shards_sha256_verified": True,
                "ttc_targets_read_by_teacher": False,
                "teacher_weights_sha256": "weights",
                "frame_roi_alignment_sha256": "alignment",
                "shards": [
                    {
                        "path": r"C:\\Users\\private\\dino-000.npz",
                        "sha256": _sha(dino_path),
                        "start": 4,
                        "stop": 8,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    receipt = build_path_map_receipt(bundle)
    receipt_path = bundle / "PATH_MAP_RECEIPT.json"
    receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
    return bundle, receipt_path, dino_path


def test_receipt_is_public_and_selective_and_source_preserves_order(tmp_path: Path) -> None:
    bundle, receipt_path, _ = _fixture(tmp_path)
    text = receipt_path.read_text(encoding="utf-8")
    assert "E:\\" not in text
    assert "C:\\" not in text
    assert "private" not in text
    receipt = json.loads(text)
    assert set(receipt["mappings"]) == {
        "p_rows",
        "query_index",
        "rgb_cache_root",
        "dino_root",
    }
    assert receipt["selection"]["roles"] == ["P"]
    assert receipt["selection"]["dino_shard_count"] == 1

    source = make_portable_p_source(bundle, receipt_path)
    batch = source.batch([1, 0], "rgb")
    assert batch.sample_tokens == ["token-1", "token-0"]
    assert np.array_equal(batch.dinov3_relation_targets.numpy()[0], np.arange(12, 16).reshape(2, 2))
    assert np.array_equal(batch.dinov3_relation_targets.numpy()[1], np.arange(0, 4).reshape(2, 2))
    assert source.identity["portable_path_map"] == "p_rgb_linux_path_map_v1"
    assert "private" not in json.dumps(source.identity)


def test_full_verification_fails_closed_on_staged_shard_mutation(tmp_path: Path) -> None:
    bundle, _, dino_path = _fixture(tmp_path)
    dino_path.write_bytes(dino_path.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="DINO shard hash mismatch"):
        build_path_map_receipt(bundle)


def test_source_rejects_escape_and_receipt_tampering(tmp_path: Path) -> None:
    bundle, receipt_path, _ = _fixture(tmp_path)
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    receipt["mappings"]["p_rows"]["relative_path"] = "../P_ROWS.parquet"
    receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
    with pytest.raises(ValueError, match="relative path"):
        make_portable_p_source(bundle, receipt_path)


def test_run_r_a5_injects_portable_factory_without_editing_runner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle, receipt_path, _ = _fixture(tmp_path)
    from operational.outer_comparator_preflight import r_a5_inner_epoch as runner

    original = runner.make_bound_rgb_producer_source

    def fake_run_epoch(**kwargs: object) -> dict[str, object]:
        source = runner.make_bound_rgb_producer_source(kwargs["p_manifest"])
        return {"population_size": source.population_size, "query": str(kwargs["query_index_path"])}

    monkeypatch.setattr(runner, "run_epoch", fake_run_epoch)
    result = _run_r_a5(
        bundle_root=bundle,
        path_map_receipt=receipt_path,
        protocol=tmp_path / "protocol.json",
        recipe=tmp_path / "recipe.json",
        authority=tmp_path / "authority.json",
        parity_receipt=tmp_path / "parity.json",
        output_dir=tmp_path / "out",
        outer_fold=0,
        inner_validation_fold=1,
    )
    assert result["population_size"] == 2
    assert result["query"].endswith("QUERY_INDEX.parquet")
    assert runner.make_bound_rgb_producer_source is original


def test_query_gate_projection_drops_targets_and_duplicates(tmp_path: Path) -> None:
    source = tmp_path / "query.parquet"
    output = tmp_path / "gate.parquet"
    pd.DataFrame(
        {
            "role": ["P", "P", "H", "V"],
            "sequence_id": ["p", "p", "h", "v"],
            "target_ttc": [1.0, 2.0, 3.0, 4.0],
        }
    ).to_parquet(source, index=False)

    result = project_query_gate(source, output)

    gate = pd.read_parquet(output)
    assert list(gate.columns) == ["role", "sequence_id"]
    assert gate.to_dict(orient="records") == [
        {"role": "H", "sequence_id": "h"},
        {"role": "P", "sequence_id": "p"},
        {"role": "V", "sequence_id": "v"},
    ]
    assert result["row_count"] == 3
    assert "target" not in json.dumps(result)


def test_rgb_cache_paths_preserve_t2_t3_namespace_for_duplicate_basenames() -> None:
    assert _cache_relative(r"E:\prepared\P\T2\shard_00000.npz").as_posix() == (
        "T2/shard_00000.npz"
    )
    assert _cache_relative(r"E:\prepared\P\T3\shard_00000.npz").as_posix() == (
        "T3/shard_00000.npz"
    )
    with pytest.raises(ValueError, match="T2/T3"):
        _cache_relative(r"E:\prepared\P\other\shard_00000.npz")


def test_fast_receipt_admission_defers_bulk_shard_hash_to_first_use(tmp_path: Path) -> None:
    bundle, receipt_path, dino_path = _fixture(tmp_path)
    source = make_portable_p_source(bundle, receipt_path)
    dino_path.write_bytes(dino_path.read_bytes() + b"changed-after-admission")

    with pytest.raises(ValueError, match="hash mismatch"):
        source.batch([0], "rgb")
