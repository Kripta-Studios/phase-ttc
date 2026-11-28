"""Fail-closed external path resolution for the frozen P RGB/DINO population.

The frozen Windows manifests are never rewritten.  A public receipt maps four
logical inputs to paths relative to a caller-supplied bundle root; shard paths
inside the manifests are resolved by basename only after their manifest and
content hashes have been admitted.
"""

from __future__ import annotations

import argparse
import bisect
import hashlib
import json
from collections import OrderedDict
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

import numpy as np
import pandas as pd

from e_jepa_ttc.rgb_port.data import PreparedRGBCache, RGBPortDataset, RGBProducerSource
from operational.outer_comparator_preflight.p_rgb_io import bind_exact_dino_p_reader

SCHEMA = "p_rgb_linux_path_map_v1"
MAPPING_IDS = frozenset({"p_rows", "query_index", "rgb_cache_root", "dino_root"})
FROZEN_FILES = {
    "p_manifest": "metadata/P_MANIFEST.json",
    "p_dino_manifest": "metadata/P_DINO_MANIFEST.json",
    "p_rgb_cache_binding": "metadata/P_RGB_CACHE_BINDING.json",
    "rgb_cache_manifest": "prepared/P/CACHE_MANIFEST.json",
}
DINO_FIELDS = frozenset(
    {"ordinals", "tokens", "rgb_sha256", "relation_targets", "relation_valid"}
)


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


def _safe_relative(value: object) -> Path:
    text = str(value)
    pure = PurePosixPath(text)
    if not text or pure.is_absolute() or ".." in pure.parts or "\\" in text:
        raise ValueError(f"path-map relative path is unsafe: {text!r}")
    return Path(*pure.parts)


def _resolve(root: Path, value: object) -> Path:
    relative = _safe_relative(value)
    resolved_root = root.resolve(strict=True)
    resolved = (resolved_root / relative).resolve(strict=True)
    if resolved != resolved_root and resolved_root not in resolved.parents:
        raise ValueError("path-map relative path escapes bundle root")
    return resolved


def _basename(value: object) -> str:
    text = str(value)
    windows_name = PureWindowsPath(text).name
    name = windows_name if windows_name != text or "\\" in text else Path(text).name
    if not name or name in {".", ".."}:
        raise ValueError("manifest shard path has no safe basename")
    return name


def _cache_relative(value: object) -> Path:
    """Preserve the frozen T2/T3 namespace; basenames are not globally unique."""
    path = PureWindowsPath(str(value))
    bucket = path.parent.name
    if bucket not in {"T2", "T3"} or not path.name:
        raise ValueError("RGB cache shard path must end in T2/T3 plus a basename")
    return Path(bucket, path.name)


def _tree_digest(entries: list[tuple[str, str, int]]) -> str:
    digest = hashlib.sha256()
    for name, sha256, size in sorted(entries):
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(sha256.encode("ascii"))
        digest.update(b"\0")
        digest.update(str(size).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def _selected_dino_shards(
    rows: list[dict[str, Any]], shards: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    ordinals = sorted({int(row["source_ordinal"]) for row in rows})
    selected: list[dict[str, Any]] = []
    for shard in shards:
        start, stop = int(shard["start"]), int(shard["stop"])
        position = bisect.bisect_left(ordinals, start)
        if position < len(ordinals) and ordinals[position] < stop:
            selected.append(shard)
    return selected


def _file_entry(path: Path, relative_path: str) -> dict[str, Any]:
    return {
        "relative_path": relative_path,
        "sha256": _sha256(path),
        "size_bytes": path.stat().st_size,
    }


def project_query_gate(source: str | Path, output: str | Path) -> dict[str, Any]:
    """Write the minimal role/sequence projection; never carry query targets."""
    source_path = Path(source).resolve(strict=True)
    output_path = Path(output)
    frame = pd.read_parquet(source_path, columns=["role", "sequence_id"])
    frame = frame.astype({"role": str, "sequence_id": str})
    if set(frame["role"]) != {"P", "H", "V"}:
        raise ValueError("query index does not contain exactly P/H/V roles")
    gate = frame.drop_duplicates().sort_values(["role", "sequence_id"]).reset_index(drop=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    gate.to_parquet(output_path, index=False)
    return {
        "schema": "p_rgb_role_gate_projection_v1",
        "status": "COMPLETE",
        "columns": ["role", "sequence_id"],
        "row_count": len(gate),
        "sha256": _sha256(output_path),
        "size_bytes": output_path.stat().st_size,
    }


def _audit_dino_schema(path: Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as payload:
        fields = frozenset(payload.files)
    if fields != DINO_FIELDS:
        raise ValueError("DINO shard fields differ from the label-free admitted schema")
    return {
        "shards_inspected": 1,
        "fields": sorted(fields),
        "supervised_ttc_or_phase_fields_present": False,
    }


def build_path_map_receipt(
    bundle_root: str | Path, *, verify_shard_content: bool = True
) -> dict[str, Any]:
    """Validate a staged P-only bundle and return a path-private public receipt."""
    root = Path(bundle_root).resolve(strict=True)
    frozen_paths = {name: root / relative for name, relative in FROZEN_FILES.items()}
    for path in frozen_paths.values():
        path.resolve(strict=True)
    p_manifest = _json(frozen_paths["p_manifest"])
    if p_manifest.get("status") != "COMPLETE" or p_manifest.get("role") != "P":
        raise ValueError("P manifest is not COMPLETE P")
    role_hash = _sha256(frozen_paths["p_manifest"])

    p_rows = root / "metadata" / "P_ROWS.parquet"
    query_index = root / "metadata" / "QUERY_INDEX.parquet"
    if _sha256(p_rows) != p_manifest.get("rows_sha256"):
        raise ValueError("P rows hash mismatch")
    rows = pd.read_parquet(p_rows).to_dict(orient="records")
    if len(rows) != int(p_manifest["population_size"]):
        raise ValueError("P rows population mismatch")
    gate = pd.read_parquet(query_index)
    if (
        list(gate.columns) != ["role", "sequence_id"]
        or set(gate["role"].astype(str)) != {"P", "H", "V"}
        or gate.duplicated().any()
    ):
        raise ValueError("QUERY_INDEX must be the unique role/sequence projection only")

    binding = _json(frozen_paths["p_rgb_cache_binding"])
    cache_manifest = _json(frozen_paths["rgb_cache_manifest"])
    if (
        binding.get("status") != "COMPLETE"
        or binding.get("role_manifest_sha256") != role_hash
        or binding.get("cache_manifest_sha256") != _sha256(frozen_paths["rgb_cache_manifest"])
    ):
        raise ValueError("prepared RGB binding is not admitted for this P manifest")
    if (
        cache_manifest.get("status") != "COMPLETE"
        or not cache_manifest.get("decode_parity_verified")
        or cache_manifest.get("role_manifest_sha256") != role_hash
    ):
        raise ValueError("prepared RGB cache is not parity-admitted")

    dino_manifest = _json(frozen_paths["p_dino_manifest"])
    if (
        dino_manifest.get("status") != "COMPLETE"
        or dino_manifest.get("role_manifest_sha256") != role_hash
        or dino_manifest.get("input_storage") != "raw_uint8_rgb_no_double_divide"
        or not dino_manifest.get("all_shards_sha256_verified")
        or dino_manifest.get("ttc_targets_read_by_teacher") is not False
    ):
        raise ValueError("DINO manifest is not admitted for this P manifest")

    rgb_root = root / "prepared" / "P"
    rgb_entries: list[tuple[str, str, int]] = []
    seen_rgb: set[str] = set()
    for shard in cache_manifest["shards"]:
        relative = _cache_relative(shard["path"])
        key = relative.as_posix()
        if key in seen_rgb:
            raise ValueError("duplicate RGB shard relative path")
        seen_rgb.add(key)
        path = (rgb_root / relative).resolve(strict=True)
        expected_size = int(shard.get("bytes", path.stat().st_size))
        if path.stat().st_size != expected_size or (
            verify_shard_content and _sha256(path) != shard["sha256"]
        ):
            raise ValueError(f"RGB shard hash or size mismatch: {key}")
        rgb_entries.append((key, str(shard["sha256"]), expected_size))

    dino_root = root / "dino" / "P"
    selected = _selected_dino_shards(rows, list(dino_manifest["shards"]))
    dino_entries: list[tuple[str, str, int]] = []
    seen_dino: set[str] = set()
    for shard in selected:
        name = _basename(shard["path"])
        if name in seen_dino:
            raise ValueError("duplicate DINO shard basename")
        seen_dino.add(name)
        path = (dino_root / name).resolve(strict=True)
        size = path.stat().st_size
        if verify_shard_content and _sha256(path) != shard["sha256"]:
            raise ValueError(f"DINO shard hash mismatch: {name}")
        dino_entries.append((name, str(shard["sha256"]), size))
    if not dino_entries:
        raise ValueError("P selection produced no DINO shards")
    dino_schema_audit = _audit_dino_schema(dino_root / dino_entries[0][0])

    frozen = {
        name: _file_entry(path, FROZEN_FILES[name]) for name, path in frozen_paths.items()
    }
    return {
        "schema": SCHEMA,
        "status": "COMPLETE",
        "role": "P",
        "mappings": {
            "p_rows": _file_entry(p_rows, "metadata/P_ROWS.parquet"),
            "query_index": _file_entry(query_index, "metadata/QUERY_INDEX.parquet"),
            "rgb_cache_root": {
                "relative_path": "prepared/P",
                "tree_sha256": _tree_digest(rgb_entries),
                "size_bytes": sum(item[2] for item in rgb_entries),
                "file_count": len(rgb_entries),
            },
            "dino_root": {
                "relative_path": "dino/P",
                "tree_sha256": _tree_digest(dino_entries),
                "size_bytes": sum(item[2] for item in dino_entries),
                "file_count": len(dino_entries),
            },
        },
        "frozen": frozen,
        "selection": {
            "roles": ["P"],
            "population_size": len(rows),
            "rgb_shard_count": len(rgb_entries),
            "dino_shard_count": len(dino_entries),
            "exterior_targets_included": False,
            "credentials_included": False,
            "query_gate_columns": ["role", "sequence_id"],
            "dino_schema_audit": dino_schema_audit,
        },
        "total_staged_bytes": sum(
            entry["size_bytes"] for entry in frozen.values()
        )
        + p_rows.stat().st_size
        + query_index.stat().st_size
        + sum(item[2] for item in rgb_entries)
        + sum(item[2] for item in dino_entries),
    }


def _load_and_validate_receipt(root: Path, receipt_path: Path) -> dict[str, Any]:
    receipt = _json(receipt_path)
    if (
        receipt.get("schema") != SCHEMA
        or receipt.get("status") != "COMPLETE"
        or receipt.get("role") != "P"
        or set(receipt.get("mappings", {})) != MAPPING_IDS
    ):
        raise ValueError("path-map receipt schema, status, role or mapping IDs differ")
    selection = receipt.get("selection", {})
    if (
        selection.get("roles") != ["P"]
        or selection.get("exterior_targets_included") is not False
        or selection.get("credentials_included") is not False
    ):
        raise ValueError("path-map receipt is not P-only and public")
    for entry in receipt["mappings"].values():
        _safe_relative(entry["relative_path"])
    for entry in receipt.get("frozen", {}).values():
        _safe_relative(entry["relative_path"])
    expected = build_path_map_receipt(root, verify_shard_content=False)
    if receipt != expected:
        raise ValueError("path-map receipt differs from the verified staged bundle")
    return receipt


def make_portable_p_source(
    bundle_root: str | Path,
    path_map_receipt: str | Path,
    *,
    dino_cache_bytes: int = 64 * 1024**2,
) -> RGBProducerSource:
    """Return a production-compatible P source without mutating frozen manifests."""
    root = Path(bundle_root).resolve(strict=True)
    receipt_path = Path(path_map_receipt).resolve(strict=True)
    receipt = _load_and_validate_receipt(root, receipt_path)
    mappings = receipt["mappings"]
    p_manifest_path = root / FROZEN_FILES["p_manifest"]
    dino_manifest_path = root / FROZEN_FILES["p_dino_manifest"]
    binding_path = root / FROZEN_FILES["p_rgb_cache_binding"]
    cache_manifest_path = root / FROZEN_FILES["rgb_cache_manifest"]
    p_manifest = _json(p_manifest_path)
    dino_manifest = _json(dino_manifest_path)
    binding = _json(binding_path)
    cache_manifest = _json(cache_manifest_path)
    rows_path = _resolve(root, mappings["p_rows"]["relative_path"])
    rows = pd.read_parquet(rows_path).to_dict(orient="records")

    rgb_root = _resolve(root, mappings["rgb_cache_root"]["relative_path"])
    cache = PreparedRGBCache.__new__(PreparedRGBCache)
    cache.manifest_path = cache_manifest_path
    cache.binding_path = binding_path
    cache.binding_sha256 = _sha256(binding_path)
    cache.equivalence = str(binding.get("equivalence"))
    cache.manifest_sha256 = _sha256(cache_manifest_path)
    cache._lookup = {}
    for original in cache_manifest["shards"]:
        shard = {**original, "path": str(rgb_root / _cache_relative(original["path"]))}
        for local, index in enumerate(map(int, shard["indices"])):
            if index in cache._lookup:
                raise ValueError("RGB prepared cache contains duplicate dataset indices")
            cache._lookup[index] = (shard, local)
    if len(cache._lookup) != int(cache_manifest["population_size"]):
        raise ValueError("RGB prepared cache population is incomplete")
    cache._loaded = OrderedDict()
    cache._loaded_bytes = 0
    cache._max_loaded_bytes = 256 * 1024 * 1024

    dataset = RGBPortDataset.__new__(RGBPortDataset)
    dataset.manifest_path = p_manifest_path
    dataset.role = "P"
    dataset.eap_root = root
    dataset.rows_path = rows_path
    dataset.rows = rows
    dataset.reader = None
    dataset.frame_counts = np.asarray(
        [len(row["producer_members"]) for row in rows], dtype=np.int64
    )
    dataset.prepared_cache = cache

    dino_root = _resolve(root, mappings["dino_root"]["relative_path"])
    selected = _selected_dino_shards(rows, list(dino_manifest["shards"]))
    resolved_dino = [
        {**shard, "path": str(dino_root / _basename(shard["path"]))} for shard in selected
    ]
    source = RGBProducerSource.__new__(RGBProducerSource)
    source.dataset = dataset
    source.population_size = len(dataset)
    source.frame_counts = dataset.frame_counts
    source._dino_values = None
    source._dino_valid = None
    source._dino_shards = resolved_dino
    source._dino_cache = OrderedDict()
    source.identity = {
        "schema": "rgb_port_producer_source_v1",
        "role": "P",
        "role_manifest_sha256": _sha256(p_manifest_path),
        "rows_sha256": p_manifest["rows_sha256"],
        "split_assignment_sha256": p_manifest["split_assignment_sha256"],
        "population_size": len(rows),
        "dino_manifest_sha256": _sha256(dino_manifest_path),
        "dino_input_storage": "raw_uint8_rgb_no_double_divide",
        "dino_teacher_weights_sha256": dino_manifest.get("teacher_weights_sha256"),
        "dino_frame_roi_alignment_sha256": dino_manifest.get(
            "frame_roi_alignment_sha256"
        ),
        "prepared_cache_mode": "validated_lossless_shards",
        "prepared_cache_binding_sha256": _sha256(binding_path),
        "prepared_cache_manifest_sha256": _sha256(cache_manifest_path),
        "prepared_cache_equivalence": binding.get("equivalence"),
        "portable_path_map": SCHEMA,
        "portable_path_map_sha256": _sha256(receipt_path),
        "target_anchor": "query_time_us",
        "rgb_anchor_and_query_delay_explicit": True,
    }
    bind_exact_dino_p_reader(source, max_cache_bytes=dino_cache_bytes)
    return source


def _run_r_a5(
    *,
    bundle_root: Path,
    path_map_receipt: Path,
    protocol: Path,
    recipe: Path,
    authority: Path,
    parity_receipt: Path,
    output_dir: Path,
    outer_fold: int,
    inner_validation_fold: int,
) -> dict[str, Any]:
    """Run the sealed epoch runner with one process-local portable source factory."""
    from operational.outer_comparator_preflight import r_a5_inner_epoch as runner

    root = bundle_root.resolve(strict=True)
    p_manifest = (root / FROZEN_FILES["p_manifest"]).resolve(strict=True)
    query_index = (root / "metadata" / "QUERY_INDEX.parquet").resolve(strict=True)
    source = make_portable_p_source(root, path_map_receipt)
    original_factory = runner.make_bound_rgb_producer_source

    def portable_factory(requested_manifest: str | Path) -> RGBProducerSource:
        if Path(requested_manifest).resolve(strict=True) != p_manifest:
            raise ValueError("R_A5 requested a P manifest outside the admitted bundle")
        return source

    runner.make_bound_rgb_producer_source = portable_factory
    try:
        return runner.run_epoch(
            p_manifest=p_manifest,
            query_index_path=query_index,
            protocol_path=protocol,
            recipe_path=recipe,
            authority_path=authority,
            parity_receipt_path=parity_receipt,
            output_dir=output_dir,
            outer_fold=outer_fold,
            inner_validation_fold=inner_validation_fold,
        )
    finally:
        runner.make_bound_rgb_producer_source = original_factory


def _main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    verify = commands.add_parser(
        "verify", help="verify a staged P-only bundle and emit its public receipt"
    )
    verify.add_argument("--bundle-root", type=Path, required=True)
    verify.add_argument("--output", type=Path)
    project = commands.add_parser(
        "project-query-gate", help="write only unique role/sequence IDs from QUERY_INDEX"
    )
    project.add_argument("--query-index", type=Path, required=True)
    project.add_argument("--output", type=Path, required=True)
    run = commands.add_parser(
        "run-r-a5", help="run the sealed one-epoch R_A5 runner with portable P inputs"
    )
    run.add_argument("--bundle-root", type=Path, required=True)
    run.add_argument("--path-map-receipt", type=Path, required=True)
    run.add_argument("--protocol", type=Path, required=True)
    run.add_argument("--recipe", type=Path, required=True)
    run.add_argument("--authority", type=Path, required=True)
    run.add_argument("--parity-receipt", type=Path, required=True)
    run.add_argument("--output-dir", type=Path, required=True)
    run.add_argument("--outer-fold", type=int, default=0)
    run.add_argument("--inner-validation-fold", type=int, default=1)
    args = parser.parse_args()
    if args.command == "verify":
        receipt = build_path_map_receipt(args.bundle_root)
        payload = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
        if args.output is None:
            print(payload, end="")
        else:
            args.output.write_text(payload, encoding="utf-8")
    elif args.command == "project-query-gate":
        print(
            json.dumps(
                project_query_gate(args.query_index, args.output), indent=2, sort_keys=True
            )
        )
    else:
        result = _run_r_a5(
            bundle_root=args.bundle_root,
            path_map_receipt=args.path_map_receipt,
            protocol=args.protocol,
            recipe=args.recipe,
            authority=args.authority,
            parity_receipt=args.parity_receipt,
            output_dir=args.output_dir,
            outer_fold=args.outer_fold,
            inner_validation_fold=args.inner_validation_fold,
        )
        print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())


__all__ = ["build_path_map_receipt", "make_portable_p_source", "project_query_gate"]
