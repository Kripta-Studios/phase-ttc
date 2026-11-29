"""Build a small role/T-balanced dev32 panel from verified raw RGB caches."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def sha256(path: Path) -> str:
    """Return a streaming SHA-256 digest."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def token_digest(tokens: list[str]) -> str:
    """Bind an ordered token list without labels."""
    return hashlib.sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest()


def balanced_positions(groups: np.ndarray, times: np.ndarray, count: int) -> np.ndarray:
    """Allocate near-equal sequence quotas, then sample each timeline uniformly."""
    names = sorted(np.unique(groups).tolist())
    members = {name: np.flatnonzero(groups == name) for name in names}
    quotas = dict.fromkeys(names, 0)
    while sum(quotas.values()) < count:
        progressed = False
        for name in names:
            if quotas[name] < len(members[name]) and sum(quotas.values()) < count:
                quotas[name] += 1
                progressed = True
        if not progressed:
            raise ValueError("insufficient rows for requested balanced panel")
    chosen = []
    for name in names:
        ordered = members[name][np.argsort(times[members[name]], kind="stable")]
        quota = quotas[name]
        if quota:
            offsets = np.floor((np.arange(quota) + 0.5) * len(ordered) / quota).astype(int)
            chosen.extend(ordered[offsets].tolist())
    return np.asarray(sorted(chosen), dtype=np.int64)


def _root(name: str, manifest: Path, port: Path, refit: Path) -> Path:
    return {"new": manifest.parent, "original_port": port, "original_refit": refit}[name]


def build(args: argparse.Namespace) -> dict[str, Any]:
    manifest_hash = sha256(args.manifest)
    if manifest_hash != args.manifest_sha256.lower():
        raise ValueError("RGB manifest differs from pinned input")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if manifest.get("status") != "COMPLETE" or manifest.get("rows") != 69_448:
        raise ValueError("RGB cache manifest is incomplete")
    columns = [
        "sample_token",
        "sequence_id",
        "role",
        "producer_frame_count",
        "cutoff_us",
        "producer_available_us",
    ]
    frame = pd.read_parquet(args.query_index, columns=columns)
    allowed = {token for shard in manifest["shards"] for token in shard["tokens"]}
    frame = frame.loc[frame.sample_token.isin(allowed)].copy()
    if len(frame) != 69_448 or frame.sample_token.duplicated().any():
        raise ValueError("query index does not resolve exact dev32")
    if any(
        max(values) > cutoff
        for values, cutoff in zip(frame.producer_available_us, frame.cutoff_us, strict=True)
    ):
        raise ValueError("future RGB availability in panel source")
    frame = frame.loc[frame.producer_frame_count.isin([2, 3])].sort_values(
        ["role", "sequence_id", "cutoff_us", "sample_token"], kind="stable"
    )
    if args.token_source is not None:
        with np.load(args.token_source, allow_pickle=False) as archive:
            source_tokens = archive["sample_token"].astype(str)
        if len(source_tokens) != len(np.unique(source_tokens)):
            raise ValueError("token source is duplicated")
        by_token = frame.set_index("sample_token", drop=False)
        if not set(source_tokens) <= set(by_token.index):
            raise ValueError("token source is outside exact dev32")
        panel = by_token.loc[source_tokens].reset_index(drop=True)
    else:
        selected = []
        per_t = args.rows_per_role // 2
        if args.rows_per_role % 2 or per_t < args.minimum_t3_per_role:
            raise ValueError("rows-per-role must be even and satisfy the T3 minimum")
        for role in ("H", "P", "V"):
            for t_value in (2, 3):
                cell = frame.loc[(frame.role == role) & (frame.producer_frame_count == t_value)]
                positions = balanced_positions(
                    cell.sequence_id.to_numpy(str), cell.cutoff_us.to_numpy(np.int64), per_t
                )
                selected.append(cell.iloc[positions])
        panel = (
            pd.concat(selected)
            .sort_values(
                ["role", "producer_frame_count", "sequence_id", "cutoff_us"], kind="stable"
            )
            .reset_index(drop=True)
        )
    if len(panel) != 3 * args.rows_per_role or panel.sample_token.duplicated().any():
        raise ValueError("panel selection is incomplete or duplicated")

    lookup: dict[str, tuple[int, int]] = {}
    for shard_index, shard in enumerate(manifest["shards"]):
        for local, token in enumerate(shard["tokens"]):
            lookup[token] = shard_index, local
    output_index = {token: i for i, token in enumerate(panel.sample_token.astype(str))}
    producer_times = np.full((len(panel), 3), -1, dtype=np.int64)
    sensor_times = np.full((len(panel), 3), -1, dtype=np.int64)
    valid = np.zeros((len(panel), 3), dtype=bool)
    grouped: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for token, output in output_index.items():
        shard_index, local = lookup[token]
        grouped[shard_index].append((local, output))
    for shard_index, pairs in grouped.items():
        shard = manifest["shards"][shard_index]
        path = _root(shard["root"], args.manifest, args.port_root, args.refit_root) / shard["path"]
        if path.stat().st_size != shard["bytes"] or sha256(path) != shard["sha256"]:
            raise ValueError(f"cache shard verification failed: {path}")
        with np.load(path, allow_pickle=False) as archive:
            tokens = archive["tokens"].astype(str)
            shard_valid = archive["frame_valid"]
            shard_producer_times = archive["frame_times_us"]
            shard_sensor_times = archive["sensor_frame_times_us"]
            for local, output in pairs:
                token = str(panel.sample_token.iloc[output])
                if tokens[local] != token:
                    raise ValueError("cache token alignment differs")
                mask = np.asarray(shard_valid[local], dtype=bool)
                n = len(mask)
                producer_times[output, -n:] = shard_producer_times[local]
                sensor_times[output, -n:] = shard_sensor_times[local]
                valid[output, -n:] = mask
    if (valid.sum(1) < 2).any():
        raise ValueError("panel contains an observation with L <= 1")
    folds_path = args.fold_metadata
    with np.load(folds_path, allow_pickle=False) as archive:
        fold_lookup = dict(zip(archive["sample_token"].astype(str), archive["fold"], strict=True))
    folds = np.asarray([fold_lookup[token] for token in panel.sample_token], dtype=np.int64)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        sample_token=panel.sample_token.to_numpy(str),
        sequence_id=panel.sequence_id.to_numpy(str),
        role=panel.role.to_numpy(str),
        fold=folds,
        frame_count=panel.producer_frame_count.to_numpy(np.int8),
        cutoff_us=panel.cutoff_us.to_numpy(np.int64),
        producer_times_us=producer_times,
        sensor_times_us=sensor_times,
        frame_valid=valid,
    )
    counts = {
        role: {
            f"T{t_value}": int(
                ((panel.role == role) & (panel.producer_frame_count == t_value)).sum()
            )
            for t_value in (2, 3)
        }
        for role in ("H", "P", "V")
    }
    receipt = {
        "schema": "phase_ttc_dev32_outer_compact_panel_v1",
        "status": "COMPLETE",
        "scope": "non-official economical five-fold pilot only",
        "rows": len(panel),
        "roles": counts,
        "sequences": int(panel.sequence_id.nunique()),
        "fold_counts": {
            str(k): int(v) for k, v in zip(*np.unique(folds, return_counts=True), strict=True)
        },
        "minimum_valid_history": int(valid.sum(1).min()),
        "verified_cache_shards": len(grouped),
        "token_sha256_by_role": {
            role: token_digest(panel.loc[panel.role == role, "sample_token"].astype(str).tolist())
            for role in ("H", "P", "V")
        },
        "sources_sha256": {
            "manifest": manifest_hash,
            "query_index": sha256(args.query_index),
            "fold_metadata": sha256(folds_path),
            "token_source": sha256(args.token_source) if args.token_source is not None else None,
        },
        "panel_sha256": sha256(args.output),
        "labels_loaded": False,
        "test12_opened": False,
    }
    args.receipt.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--query-index", type=Path, required=True)
    parser.add_argument("--fold-metadata", type=Path, required=True)
    parser.add_argument("--port-root", type=Path, required=True)
    parser.add_argument("--refit-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--rows-per-role", type=int, default=256)
    parser.add_argument("--minimum-t3-per-role", type=int, default=128)
    parser.add_argument("--token-source", type=Path)
    args = parser.parse_args()
    print(json.dumps(build(args), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
