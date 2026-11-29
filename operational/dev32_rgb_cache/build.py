"""Complete the label-free dev32 RGB input cache from pinned P shards and eAP frames."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd

from e_jepa_ttc.rgb_port.data import TarFrameReader, decode_query
from operational.rgb_port.cache_prepare import CACHE_FIELDS
from operational.rgb_port.prepare import atomic_json, file_sha256

ROOT = Path(__file__).resolve().parents[2]
PARTITION = ROOT / "docs/sota_20261121/detector/PARTITION.json"
COLUMNS = [
    "sample_token",
    "sequence_id",
    "role",
    "producer_shards",
    "producer_members",
    "producer_times_us",
    "producer_sensor_times_us",
    "producer_boxes_xyxy",
    "producer_available_us",
    "cutoff_us",
    "roi_xyxy",
    "producer_frame_count",
]


def materialize_sequence(job: tuple) -> list[dict]:
    seq, records, eap, dest, binding = job
    reader = TarFrameReader(eap, max_frame_cache_bytes=96 * 1024**2)
    result = []
    try:
        for t in (2, 3):
            rows = [r for r in records if r["producer_frame_count"] == t]
            for start in range(0, len(rows), 32):
                chunk = rows[start : start + 32]
                tokens = [r["sample_token"] for r in chunk]
                path = dest / seq / f"T{t}" / f"{start:05d}.npz"
                receipt = path.with_suffix(".json")
                if receipt.exists():
                    info = json.loads(receipt.read_text())
                    if (
                        info["binding"] != binding
                        or info["tokens"] != tokens
                        or file_sha256(path) != info["sha256"]
                    ):
                        raise ValueError(f"mismatched existing cache {path}")
                else:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    data = [decode_query(r, eap_root=eap, reader=reader) for r in chunk]
                    temp = path.with_suffix(".tmp.npz")
                    np.savez(
                        temp,
                        tokens=np.asarray(tokens),
                        **{k: np.stack([d[k] for d in data]) for k in CACHE_FIELDS},
                    )
                    os.replace(temp, path)
                    with np.load(path, allow_pickle=False) as check:
                        if check["tokens"].tolist() != tokens or any(
                            not np.array_equal(check[k][0], data[0][k]) for k in CACHE_FIELDS
                        ):
                            raise ValueError("RGB roundtrip mismatch")
                    info = dict(
                        path=path.relative_to(dest).as_posix(),
                        root="new",
                        tokens=tokens,
                        T=t,
                        sha256=file_sha256(path),
                        bytes=path.stat().st_size,
                        binding=binding,
                    )
                    atomic_json(receipt, info)
                result.append(info)
        print(f"{seq}: {len(records)} rows complete", flush=True)
    finally:
        reader.close()
    return result


def build(port: Path, refit: Path, eap: Path, dest: Path, workers: int) -> None:
    start = monotonic()
    dev = json.loads(PARTITION.read_text())["development_sequence_ids"]
    index = port / "metadata/QUERY_INDEX.parquet"
    old = port / "prepared/P/CACHE_MANIFEST.json"
    table = pd.read_parquet(index, columns=COLUMNS, filters=[("sequence_id", "in", dev)])
    if (
        len(table) != 69448
        or set(table.sequence_id) != set(dev)
        or table.sample_token.duplicated().any()
    ):
        raise ValueError("invalid dev32 population")
    if any(
        max(a) > cutoff
        for a, cutoff in zip(table.producer_available_us, table.cutoff_us, strict=True)
    ):
        raise ValueError("future RGB observation")
    tars = sorted(set(s for arr in table.producer_shards for s in arr))
    if any(not (eap / s).is_file() for s in tars):
        raise FileNotFoundError("required eAP tar missing")
    manifests = {"P": old, **{role: refit / role / "CACHE_MANIFEST.json" for role in ("H", "V")}}
    binding_fields = dict(
        index=file_sha256(index),
        partition=file_sha256(PARTITION),
        decoder=file_sha256(ROOT / "src/e_jepa_ttc/rgb_port/data.py"),
        manifests={role: file_sha256(path) for role, path in manifests.items()},
        version=2,
    )
    binding = hashlib.sha256(json.dumps(binding_fields, sort_keys=True).encode()).hexdigest()
    existing = []
    covered = set()
    parity = {}
    by_token = table.set_index("sample_token", drop=False)
    reader = TarFrameReader(eap, max_frame_cache_bytes=16 * 1024**2)
    try:
        for role, manifest in manifests.items():
            expected = set(table.loc[table.role == role, "sample_token"])
            info = json.loads(manifest.read_text())
            if (
                info["role"] != role
                or info["status"] != "COMPLETE"
                or not info["decode_parity_verified"]
            ):
                raise ValueError("invalid historical manifest")
            for shard in info["shards"]:
                tokens = set(shard["tokens"])
                if not tokens.issubset(expected):
                    continue
                path = manifest.parent / f"T{shard['T']}" / Path(shard["path"]).name
                if covered & tokens or len(tokens) != len(shard["tokens"]):
                    raise ValueError("duplicate RGB shard")
                if path.stat().st_size != shard["bytes"] or file_sha256(path) != shard["sha256"]:
                    raise ValueError(f"invalid RGB shard {path}")
                key = f"{role}_T{shard['T']}"
                if key not in parity:
                    row = by_token.loc[shard["tokens"][0]].to_dict()
                    raw = decode_query(row, eap_root=eap, reader=reader)
                    with np.load(path, allow_pickle=False) as arrays:
                        if arrays["tokens"].tolist() != shard["tokens"] or any(
                            not np.array_equal(raw[k], arrays[k][0]) for k in CACHE_FIELDS
                        ):
                            raise ValueError(f"historical RGB parity failed {key}")
                    parity[key] = row["sample_token"]
                covered.update(tokens)
                root = port if role == "P" else refit
                existing.append(
                    dict(
                        root="original_port" if role == "P" else "original_refit",
                        path=path.relative_to(root).as_posix(),
                        tokens=shard["tokens"],
                        T=shard["T"],
                        sha256=shard["sha256"],
                        bytes=shard["bytes"],
                    )
                )
    finally:
        reader.close()
    missing = table.loc[~table.sample_token.isin(covered)]
    dest.mkdir(parents=True, exist_ok=True)
    print(
        f"Verified reusable {len(covered)}, decoding {len(missing)} from {len(tars)} tars",
        flush=True,
    )
    jobs = [
        (s, g.to_dict("records"), eap, dest, binding)
        for s, g in missing.groupby("sequence_id", sort=True)
    ]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        new = [item for group in pool.map(materialize_sequence, jobs) for item in group]
    all_shards = existing + new
    all_tokens = [token for s in all_shards for token in s["tokens"]]
    if len(all_tokens) != len(table) or set(all_tokens) != set(table.sample_token):
        raise ValueError("incomplete or duplicate RGB rows")
    summary = dict(
        schema="dev32_lossless_rgb_inputs_v1",
        status="COMPLETE",
        inputs=binding_fields,
        rows=len(table),
        sequences=len(dev),
        fields=list(CACHE_FIELDS),
        raw_parity_checks=parity,
        new_rows=len(missing),
        reused_rows=len(covered),
        historical_role_counts=table.role.value_counts().to_dict(),
        tars=len(tars),
        new_bytes=sum(s["bytes"] for s in new),
        reused_bytes=sum(s["bytes"] for s in existing),
        elapsed_s=monotonic() - start,
        labels_loaded=False,
        learned_features=False,
        shards=all_shards,
    )
    atomic_json(dest / "manifest.json", summary)
    print({k: v for k, v in summary.items() if k not in ("shards", "inputs", "fields")}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("port", "refit", "eap", "dest"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    build(**vars(p.parse_args()))
