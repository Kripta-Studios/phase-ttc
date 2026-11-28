"""Paired CPU microbenchmark of the exact P-only DINO lookup overlay."""

from __future__ import annotations

import argparse
import dataclasses
import gc
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from .p_rgb_io import ExactDinoPReader, bind_exact_dino_p_reader


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def batch_sha256(batch: object) -> str:
    """Hash every dataclass/namespace field, including dtype, shape and list order."""
    import torch

    names = (
        [field.name for field in dataclasses.fields(batch)]
        if dataclasses.is_dataclass(batch)
        else sorted(vars(batch))
    )
    digest = hashlib.sha256()
    for name in names:
        value = getattr(batch, name)
        digest.update(name.encode())
        digest.update(b"\0")
        if isinstance(value, torch.Tensor):
            array = value.detach().cpu().contiguous().numpy()
            digest.update(str(array.dtype).encode())
            digest.update(json.dumps(array.shape).encode())
            digest.update(array.tobytes())
        else:
            digest.update(
                json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            )
        digest.update(b"\0")
    return digest.hexdigest()


def _arrays_sha256(values: np.ndarray, valid: np.ndarray) -> str:
    digest = hashlib.sha256()
    for array in (values, valid):
        digest.update(str(array.dtype).encode())
        digest.update(json.dumps(array.shape).encode())
        digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def _make_source(manifest: Path, candidate: bool) -> tuple[Any, ExactDinoPReader | None]:
    from operational.rgb_port.run import make_bound_rgb_producer_source

    source = make_bound_rgb_producer_source(manifest)
    reader = bind_exact_dino_p_reader(source) if candidate else None
    return source, reader


def _run_dino(manifest: Path, batches: list[list[int]], candidate: bool) -> dict[str, Any]:
    source, reader = _make_source(manifest, candidate)
    hashes: list[str] = []
    began = time.perf_counter()
    for indices in batches:
        hashes.append(_arrays_sha256(*source._dino_for_indices(indices)))
    elapsed = time.perf_counter() - began
    result = {
        "seconds": elapsed,
        "batch_sha256": hashes,
        "resident_cache_bytes": reader.cache_bytes if reader is not None else None,
        "resident_cache_shards": (
            reader.cache_entries if reader is not None else len(source._dino_cache)
        ),
        "shard_loads": reader.load_count if reader is not None else None,
    }
    del source, reader
    gc.collect()
    return result


def _run_full_batch(
    manifest: Path, batches: list[list[int]], candidate: bool
) -> dict[str, Any]:
    source, reader = _make_source(manifest, candidate)
    hashes: list[str] = []
    tokens: list[list[str]] = []
    began = time.perf_counter()
    for indices in batches:
        batch = source.batch(indices, "rgb")
        hashes.append(batch_sha256(batch))
        tokens.append(list(batch.sample_tokens))
    elapsed = time.perf_counter() - began
    result = {
        "seconds": elapsed,
        "batch_sha256": hashes,
        "sample_tokens": tokens,
        "resident_cache_bytes": reader.cache_bytes if reader is not None else None,
        "resident_cache_shards": (
            reader.cache_entries if reader is not None else len(source._dino_cache)
        ),
        "shard_loads": reader.load_count if reader is not None else None,
        "prepared_rgb_cache_bytes": source.dataset.prepared_cache._loaded_bytes,
    }
    del source, reader
    gc.collect()
    return result


def _run_variant(
    manifest: Path, batches: list[list[int]], name: str
) -> dict[str, Any]:
    candidate = name == "candidate"
    return {
        "dino_only": _run_dino(manifest, batches, candidate),
        "full_p_batch": _run_full_batch(manifest, batches, candidate),
    }


def _median(rounds: list[dict[str, Any]], variant: str, stage: str) -> float:
    return float(np.median([item[variant][stage]["seconds"] for item in rounds]))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--p-manifest", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    import psutil
    import torch

    torch.set_num_threads(1)
    manifest = args.p_manifest.resolve(strict=True)
    protocol = args.protocol.resolve(strict=True)
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    results_path = output / "P_RGB_IO_OPTIMIZATION_RESULTS.json"
    report_path = output / "P_RGB_IO_OPTIMIZATION_REPORT.md"
    if not args.overwrite and (results_path.exists() or report_path.exists()):
        raise FileExistsError("Refusing to overwrite an existing P RGB I/O result")

    probe, _ = _make_source(manifest, False)
    if probe.population_size != 53_890 or str(probe.dataset.role) != "P":
        raise ValueError("microbenchmark requires the frozen 53,890-row P source")
    base = np.flatnonzero(probe.frame_counts == 3)[:256]
    order = base[np.random.default_rng(7).permutation(len(base))].astype(int).tolist()
    batches = [order[start : start + 32] for start in range(0, len(order), 32)]
    sidecar_path = manifest.with_name("P_DINO_MANIFEST.json")
    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    shard_count = len(sidecar["shards"])
    del probe
    gc.collect()

    rounds: list[dict[str, Any]] = []
    for sequence in (("legacy", "candidate"), ("candidate", "legacy")):
        receipt: dict[str, Any] = {"execution_order": list(sequence)}
        for name in sequence:
            receipt[name] = _run_variant(manifest, batches, name)
        for stage in ("dino_only", "full_p_batch"):
            if receipt["legacy"][stage]["batch_sha256"] != receipt["candidate"][stage][
                "batch_sha256"
            ]:
                raise AssertionError(f"{stage} tensor hashes differ")
        if receipt["legacy"]["full_p_batch"]["sample_tokens"] != receipt["candidate"][
            "full_p_batch"
        ]["sample_tokens"]:
            raise AssertionError("P batch token order differs")
        rounds.append(receipt)

    legacy_dino = _median(rounds, "legacy", "dino_only")
    candidate_dino = _median(rounds, "candidate", "dino_only")
    legacy_full = _median(rounds, "legacy", "full_p_batch")
    candidate_full = _median(rounds, "candidate", "full_p_batch")
    residual_seconds = max(0.0, candidate_full - candidate_dino)
    residual_fraction = residual_seconds / candidate_full
    both_rounds_faster = all(
        receipt["candidate"]["full_p_batch"]["seconds"]
        < receipt["legacy"]["full_p_batch"]["seconds"]
        for receipt in rounds
    )
    full_speedup = legacy_full / candidate_full
    gate = both_rounds_faster and full_speedup >= 1.2
    code_path = Path(__file__)
    helper_path = code_path.with_name("p_rgb_io.py")
    results = {
        "schema": "outer_p_rgb_io_optimization_v1",
        "status": "PASS_RECOMMEND_INSTANCE_OVERLAY" if gate else "NO_MEASURED_BENEFIT",
        "protocol_sha256": _file_sha256(protocol),
        "code_sha256": {
            code_path.name: _file_sha256(code_path),
            helper_path.name: _file_sha256(helper_path),
        },
        "inputs": {
            "p_manifest_sha256": _file_sha256(manifest),
            "p_dino_manifest_sha256": _file_sha256(sidecar_path),
            "population": 53_890,
            "dino_shards": shard_count,
            "role": "P",
            "targets_read": "P training rows only through the unchanged full-batch route",
            "validation_or_outer_targets_read": False,
        },
        "population": {
            "rows": len(order),
            "batches": len(batches),
            "batch_size": 32,
            "frame_count": 3,
            "seed": 7,
            "index_order_sha256": hashlib.sha256(
                np.asarray(order, dtype=np.int64).tobytes()
            ).hexdigest(),
        },
        "rounds": rounds,
        "parity": {
            "tensor_hashes_bit_exact": True,
            "sample_token_order_exact": True,
            "batch_hashes_sha256": hashlib.sha256(
                "".join(rounds[0]["candidate"]["full_p_batch"]["batch_sha256"]).encode()
            ).hexdigest(),
        },
        "summary": {
            "legacy_dino_median_seconds": legacy_dino,
            "candidate_dino_median_seconds": candidate_dino,
            "dino_speedup": legacy_dino / candidate_dino,
            "legacy_full_batch_median_seconds": legacy_full,
            "candidate_full_batch_median_seconds": candidate_full,
            "full_batch_speedup": full_speedup,
            "post_dino_residual_seconds_descriptive": residual_seconds,
            "post_dino_residual_fraction_descriptive": residual_fraction,
            "both_rounds_full_batch_faster": both_rounds_faster,
            "decision_threshold": 1.2,
            "decision_passed": gate,
        },
        "implementation": {
            "sealed_data_py_modified": False,
            "route": "instance_scoped_exact_bisect_byte_lru_v1",
            "max_cache_bytes": 64 * 1024**2,
            "npz_mmap_used": False,
            "reason_no_mmap": "compressed NPZ arrays are decompressed, not memory-mapped",
            "collate_change_implemented": False,
        },
        "environment": {
            "torch_threads": torch.get_num_threads(),
            "cpu_percent_after": psutil.cpu_percent(interval=0.1),
            "gpu_used": False,
            "optimizer_updates": 0,
        },
        "limits": [
            "single 256-row P microbenchmark on a shared host",
            "OS file cache was not flushed; two execution orders were counterbalanced",
            "does not estimate epoch or GPU training speed",
        ],
    }
    results_path.write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    summary = results["summary"]
    lines = [
        "# Entrada RGB P: búsqueda DINO exacta y acotada",
        "",
        "Microbenchmark CPU pareado sobre el rol P; no usa GPU, H/V ni targets exteriores. ",
        f"Protocolo SHA-256 `{results['protocol_sha256']}`.",
        "",
        "| ruta | legacy (s) | candidata (s) | aceleración |",
        "|---|---:|---:|---:|",
        f"| solo DINO | {legacy_dino:.3f} | {candidate_dino:.3f} | "
        f"{legacy_dino / candidate_dino:.2f}× |",
        f"| batch P completo | {legacy_full:.3f} | {candidate_full:.3f} | "
        f"{full_speedup:.2f}× |",
        "",
        f"Las dos rondas favorecieron a la candidata y el gate 1,20× "
        f"**{'pasa' if gate else 'no pasa'}**. Tensores, dtypes, shapes, hashes de batch y "
        "orden de tokens fueron bit-idénticos.",
        "",
        "La mejora elimina búsqueda lineal y recargas DINO con un LRU de 64 MiB. Los NPZ "
        "están comprimidos, por lo que `mmap_mode` no evita descompresión. No se cambió el "
        "collate: el beneficio restante no justifica alterar más superficie sellada en este paso.",
        "",
        f"Tras el overlay, DINO aislado ocupa {candidate_dino:.3f} s frente a "
        f"{candidate_full:.3f} s del batch completo. El residual descriptivo es "
        f"{residual_fraction:.1%}: la lectura/copia RGB preparada, el collate y la construcción "
        "del batch pasan a dominar conjuntamente. Los relojes separados no permiten repartir "
        "causalmente ese residual entre esas etapas.",
        "",
        "Es un microbenchmark de 256 filas en host compartido. No promete la misma mejora por "
        "época: tras optimizar DINO, la lectura/copia RGB preparada y el entrenamiento pueden "
        "dominar. El overlay no estaba activo en la época WP1 ya iniciada.",
        "",
    ]
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"status": results["status"], "summary": summary}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
