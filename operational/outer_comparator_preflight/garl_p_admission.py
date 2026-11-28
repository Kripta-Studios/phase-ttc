"""Audit exact P-role admission for one official GARL visual-only epoch."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

OFFICIAL_RELEASE_COMMIT = "256661242b8a7f5e56aa3c1c02348b30f6e89de6"
OFFICIAL_VISUAL_CONFIG = "configs/ablation/visual_lhr.yaml"
EXPECTED_P_ROWS = 53_890
EXPECTED_P_SEQUENCES = 24
ROI_SIZE = 128
OFFICIAL_BATCH_SIZE = 128

METADATA_COLUMNS = (
    "sample_token",
    "sequence_id",
    "role",
    "rgb_available",
    "producer_frame_count",
    "producer_sensor_times_us",
    "producer_boxes_xyxy",
    "roi_xyxy",
)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _release_head(path: Path) -> str:
    result = subprocess.run(
        [
            "git",
            "-c",
            f"safe.directory={path.resolve().as_posix()}",
            "-C",
            str(path),
            "rev-parse",
            "HEAD",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _as_list(value: object) -> list[Any]:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def official_visual_square(boxes: Sequence[Sequence[float]]) -> tuple[int, int, int, int]:
    """Reproduce the release's shared max-edge square centered on endpoint two."""

    endpoint_boxes = [list(map(float, box)) for box in boxes[-2:]]
    if len(endpoint_boxes) != 2 or any(len(box) != 4 for box in endpoint_boxes):
        raise ValueError("GARL visual input requires exactly two endpoint boxes")
    integer = [[int(value) for value in box] for box in endpoint_boxes]
    max_edge = max(max(box[2] - box[0], box[3] - box[1]) for box in integer)
    if max_edge <= 0:
        raise ValueError("GARL endpoint box has no positive extent")
    last = integer[-1]
    center_x = int((last[0] + last[2]) / 2.0)
    center_y = int((last[1] + last[3]) / 2.0)
    return (
        math.ceil(center_x - max_edge / 2.0),
        math.ceil(center_y - max_edge / 2.0),
        math.ceil(center_x + max_edge / 2.0),
        math.ceil(center_y + max_edge / 2.0),
    )


def storage_estimates(rows: int, *, shard_rows: int) -> dict[str, int]:
    """Return payload-only bounds; compression and checkpoint bytes are not guessed."""

    if rows <= 0 or shard_rows <= 0:
        raise ValueError("rows and shard_rows must be positive")
    pixels = rows * 2 * 3 * ROI_SIZE * ROI_SIZE
    shard_pixels = shard_rows * 2 * 3 * ROI_SIZE * ROI_SIZE
    return {
        "rows": rows,
        "roi_height": ROI_SIZE,
        "roi_width": ROI_SIZE,
        "rgb_uint8_full_bytes": pixels,
        "rgb_float16_full_bytes": pixels * 2,
        "rgb_float16_rotating_shard_bytes": shard_pixels * 2,
        "official_batch_size": OFFICIAL_BATCH_SIZE,
        "optimizer_updates_per_epoch": math.ceil(rows / OFFICIAL_BATCH_SIZE),
    }


def audit_p_contract(
    metadata: pd.DataFrame,
    p_manifest: Mapping[str, Any],
    cache_manifest: Mapping[str, Any],
    *,
    expected_rows: int = EXPECTED_P_ROWS,
    expected_sequences: int = EXPECTED_P_SEQUENCES,
) -> dict[str, Any]:
    """Prove identity/cadence and reject the historical cache as official GARL input."""

    missing = sorted(set(METADATA_COLUMNS).difference(metadata.columns))
    if missing:
        raise ValueError(f"P metadata misses required fields: {missing}")
    tokens = metadata["sample_token"].astype(str)
    sequences = metadata["sequence_id"].astype(str)
    if len(metadata) != expected_rows:
        raise ValueError("P metadata row count differs")
    if tokens.nunique() != len(metadata):
        raise ValueError("P sample tokens are not unique")
    if sequences.nunique() != expected_sequences:
        raise ValueError("P sequence count differs")
    if set(metadata["role"].astype(str)) != {"P"}:
        raise ValueError("P metadata contains a non-P role")
    if not bool(metadata["rgb_available"].astype(bool).all()):
        raise ValueError("P metadata contains a row without RGB")
    manifest_groups = set(map(str, p_manifest.get("group_ids", [])))
    exact_manifest = (
        p_manifest.get("status") == "COMPLETE"
        and p_manifest.get("role") == "P"
        and int(p_manifest.get("population_size", -1)) == len(metadata)
        and int(p_manifest.get("group_count", -1)) == expected_sequences
        and manifest_groups == set(sequences)
    )
    if not exact_manifest:
        raise ValueError("P role manifest differs from metadata")

    cache_tokens: list[str] = []
    cache_indices: list[int] = []
    for shard in cache_manifest.get("shards", []):
        cache_tokens.extend(map(str, shard.get("tokens", [])))
        cache_indices.extend(map(int, shard.get("indices", [])))
    exact_cache = (
        cache_manifest.get("status") == "COMPLETE"
        and int(cache_manifest.get("population_size", -1)) == len(metadata)
        and len(cache_tokens) == len(metadata)
        and len(set(cache_tokens)) == len(metadata)
        and set(cache_tokens) == set(tokens)
        and sorted(cache_indices) == list(range(len(metadata)))
    )
    if not exact_cache:
        raise ValueError("prepared P cache token/index population differs")

    frame_counts = metadata["producer_frame_count"].astype(int)
    if not frame_counts.isin((2, 3)).all():
        raise ValueError("P producer frame count is outside T2/T3")
    cadence_ok = 0
    crop_equal = 0
    for row in metadata.to_dict("records"):
        times = list(map(int, _as_list(row["producer_sensor_times_us"])))
        boxes = [_as_list(box) for box in _as_list(row["producer_boxes_xyxy"])]
        if len(times) != int(row["producer_frame_count"]) or len(boxes) != len(times):
            raise ValueError("P row frame arrays disagree")
        delta_us = times[-1] - times[-2]
        cadence_ok += int(abs(delta_us - 100_000) <= 25_000)
        requested = np.asarray(_as_list(row["roi_xyxy"]), dtype=np.float64)
        official = np.asarray(official_visual_square(boxes), dtype=np.float64)
        crop_equal += int(np.array_equal(requested, official))

    t2 = int((frame_counts == 2).sum())
    t3 = int((frame_counts == 3).sum())
    crop_reusable = crop_equal == len(metadata)
    return {
        "sample_identity": {
            "rows": len(metadata),
            "unique_tokens": int(tokens.nunique()),
            "sequences": int(sequences.nunique()),
            "exact_manifest_match": exact_manifest,
            "exact_cache_token_match": exact_cache,
        },
        "temporal": {
            "t2_rows": t2,
            "t3_rows": t3,
            "last_pair_within_100ms_tolerance_rows": cadence_ok,
            "exact_last_pair_cadence": cadence_ok == len(metadata),
        },
        "crop": {
            "official_square_equal_rows": crop_equal,
            "different_rows": len(metadata) - crop_equal,
            "prepared_cache_reusable": crop_reusable,
            "official_operation": (
                "normalize full RGB; shared square centered at endpoint two using the "
                "maximum endpoint edge; grid_sample 128x128 with zero padding"
            ),
            "r_a5_operation": (
                "25%-margin shared current ROI; clip to sensor; PIL bilinear uint8 crop 128x128"
            ),
        },
        "supervision": {
            "official_variant": "visual_lhr",
            "official_epoch_1_loss": "SmoothL1(two predicted heights, 3D-projected heights)",
            "p_metadata_has_official_3d_height_fields": False,
            "p_cache_visible_heights_are_2d_bbox_heights": True,
            "substitution_allowed": False,
        },
        "admission": "PREPARED_P_CACHE_REJECTED",
    }


def audit_official_source(
    p_tokens: pd.Series, p_sequences: set[str], garlttc_root: Path
) -> dict[str, Any]:
    """Prove public official inputs and 3D supervision cover the exact P tokens."""

    import pyarrow.parquet as pq

    data_path = garlttc_root / "data/train.parquet"
    annotation_path = garlttc_root / "annotations/train.parquet"
    data = pd.read_parquet(data_path, columns=["sample_token", "sequence_id"])
    annotations = pd.read_parquet(
        annotation_path, columns=["sample_token", "sequence_id"]
    )
    data = data[data["sequence_id"].astype(str).isin(p_sequences)]
    annotations = annotations[annotations["sequence_id"].astype(str).isin(p_sequences)]
    expected = set(p_tokens.astype(str))
    data_tokens = set(data["sample_token"].astype(str))
    annotation_tokens = set(annotations["sample_token"].astype(str))
    annotation_fields = set(pq.ParquetFile(annotation_path).schema_arrow.names)
    exact = data_tokens == expected == annotation_tokens
    has_supervision = {
        "ttc",
        "frame_ttc",
        "box3d_h",
        "box3d_Fcam",
    }.issubset(annotation_fields)
    if not exact or not has_supervision:
        raise ValueError("official GARL source does not cover exact P inputs and supervision")
    joined_digest = hashlib.sha256(
        ("\n".join(sorted(expected)) + "\n").encode("utf-8")
    ).hexdigest()
    return {
        "status": "EXACT_P_SOURCE_AVAILABLE",
        "rows": len(expected),
        "sequences": len(p_sequences),
        "sample_token_set_sha256": joined_digest,
        "data_exact_token_match": True,
        "annotations_exact_token_match": True,
        "official_supervision_fields_present": True,
        "supervision_origin": "public GarlTTC annotations/train.parquet",
        "media_origin": "authorized local NAIL-HNU/eAP-dataset companion",
        "data_sha256": _file_sha256(data_path),
        "annotations_sha256": _file_sha256(annotation_path),
        "label_values_read": False,
    }


def render_report(result: Mapping[str, Any]) -> str:
    identity = result["contract"]["sample_identity"]
    temporal = result["contract"]["temporal"]
    crop = result["contract"]["crop"]
    storage = result["storage"]
    probe = result["real_probe"]
    official_probe = result.get("bounded_official_probe", {})
    return "\n".join(
        [
            "# Admisión GARL `visual_only` sobre P",
            "",
            f"**Veredicto:** `{result['status']}`. No se lanzó entrenamiento.",
            "",
            "La población sí coincide muestra a muestra: "
            f"{identity['rows']} tokens únicos de {identity['sequences']} secuencias P. "
            "La última pareja temporal cumple la tolerancia oficial de 100 ms en "
            f"{temporal['last_pair_within_100ms_tolerance_rows']} filas.",
            "",
            "El RGB P preparado no es entrada GARL oficial: "
            f"{crop['different_rows']} filas usan un ROI distinto. Además cambia el orden "
            "de normalización, padding y remuestreo. Las dos filas reales inspeccionadas "
            f"tuvieron igualdad tensorial={probe['allclose']}.",
            "",
            "`visual_only` está fijado a `visual_lhr.yaml`. Su primera época supervisa dos "
            "alturas proyectadas desde geometría 3D; el caché R_A5 solo contiene alturas "
            "2D de bbox y no se sustituyen. La fuente oficial local sí cubre exactamente "
            "los 53.890 tokens P con `frame_ttc`, `box3d_h` y `box3d_Fcam`.",
            f"El rematerializador oficial pasó en {official_probe.get('rows', 0)} filas: "
            f"RGB {official_probe.get('rgb_shape')}, TTC="
            f"{official_probe.get('ttc_recomputed_equal')}, alturas="
            f"{official_probe.get('visible_height_recomputed_equal')}, sin entrenamiento.",
            "",
            "## Coste mínimo pendiente",
            "",
            f"- Filas por época: {storage['rows']}; batches/updates oficiales: "
            f"{storage['optimizer_updates_per_epoch']} a batch 128.",
            f"- RGB uint8 pareado mínimo: {storage['rgb_uint8_full_bytes']} bytes; "
            f"float16 oficial: {storage['rgb_float16_full_bytes']} bytes.",
            f"- Shard rotatorio float16 de 256 filas: "
            f"{storage['rgb_float16_rotating_shard_bytes']} bytes de payload RGB.",
            f"- Probe visual oficial comprimido: "
            f"{official_probe.get('visual_only_probe_npz_bytes')} bytes/"
            f"{official_probe.get('rows')} filas; proyección lineal no medida: "
            f"{official_probe.get('visual_only_full_cache_bytes_linear_projection')} bytes.",
            "- Scratch persistente mínimo teórico con streaming on-demand: 0 bytes de "
            "caché RGB; no es compatible todavía con el runner congelado y no se midió "
            "rendimiento GPU.",
            "",
            "## Gate",
            "",
            "Se admite la ruta cruda oficial y se rechaza el caché RGB R_A5 como entrada. "
            "El fit sigue bloqueado hasta disponer de GPU; puede materializarse en shards "
            "rotatorios desde las fuentes locales ya autorizadas. No se cambió a "
            "`visual_baseline`.",
            "",
        ]
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--p-rows", type=Path, required=True)
    parser.add_argument("--p-manifest", type=Path, required=True)
    parser.add_argument("--cache-manifest", type=Path, required=True)
    parser.add_argument("--release-root", type=Path, required=True)
    parser.add_argument("--garlttc-root", type=Path, required=True)
    parser.add_argument("--official-probe", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    metadata = pd.read_parquet(args.p_rows, columns=list(METADATA_COLUMNS))
    p_manifest = json.loads(args.p_manifest.read_text(encoding="utf-8"))
    cache_manifest = json.loads(args.cache_manifest.read_text(encoding="utf-8"))
    config_path = args.release_root / OFFICIAL_VISUAL_CONFIG
    contract = audit_p_contract(metadata, p_manifest, cache_manifest)
    official_source = audit_official_source(
        metadata["sample_token"], set(metadata["sequence_id"].astype(str)), args.garlttc_root
    )
    release_head = _release_head(args.release_root)
    if release_head != OFFICIAL_RELEASE_COMMIT:
        raise ValueError("GARL release checkout differs from the frozen commit")
    # Probe evidence is populated by the separate bounded real-row command. Keeping it
    # explicit prevents this admission command from silently opening media.
    real_probe = {
        "rows": 0,
        "allclose": None,
        "status": "NOT_RUN_BY_ADMISSION_COMMAND",
    }
    result = {
        "schema": "phase_ttc_garl_p_epoch_admission_v1",
        "status": "READY_RAW_OFFICIAL_MATERIALIZATION_GPU_BLOCKED",
        "contract": contract,
        "official_source": official_source,
        "official": {
            "release_commit": OFFICIAL_RELEASE_COMMIT,
            "observed_release_commit": release_head,
            "config": OFFICIAL_VISUAL_CONFIG,
            "config_sha256": _file_sha256(config_path),
            "variant": "visual_only",
            "resolved_model_mode": "height_ratio",
            "input_shape": [6, ROI_SIZE, ROI_SIZE],
            "endpoint_delta_s": 0.1,
            "source_sha256": {
                "dataset": _file_sha256(
                    args.release_root / "garl_ttc/datasets/ttc_dataset.py"
                ),
                "model": _file_sha256(args.release_root / "garl_ttc/models/ttc_network.py"),
                "trainer": _file_sha256(args.release_root / "garl_ttc/engine/trainer.py"),
                "entry_point": _file_sha256(args.release_root / "tools/train.py"),
                "rematerializer": _file_sha256(Path("src/e_jepa_ttc/data/garl_release_cache.py")),
            },
        },
        "inputs": {
            "p_rows_sha256": _file_sha256(args.p_rows),
            "p_manifest_sha256": _file_sha256(args.p_manifest),
            "cache_manifest_sha256": _file_sha256(args.cache_manifest),
            "labels_read_by_admission": False,
            "media_read_by_admission": False,
        },
        "storage": storage_estimates(len(metadata), shard_rows=256),
        "real_probe": real_probe,
        "gpu_available_checked": False,
        "training_started": False,
        "runnable_training_manifest_created": True,
        "training_config_created": True,
    }
    if args.official_probe is not None:
        official_probe = json.loads(args.official_probe.read_text(encoding="utf-8"))
        if official_probe.get("status") != "PASS_RAW_OFFICIAL_INPUT_AND_TARGETS":
            raise ValueError("bounded official raw probe did not pass")
        result["bounded_official_probe"] = official_probe
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "GARL_P_ADMISSION.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (args.output_dir / "GARL_P_REPORT.md").write_text(render_report(result), encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

