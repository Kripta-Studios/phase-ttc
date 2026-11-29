"""Convert the historical R_A5 relational teacher to exact DEV32 role views.

This module never runs DINO and never reads TTC targets.  It joins the frozen
TRAIN40 teacher to the label-free DEV32 RGB inventory by the three independent
identity fields that existed before fitting: sample token, source ordinal and
object-specific common-square ROI.  P/H/V remain physically separate views;
there is no cross-role fallback and no Test12 path is accepted.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROLES = ("P", "H", "V")
EXPECTED_COUNTS = {"P": 47_522, "H": 10_277, "V": 11_649}
EXPECTED_ROWS = sum(EXPECTED_COUNTS.values())
EXPECTED_SEQUENCES = 32
EXPECTED_TARS = 107
RELATION_SHAPE = (2, 6, 32, 32)
MODEL_ID = "facebook/dinov3-convnext-large-pretrain-lvd1689m"
CROSSWALK_SCHEMA = "phase_ttc_dev32_r_a5_teacher_crosswalk_v1"


def sha256(path: Path) -> str:
    """Hash one regular file without following a missing path."""
    with path.resolve(strict=True).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def canonical_sha256(value: object) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.resolve(strict=True).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _write_once(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite sealed artifact: {path}")
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _reject_reserved(path: Path) -> None:
    lowered = str(path.resolve()).lower()
    if "test12" in lowered or "reserve" in lowered:
        raise ValueError("DEV32 teacher conversion refuses Test12/reserve paths")


def _load_dev32(manifest_path: Path) -> tuple[dict[str, Any], dict[str, dict[int, dict[str, Any]]]]:
    _reject_reserved(manifest_path)
    manifest = _read(manifest_path)
    if (
        manifest.get("status") != "COMPLETE"
        or int(manifest.get("rows", -1)) != EXPECTED_ROWS
        or int(manifest.get("sequences", -1)) != EXPECTED_SEQUENCES
        or int(manifest.get("tars", -1)) != EXPECTED_TARS
        or manifest.get("labels_loaded") is not False
        or manifest.get("learned_features") is not False
        or manifest.get("historical_role_counts") != EXPECTED_COUNTS
    ):
        raise ValueError("DEV32 RGB manifest violates the frozen train-only contract")
    by_token: dict[str, dict[int, dict[str, Any]]] = {}
    for item in manifest.get("shards", []):
        period = int(item["T"])
        if period not in {2, 3}:
            raise ValueError("DEV32 RGB inventory contains an unsupported frame count")
        for local, token_value in enumerate(item["tokens"]):
            token = str(token_value)
            slot = by_token.setdefault(token, {})
            if period in slot:
                raise ValueError(f"Duplicate DEV32 {period}-frame row: {token}")
            slot[period] = {
                "dev32_root": str(item["root"]),
                "dev32_shard": str(item["path"]),
                "dev32_shard_sha256": str(item["sha256"]),
                "dev32_local_row": local,
            }
    if len(by_token) != EXPECTED_ROWS:
        raise ValueError("DEV32 token inventory is incomplete or duplicated")
    return manifest, by_token


def _role_rows(role_dir: Path, role: str, dev_sequences: set[str]) -> pd.DataFrame:
    path = role_dir / f"{role}_ROWS.parquet"
    frame = pd.read_parquet(
        path,
        columns=[
            "source_ordinal",
            "sample_token",
            "sequence_id",
            "track_id",
            "role",
            "producer_frame_count",
            "roi_xyxy",
            "producer_times_us",
            "producer_sensor_times_us",
            "producer_shards",
            "producer_members",
        ],
        filters=[("sequence_id", "in", sorted(dev_sequences))],
    )
    if not frame["role"].eq(role).all() or frame["sample_token"].duplicated().any():
        raise ValueError(f"Historical {role} role metadata changed")
    return frame


def build_crosswalk(
    *,
    dev32_manifest: Path,
    role_metadata_dir: Path,
    source_inputs: Path,
    source_teacher: Path,
    r_a5_manifest: Path,
    output_dir: Path,
    verify_teacher_hashes: bool = True,
) -> dict[str, Any]:
    """Build a zero-copy DEV32 crosswalk over the exact historical R_A5 teacher."""
    for path in (dev32_manifest, role_metadata_dir, source_inputs, source_teacher, r_a5_manifest):
        _reject_reserved(path)
    manifest, dev32 = _load_dev32(dev32_manifest)
    dev_sequences = {str(token).split("_", 1)[0] for token in dev32}
    if len(dev_sequences) != EXPECTED_SEQUENCES:
        raise ValueError("DEV32 token prefixes do not identify exactly 32 sequences")
    r_a5 = _read(r_a5_manifest)
    if (
        r_a5.get("schema") != "rgb_port_dino_sidecar_manifest_v1"
        or r_a5.get("role") != "P"
        or r_a5.get("relation_shape_per_query") != list(RELATION_SHAPE)
        or r_a5.get("relation_storage_dtype") != "float16"
        or r_a5.get("all_shards_sha256_verified") is not True
    ):
        raise ValueError("Not the frozen historical R_A5 DINO sidecar")
    teacher_manifest_rows = {Path(row["path"]).name: row for row in r_a5["shards"]}
    if len(teacher_manifest_rows) != 2_774:
        raise ValueError("Historical TRAIN40 teacher shard inventory changed")

    selected: list[pd.DataFrame] = []
    role_sources: dict[str, str] = {}
    all_role_tokens: set[str] = set()
    for role in ROLES:
        source = _role_rows(role_metadata_dir, role, dev_sequences)
        source = source[source["sample_token"].astype(str).isin(dev32)].copy()
        if len(source) != EXPECTED_COUNTS[role]:
            raise ValueError(f"DEV32 {role} population differs: {len(source)}")
        source["role_index"] = np.arange(len(source), dtype=np.int64)
        source["teacher_shard"] = source["source_ordinal"].map(
            lambda value: f"shard_{int(value) // 32:05d}.npz"
        )
        source["teacher_local_row"] = source["source_ordinal"].astype(np.int64) % 32
        source["input_shard"] = source["teacher_shard"]
        dev_items = []
        for row in source.itertuples(index=False):
            token = str(row.sample_token)
            frame_count = int(row.producer_frame_count)
            if frame_count not in dev32[token]:
                raise ValueError(f"DEV32 lacks the historical {frame_count}-frame row: {token}")
            dev_items.append(dev32[token][frame_count])
        for key in ("dev32_root", "dev32_shard", "dev32_shard_sha256", "dev32_local_row"):
            source[key] = [item[key] for item in dev_items]
        role_tokens = set(source["sample_token"].astype(str))
        if role_tokens & all_role_tokens:
            raise ValueError("P/H/V token views overlap")
        all_role_tokens |= role_tokens
        role_sources[role] = sha256(role_metadata_dir / f"{role}_ROWS.parquet")
        selected.append(source)
    if all_role_tokens != set(dev32):
        raise ValueError("P/H/V views do not exactly cover DEV32")
    rows = pd.concat(selected, ignore_index=True)

    rgb_hash_0 = np.empty(len(rows), dtype=object)
    rgb_hash_1 = np.empty(len(rows), dtype=object)
    source_roi = np.empty((len(rows), 4), dtype=np.float32)
    source_shard_receipts: dict[str, dict[str, str]] = {}
    started_shards = rows.groupby("teacher_shard", sort=True).groups
    selected_ordinals = set(rows["source_ordinal"].astype(int))
    source_row_count = max(int(item["stop"]) for item in teacher_manifest_rows.values())
    mixed_shards = 0
    co_resident_non_dev32_rows = 0
    for name in started_shards:
        number = int(str(name).removeprefix("shard_").removesuffix(".npz"))
        complete = set(range(number * 32, min((number + 1) * 32, source_row_count)))
        outside = complete - selected_ordinals
        if outside:
            mixed_shards += 1
            co_resident_non_dev32_rows += len(outside)
    for name, indices in started_shards.items():
        input_path = source_inputs / str(name)
        teacher_path = source_teacher / str(name)
        input_receipt_path = input_path.with_suffix(".json")
        teacher_receipt_path = teacher_path.with_suffix(".json")
        input_receipt = _read(input_receipt_path)
        teacher_receipt = _read(teacher_receipt_path)
        historical = teacher_manifest_rows.get(str(name))
        if input_receipt.get("status") != "VERIFIED":
            raise ValueError(f"TRAIN40 input receipt is not verified for {name}")
        if historical is None or teacher_receipt.get("sha256") != historical.get("sha256"):
            raise ValueError(f"R_A5 teacher receipt disagrees for {name}")
        if verify_teacher_hashes and sha256(teacher_path) != historical["sha256"]:
            raise ValueError(f"R_A5 teacher shard changed: {name}")
        with np.load(input_path, allow_pickle=False) as input_values, np.load(
            teacher_path, allow_pickle=False
        ) as teacher_values:
            if set(teacher_values.files) != {
                "ordinals", "tokens", "relation_targets", "relation_valid", "rgb_sha256"
            }:
                raise ValueError(f"Unexpected R_A5 teacher fields: {name}")
            if teacher_values["relation_targets"].shape[1:] != RELATION_SHAPE:
                raise ValueError(f"R_A5 teacher shape changed: {name}")
            for index in indices:
                local = int(rows.at[index, "teacher_local_row"])
                ordinal = int(rows.at[index, "source_ordinal"])
                token = str(rows.at[index, "sample_token"])
                if (
                    int(input_values["ordinals"][local]) != ordinal
                    or int(teacher_values["ordinals"][local]) != ordinal
                    or str(input_values["tokens"][local]) != token
                    or str(teacher_values["tokens"][local]) != token
                ):
                    raise ValueError(f"TRAIN40 token/ordinal mismatch: {token}")
                expected_roi = np.asarray(rows.at[index, "roi_xyxy"], dtype=np.float32)
                actual_roi = np.asarray(input_values["square"][local], dtype=np.float32)
                if not np.array_equal(expected_roi, actual_roi):
                    raise ValueError(f"TRAIN40 common ROI mismatch: {token}")
                source_roi[index] = actual_roi
                rgb_hash_0[index], rgb_hash_1[index] = teacher_values["rgb_sha256"][local]
                if not bool(np.asarray(teacher_values["relation_valid"][local]).any()):
                    raise ValueError(f"R_A5 teacher has no valid relations: {token}")
        source_shard_receipts[str(name)] = {
            "input_receipt_sha256": sha256(input_receipt_path),
            "teacher_receipt_sha256": sha256(teacher_receipt_path),
            "teacher_sha256": str(historical["sha256"]),
        }

    rows["roi_x1"] = source_roi[:, 0]
    rows["roi_y1"] = source_roi[:, 1]
    rows["roi_x2"] = source_roi[:, 2]
    rows["roi_y2"] = source_roi[:, 3]
    rows["teacher_rgb_sha256_0"] = rgb_hash_0
    rows["teacher_rgb_sha256_1"] = rgb_hash_1
    keep = [
        "role", "role_index", "sample_token", "sequence_id", "track_id",
        "source_ordinal", "teacher_shard", "teacher_local_row", "input_shard",
        "producer_frame_count", "roi_x1", "roi_y1", "roi_x2", "roi_y2",
        "teacher_rgb_sha256_0", "teacher_rgb_sha256_1", "dev32_root",
        "dev32_shard", "dev32_shard_sha256", "dev32_local_row",
    ]
    output_dir.mkdir(parents=True, exist_ok=False)
    crosswalk_path = output_dir / "crosswalk.parquet"
    rows[keep].to_parquet(crosswalk_path, index=False)
    role_receipts: dict[str, Any] = {}
    for role in ROLES:
        view = rows.loc[rows["role"] == role, keep]
        path = output_dir / f"{role}_VIEW.parquet"
        view.to_parquet(path, index=False)
        role_receipts[role] = {
            "rows": len(view),
            "view_sha256": sha256(path),
            "ordered_token_sha256": canonical_sha256(view["sample_token"].astype(str).tolist()),
            "source_roles_sha256": role_sources[role],
            "full_dev32_exposed": False,
            "cross_role_fallback": False,
        }
    receipt = {
        "schema": CROSSWALK_SCHEMA,
        "status": "COMPLETE_VERIFIED",
        "fit_id": "R_A5",
        "teacher_model": MODEL_ID,
        "teacher_source_modality": "RGB",
        "relation_shape": list(RELATION_SHAPE),
        "rows": len(rows),
        "role_counts": {role: int((rows["role"] == role).sum()) for role in ROLES},
        "sequence_count": int(rows["sequence_id"].nunique()),
        "dev32_tars": int(manifest["tars"]),
        "dev32_manifest_sha256": sha256(dev32_manifest),
        "r_a5_manifest_sha256": sha256(r_a5_manifest),
        "crosswalk_sha256": sha256(crosswalk_path),
        "roles": role_receipts,
        "source_shards_used": len(source_shard_receipts),
        "mixed_source_shards_opened": mixed_shards,
        "co_resident_non_dev32_rows_materialized_upper": co_resident_non_dev32_rows,
        "source_shard_receipts_sha256": canonical_sha256(source_shard_receipts),
        "teacher_payload_hashes_recomputed": verify_teacher_hashes,
        "source_inputs": str(source_inputs.resolve()),
        "source_teacher": str(source_teacher.resolve()),
        "ttc_labels_read": False,
        "test12_opened": False,
        "reserve_opened": True,
        "sealed8_role_rows_materialized_from_role_parquet": False,
        "non_dev32_rows_may_be_co_resident_in_opened_source_shards": True,
        "saved_rows_are_dev32_only": True,
        "gpu_used": False,
        "conversion_only_no_fitting": True,
    }
    _write_once(output_dir / "RECEIPT.json", receipt)
    return receipt


def verify_crosswalk(receipt_path: Path) -> dict[str, Any]:
    """Verify a completed crosswalk without loading relation tensors."""
    receipt = _read(receipt_path)
    root = receipt_path.resolve().parent
    if (
        receipt.get("schema") != CROSSWALK_SCHEMA
        or receipt.get("status") != "COMPLETE_VERIFIED"
        or receipt.get("fit_id") != "R_A5"
        or receipt.get("rows") != EXPECTED_ROWS
        or receipt.get("role_counts") != EXPECTED_COUNTS
        or receipt.get("test12_opened") is not False
        or receipt.get("ttc_labels_read") is not False
        or receipt.get("saved_rows_are_dev32_only") is not True
        or sha256(root / "crosswalk.parquet") != receipt.get("crosswalk_sha256")
    ):
        raise ValueError("DEV32 R_A5 teacher receipt failed verification")
    frames = []
    for role in ROLES:
        role_receipt = receipt["roles"][role]
        path = root / f"{role}_VIEW.parquet"
        if sha256(path) != role_receipt["view_sha256"]:
            raise ValueError(f"DEV32 teacher {role} view changed")
        frame = pd.read_parquet(path)
        if len(frame) != EXPECTED_COUNTS[role] or not frame["role"].eq(role).all():
            raise ValueError(f"DEV32 teacher {role} view violates role boundary")
        frames.append(frame)
    tokens = [set(frame["sample_token"].astype(str)) for frame in frames]
    if any(tokens[i] & tokens[j] for i in range(3) for j in range(i)):
        raise ValueError("DEV32 teacher role views overlap")
    return receipt


class Dev32TeacherView:
    """Read-only role-filtered R_A5 teacher; a token outside the role is an error."""

    def __init__(self, receipt_path: Path, role: str, *, cache_size: int = 4) -> None:
        if role not in ROLES:
            raise ValueError("role must be exactly P, H or V")
        self.receipt = verify_crosswalk(receipt_path)
        self.role = role
        self.root = receipt_path.resolve().parent
        self.rows = pd.read_parquet(self.root / f"{role}_VIEW.parquet")
        self._lookup = {
            str(row.sample_token): row for row in self.rows.itertuples(index=False)
        }
        self._teacher = Path(self.receipt["source_teacher"])
        self._cache_size = cache_size
        self._cache: OrderedDict[str, dict[str, np.ndarray]] = OrderedDict()

    def __len__(self) -> int:
        return len(self.rows)

    def get(self, token: str) -> tuple[np.ndarray, np.ndarray]:
        """Return one exact [2,6,32,32] target/mask pair in the selected role."""
        try:
            row = self._lookup[str(token)]
        except KeyError as exc:
            raise KeyError(f"token is outside DEV32 teacher role {self.role}: {token}") from exc
        name = str(row.teacher_shard)
        stored = self._cache.get(name)
        if stored is None:
            with np.load(self._teacher / name, allow_pickle=False) as archive:
                stored = {key: archive[key] for key in archive.files}
            self._cache[name] = stored
            while len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)
        else:
            self._cache.move_to_end(name)
        local = int(row.teacher_local_row)
        if (
            int(stored["ordinals"][local]) != int(row.source_ordinal)
            or str(stored["tokens"][local]) != str(row.sample_token)
        ):
            raise ValueError("R_A5 teacher identity changed after crosswalk sealing")
        target = stored["relation_targets"][local]
        valid = stored["relation_valid"][local]
        if target.shape != RELATION_SHAPE or valid.shape != RELATION_SHAPE:
            raise ValueError("R_A5 teacher tensor shape changed")
        return target, valid

    def batch(self, tokens: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
        values = [self.get(token) for token in tokens]
        return np.stack([item[0] for item in values]), np.stack([item[1] for item in values])


def create_fold_view(
    receipt_path: Path,
    *,
    tokens: Sequence[str],
    role_id: str,
    output_dir: Path,
) -> dict[str, Any]:
    """Seal a new-fold training role from explicit tokens across historical roles.

    This is the only supported way to use a token historically assigned to H/V
    as P in a new nested fold.  The operation records both roles and never
    silently falls back from a requested token.
    """
    parent = verify_crosswalk(receipt_path)
    requested = [str(token) for token in tokens]
    if not role_id or not requested or len(requested) != len(set(requested)):
        raise ValueError("fold view requires a named role and unique nonempty tokens")
    source = pd.read_parquet(receipt_path.resolve().parent / "crosswalk.parquet")
    indexed = source.set_index("sample_token", drop=False)
    missing = sorted(set(requested) - set(indexed.index.astype(str)))
    if missing:
        raise KeyError(f"fold role contains tokens outside DEV32: {missing[:3]}")
    view = indexed.loc[requested].reset_index(drop=True)
    if view["sample_token"].astype(str).tolist() != requested:
        raise ValueError("fold role order changed during crosswalk selection")
    output_dir.mkdir(parents=True, exist_ok=False)
    path = output_dir / "VIEW.parquet"
    view.to_parquet(path, index=False)
    receipt = {
        "schema": "phase_ttc_dev32_r_a5_fold_teacher_view_v1",
        "status": "COMPLETE_VERIFIED",
        "role_id": role_id,
        "rows": len(view),
        "view_sha256": sha256(path),
        "ordered_token_sha256": canonical_sha256(requested),
        "historical_role_counts": {
            role: int(view["role"].eq(role).sum()) for role in ROLES
        },
        "parent_receipt_sha256": sha256(receipt_path),
        "parent_crosswalk_sha256": parent["crosswalk_sha256"],
        "source_teacher": parent["source_teacher"],
        "fit_id": "R_A5",
        "teacher_targets_frozen_row_local": True,
        "new_fold_role_not_historical_role": True,
        "ttc_labels_read": False,
        "test12_opened": False,
        "parent_conversion_opened_mixed_train40_shards": True,
        "cross_role_fallback": False,
    }
    _write_once(output_dir / "RECEIPT.json", receipt)
    return receipt


class Dev32FoldTeacherView:
    """Read a sealed explicit-token fold view, including new P assignments."""

    def __init__(self, receipt_path: Path, *, cache_size: int = 4) -> None:
        receipt = _read(receipt_path)
        root = receipt_path.resolve().parent
        path = root / "VIEW.parquet"
        if (
            receipt.get("schema") != "phase_ttc_dev32_r_a5_fold_teacher_view_v1"
            or receipt.get("status") != "COMPLETE_VERIFIED"
            or receipt.get("fit_id") != "R_A5"
            or receipt.get("ttc_labels_read") is not False
            or receipt.get("test12_opened") is not False
            or receipt.get("cross_role_fallback") is not False
            or sha256(path) != receipt.get("view_sha256")
        ):
            raise ValueError("DEV32 fold teacher view failed verification")
        self.receipt = receipt
        self.rows = pd.read_parquet(path)
        if len(self.rows) != int(receipt["rows"]):
            raise ValueError("DEV32 fold teacher row count changed")
        self._lookup = {
            str(row.sample_token): row for row in self.rows.itertuples(index=False)
        }
        self._teacher = Path(receipt["source_teacher"])
        self._cache_size = cache_size
        self._cache: OrderedDict[str, dict[str, np.ndarray]] = OrderedDict()

    def __len__(self) -> int:
        return len(self.rows)

    def get(self, token: str) -> tuple[np.ndarray, np.ndarray]:
        try:
            row = self._lookup[str(token)]
        except KeyError as exc:
            raise KeyError(f"token is outside sealed fold role: {token}") from exc
        name = str(row.teacher_shard)
        stored = self._cache.get(name)
        if stored is None:
            with np.load(self._teacher / name, allow_pickle=False) as archive:
                stored = {key: archive[key] for key in archive.files}
            self._cache[name] = stored
            while len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)
        else:
            self._cache.move_to_end(name)
        local = int(row.teacher_local_row)
        if (
            int(stored["ordinals"][local]) != int(row.source_ordinal)
            or str(stored["tokens"][local]) != str(row.sample_token)
        ):
            raise ValueError("R_A5 fold teacher identity changed")
        return stored["relation_targets"][local], stored["relation_valid"][local]

    def batch(self, tokens: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
        values = [self.get(token) for token in tokens]
        return np.stack([item[0] for item in values]), np.stack([item[1] for item in values])


def _cli() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build")
    for name in (
        "dev32_manifest", "role_metadata_dir", "source_inputs", "source_teacher",
        "r_a5_manifest", "output_dir",
    ):
        build.add_argument(f"--{name.replace('_', '-')}", type=Path, required=True)
    build.add_argument("--skip-teacher-hashes", action="store_true")
    verify = sub.add_parser("verify")
    verify.add_argument("receipt", type=Path)
    args = parser.parse_args()
    if args.command == "verify":
        print(json.dumps(verify_crosswalk(args.receipt), indent=2, sort_keys=True))
    else:
        print(json.dumps(build_crosswalk(
            dev32_manifest=args.dev32_manifest,
            role_metadata_dir=args.role_metadata_dir,
            source_inputs=args.source_inputs,
            source_teacher=args.source_teacher,
            r_a5_manifest=args.r_a5_manifest,
            output_dir=args.output_dir,
            verify_teacher_hashes=not args.skip_teacher_hashes,
        ), indent=2, sort_keys=True))


if __name__ == "__main__":
    _cli()
