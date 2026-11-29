"""Materialize a bounded real-RGB dev32 role from raw eAP TAR members."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from e_jepa_ttc.rgb_port.data import TarFrameReader, decode_query

from .pilot import _folds, _read_role_rows, _select_pilot_rows, sha256


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--partition", type=Path, required=True)
    parser.add_argument("--role-rows", type=Path, action="append", required=True)
    parser.add_argument("--eap-root", type=Path, required=True)
    parser.add_argument("--outer-fold", type=int, default=0)
    parser.add_argument("--inner-fold", type=int, default=2)
    parser.add_argument("--rows", type=int, default=2, choices=range(1, 33))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    partition = json.loads(args.partition.read_text(encoding="utf-8"))
    blocks = _folds(protocol)
    development = set(map(str, partition["development_sequence_ids"]))
    sealed = set(map(str, partition["sealed_sequence_ids"]))
    outer = blocks[args.outer_fold] & development
    inner = blocks[args.inner_fold] & development
    train = development - outer - inner
    historical_p = set().union(*(blocks[index] for index in (2, 3, 4)))
    chosen = _select_pilot_rows(
        _read_role_rows(args.role_rows, train),
        count=args.rows,
        new_sequences=train - historical_p,
    )
    if set(chosen["sequence_id"].astype(str)) & (outer | inner | sealed):
        raise RuntimeError("excluded sequence reached real materialization")
    started = time.perf_counter()
    reader = TarFrameReader(args.eap_root, max_open=4)
    try:
        records = [
            decode_query(row, eap_root=args.eap_root, reader=reader)
            for row in chosen.to_dict("records")
        ]
    finally:
        reader.close()
    args.output_dir.mkdir(parents=True)
    payload = args.output_dir / "REAL_RGB.npz"
    np.savez_compressed(
        payload,
        rgb=np.stack([record["rgb"] for record in records]),
        rgb_uint8=np.stack([record["rgb_uint8"] for record in records]),
        delta_t_s=np.stack([record["delta_t_s"] for record in records]),
        boxes_xyxy=np.stack([record["boxes_in_crop_xyxy"] for record in records]),
        roi_xyxy=np.stack([record["roi_xyxy"] for record in records]),
        visible_heights_px=np.stack(
            [record["visible_heights_px"] for record in records]
        ),
        target_ttc=chosen["target_ttc"].to_numpy(np.float32),
        sample_token=chosen["sample_token"].astype(str).to_numpy(),
        sequence_id=chosen["sequence_id"].astype(str).to_numpy(),
        track_id=chosen["track_id"].astype(str).to_numpy(),
    )
    result = {
        "schema": "phase_ttc_dev32_outer_real_rgb_materialization_v1",
        "status": "COMPLETE",
        "rows": len(records),
        "tokens": chosen["sample_token"].astype(str).tolist(),
        "sequences": sorted(set(chosen["sequence_id"].astype(str))),
        "outer_fold": args.outer_fold,
        "inner_fold": args.inner_fold,
        "train_sequences": sorted(train),
        "excluded_sequences": sorted(outer | inner | sealed),
        "test_rows_opened": 0,
        "learned_cache_opened": False,
        "raw_tar_members_decoded": 2 * len(records),
        "wall_seconds": time.perf_counter() - started,
        "payload_bytes": payload.stat().st_size,
        "payload_sha256": sha256(payload),
        "rgb_tensor_sha256": hashlib.sha256(
            np.stack([record["rgb_uint8"] for record in records]).tobytes()
        ).hexdigest(),
        "sources": {str(path): sha256(path) for path in args.role_rows},
    }
    receipt = args.output_dir / "RECEIPT.json"
    receipt.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
