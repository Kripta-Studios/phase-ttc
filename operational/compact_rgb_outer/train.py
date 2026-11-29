"""Train fixed five-fold compact RGB and geometry-only phase models."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from operational.compact_rgb_outer.model import PhaseModel
from operational.compact_rgb_outer.verify import verify_bundle
from operational.phase_geometry import metrics


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fit_predict(
    images: torch.Tensor,
    geometry: torch.Tensor,
    target: torch.Tensor,
    train_rows: np.ndarray,
    held_rows: np.ndarray,
    rgb: bool,
    config: dict[str, Any],
    device: torch.device,
) -> tuple[np.ndarray, dict[str, torch.Tensor]]:
    """Fit one fixed arm and infer held rows without indexing held truth."""
    seed = int(config["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    model = PhaseModel(rgb=rgb).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"]
    )
    loss_fn = nn.HuberLoss(delta=config["huber_delta"])
    generator = torch.Generator().manual_seed(seed)
    train_index = torch.as_tensor(train_rows, dtype=torch.long, device=device)
    held_index = torch.as_tensor(held_rows, dtype=torch.long, device=device)
    batch_size = int(config["batch_size"])
    model.train()
    for _ in range(int(config["epochs"])):
        order = torch.randperm(len(train_rows), generator=generator)
        for begin in range(0, len(order), batch_size):
            selected = train_index[order[begin : begin + batch_size].to(device)]
            pixels = images[selected] if rgb else torch.empty((len(selected), 0), device=device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(pixels, geometry[selected]), target[selected])
            loss.backward()
            optimizer.step()
    model.eval()
    output = []
    with torch.inference_mode():
        for begin in range(0, len(held_index), batch_size):
            selected = held_index[begin : begin + batch_size]
            pixels = images[selected] if rgb else torch.empty((len(selected), 0), device=device)
            output.append(model(pixels, geometry[selected]).cpu().numpy())
    return np.concatenate(output), model.state_dict()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--inputs-dir", type=Path, required=True)
    parser.add_argument("--preparation-receipt", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--geometry-inputs", type=Path, required=True)
    parser.add_argument("--s7-predictions", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--folds", type=int, nargs="*")
    args = parser.parse_args()
    protocol_hash = sha256(args.protocol)
    if protocol_hash != args.protocol_sha256.lower():
        raise ValueError("protocol hash mismatch")
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    if protocol.get("status") != "FROZEN_BEFORE_TRAINING_AND_SCORING":
        raise ValueError("protocol not frozen")
    chain = verify_bundle(
        args.protocol,
        args.preparation_receipt,
        args.inputs_dir,
        args.manifest,
        args.geometry_inputs,
        args.s7_predictions,
    )
    receipt_path = args.inputs_dir / "RECEIPT.json"
    receipt = chain["receipt"]
    with np.load(args.inputs_dir / "metadata.npz", allow_pickle=False) as archive:
        tokens = archive["sample_token"].astype(str)
        groups = archive["sequence_id"].astype(str)
        folds = np.asarray(archive["fold"], dtype=np.int64)
        geometry = archive["geometry"].astype(np.float32)
    images = np.load(args.inputs_dir / "images_uint8.npy", mmap_mode="r")
    with np.load(args.s7_predictions, allow_pickle=False) as archive:
        source_tokens = archive["sample_token"].astype(str)
        truth = archive["truth_ttc"].astype(np.float64)
    if not np.array_equal(tokens, source_tokens[: len(tokens)]):
        raise ValueError("target identity mismatch")
    target = metrics.ttc_to_phase(truth[: len(tokens)]).astype(np.float32)
    if not np.isfinite(geometry).all() or not np.isfinite(target).all():
        raise ValueError("non-finite inputs")
    device = torch.device(args.device)
    image_tensor = torch.from_numpy(images).to(device)
    geometry_tensor = torch.from_numpy(geometry).to(device)
    target_tensor = torch.from_numpy(target).to(device)
    selected_folds = args.folds if args.folds is not None else list(range(5))
    rgb_oof = np.full(len(tokens), np.nan)
    geometry_oof = np.full(len(tokens), np.nan)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model_rows = {}
    started = time.perf_counter()
    for fold in selected_folds:
        train_rows, held_rows = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
        train_groups, held_groups = set(groups[train_rows]), set(groups[held_rows])
        if set(folds[train_rows]) & {fold} or not len(held_rows) or train_groups & held_groups:
            raise ValueError("fold leakage, traversal overlap, or empty fold")
        for arm, rgb in (("geometry", False), ("rgb_geometry", True)):
            prediction, state = fit_predict(
                image_tensor,
                geometry_tensor,
                target_tensor,
                train_rows,
                held_rows,
                rgb,
                protocol["training"],
                device,
            )
            (rgb_oof if rgb else geometry_oof)[held_rows] = prediction
            torch.save(state, args.output_dir / f"{arm}_F{fold}.state.pt")
        model_rows[str(fold)] = {
            "train": len(train_rows),
            "eval": len(held_rows),
            "train_sequences": len(train_groups),
            "eval_sequences": len(held_groups),
        }
    oof_path = args.output_dir / "OOF_PHASE.npz"
    np.savez_compressed(
        oof_path,
        sample_token=tokens,
        fold=folds,
        rgb_geometry_phase=rgb_oof,
        geometry_phase=geometry_oof,
    )
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown"
    output_hashes = {"OOF_PHASE.npz": sha256(oof_path)}
    for path in sorted(args.output_dir.glob("*.state.pt")):
        output_hashes[path.name] = sha256(path)
    result = {
        "schema": "phase_ttc_compact_rgb_training_v1",
        "status": "COMPLETE" if len(selected_folds) == 5 else "SMOKE_COMPLETE",
        "rows": len(tokens),
        "folds": model_rows,
        "elapsed_s": time.perf_counter() - started,
        "device": str(device),
        "input_receipt": receipt,
        "input_receipt_sha256": sha256(receipt_path),
        "protocol_sha256": protocol_hash,
        "sources_sha256": {
            "train.py": sha256(Path(__file__)),
            "model.py": sha256(Path(__file__).with_name("model.py")),
            "s7_predictions": sha256(args.s7_predictions),
        },
        "preparation_receipt_sha256": sha256(args.preparation_receipt),
        "outputs_sha256": output_hashes,
        "seed": protocol["training"]["seed"],
        "torch_version": torch.__version__,
        "git_commit": commit,
        "test12_opened": False,
    }
    (args.output_dir / "TRAINING.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
