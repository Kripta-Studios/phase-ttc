"""Train the preregistered affine/Iou event-detector candidate."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional

from operational.event_detector226.train import CenterDetector, decode

SEED = 20261129
EPOCHS = 30
IOU_WEIGHT = 2.0
SCALE_LOW = 0.85
SCALE_HIGH = 1.15
TRANSLATE_RASTER_PX = 8.0


def affine_batch(
    images: torch.Tensor, boxes: torch.Tensor, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply the sealed flip/scale/translation policy to images and native boxes."""
    count, _, height, width = images.shape
    device = images.device
    scale = torch.empty(count, device=device).uniform_(
        SCALE_LOW, SCALE_HIGH, generator=generator
    )
    tx = torch.empty(count, device=device).uniform_(
        -TRANSLATE_RASTER_PX, TRANSLATE_RASTER_PX, generator=generator
    )
    ty = torch.empty(count, device=device).uniform_(
        -TRANSLATE_RASTER_PX, TRANSLATE_RASTER_PX, generator=generator
    )
    flip = torch.rand(count, device=device, generator=generator) < 0.5
    signed_scale = torch.where(flip, -scale, scale)
    theta = torch.zeros(count, 2, 3, device=device)
    theta[:, 0, 0] = 1.0 / signed_scale
    theta[:, 1, 1] = 1.0 / scale
    theta[:, 0, 2] = -2.0 * tx / (width * signed_scale)
    theta[:, 1, 2] = -2.0 * ty / (height * scale)
    grid = functional.affine_grid(theta, images.shape, align_corners=False)
    transformed = functional.grid_sample(
        images.float() / 255.0, grid, mode="bilinear", padding_mode="zeros", align_corners=False
    )
    result = boxes.clone().float()
    x1, y1, x2, y2 = result.unbind(-1)
    native_tx, native_ty = tx[:, None] * 4.0, ty[:, None] * 4.0
    normal_x1 = x1 * scale[:, None] + native_tx
    normal_x2 = x2 * scale[:, None] + native_tx
    flipped_x1 = 1279.0 - x2 * scale[:, None] + native_tx
    flipped_x2 = 1279.0 - x1 * scale[:, None] + native_tx
    result[..., 0] = torch.where(flip[:, None], flipped_x1, normal_x1).clamp(0, 1279)
    result[..., 2] = torch.where(flip[:, None], flipped_x2, normal_x2).clamp(0, 1279)
    result[..., 1] = (y1 * scale[:, None] + native_ty).clamp(0, 719)
    result[..., 3] = (y2 * scale[:, None] + native_ty).clamp(0, 719)
    return transformed, result


def target_tensor(boxes: torch.Tensor) -> torch.Tensor:
    """Encode transformed native boxes on the detector's stride-16 map."""
    truth = torch.zeros(len(boxes), 5, 45, 80, device=boxes.device)
    x1, y1, x2, y2 = boxes.unbind(-1)
    valid = (x2 > x1) & (y2 > y1)
    batch, slot = valid.nonzero(as_tuple=True)
    if not len(batch):
        return truth
    cx = (x1[batch, slot] + x2[batch, slot]) / 32.0
    cy = (y1[batch, slot] + y2[batch, slot]) / 32.0
    ix = cx.clamp(0, 79).long()
    iy = cy.clamp(0, 44).long()
    values = torch.stack(
        (
            torch.ones_like(cx),
            cx - ix,
            cy - iy,
            torch.log((x2[batch, slot] - x1[batch, slot]) / 16.0),
            torch.log((y2[batch, slot] - y1[batch, slot]) / 16.0),
        ),
        1,
    )
    truth[batch, :, iy, ix] = values
    return truth


def loss_map(pred: torch.Tensor, truth: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
    """Original detector objective plus sealed positive-center box IoU supervision."""
    center = truth[:, 0]
    logits = pred[:, 0].float()
    prob = logits.sigmoid()
    focal = functional.binary_cross_entropy_with_logits(logits, center, reduction="none")
    focal = (focal * (prob - center).square()).sum()
    reg = functional.smooth_l1_loss(pred[:, 1:].float(), truth[:, 1:], reduction="none")
    reg = (reg * center[:, None]).sum()
    positive = center.bool()
    if positive.any():
        locations = positive.nonzero()
        batch, iy, ix = locations.unbind(1)
        pp, tt = pred[batch, 1:, iy, ix].float(), truth[batch, 1:, iy, ix]

        def corners(values: torch.Tensor) -> torch.Tensor:
            cx = (ix.float() + values[:, 0]) * 16.0
            cy = (iy.float() + values[:, 1]) * 16.0
            half_w = values[:, 2].clamp(-4, 5).exp() * 8.0
            half_h = values[:, 3].clamp(-4, 5).exp() * 8.0
            return torch.stack((cx - half_w, cy - half_h, cx + half_w, cy + half_h), 1)

        pbox, tbox = corners(pp), corners(tt)
        lt, rb = torch.maximum(pbox[:, :2], tbox[:, :2]), torch.minimum(pbox[:, 2:], tbox[:, 2:])
        inter = (rb - lt).clamp_min(0).prod(1)
        parea = (pbox[:, 2:] - pbox[:, :2]).prod(1)
        tarea = (tbox[:, 2:] - tbox[:, :2]).prod(1)
        iou_loss = (1.0 - inter / (parea + tarea - inter).clamp_min(1e-6)).sum()
    else:
        iou_loss = pred.sum() * 0.0
    denominator = center.sum().clamp_min(1)
    total = (focal + reg + IOU_WEIGHT * iou_loss) / denominator
    return total, {
        "focal": float((focal / denominator).detach()),
        "regression": float((reg / denominator).detach()),
        "iou": float((iou_loss / denominator).detach()),
    }


def run(cache: Path, out: Path, device: torch.device, smoke: bool) -> None:
    if out.exists():
        raise FileExistsError("choose a new candidate output directory")
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    train = sorted((cache / "train").glob("*.npz"))
    panel = sorted((cache / "panel").glob("*.npz"))
    if len(train) != 12 or len(panel) != 20:
        raise ValueError(f"incomplete cache ({len(train)}, {len(panel)})")
    images, boxes = [], []
    for path in train:
        with np.load(path) as values:
            images.append(values["images"])
            boxes.append(values["boxes"])
    x = torch.from_numpy(np.concatenate(images)).to(device)
    max_boxes = max(value.shape[1] for value in boxes)
    padded = np.zeros((sum(len(value) for value in boxes), max_boxes, 4), np.float32)
    offset = 0
    for value in boxes:
        padded[offset : offset + len(value), : value.shape[1]] = value
        offset += len(value)
    b = torch.from_numpy(padded).to(device)
    model = CenterDetector().to(device=device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
    generator = torch.Generator(device=device).manual_seed(SEED)
    history: list[dict[str, float]] = []
    started = time.monotonic()
    for epoch in range(1 if smoke else EPOCHS):
        rows = []
        for ids in torch.randperm(len(x), device=device, generator=generator).split(32):
            batch, transformed_boxes = affine_batch(x[ids], b[ids], generator)
            truth = target_tensor(transformed_boxes)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(
                device.type,
                dtype=torch.bfloat16,
                enabled=device.type == "cuda" and torch.cuda.is_bf16_supported(),
            ):
                pred = model(batch.contiguous(memory_format=torch.channels_last))
            loss, components = loss_map(pred, truth)
            loss.backward()
            opt.step()
            rows.append({"total": float(loss.detach()), **components})
            if smoke:
                break
        summary = {key: float(np.mean([row[key] for row in rows])) for key in rows[0]}
        if not all(math.isfinite(value) for value in summary.values()):
            raise ValueError("nonfinite training loss")
        history.append(summary)
        print(epoch + 1, summary, round(time.monotonic() - started, 1), flush=True)
        scheduler.step()
    model.eval()
    proposals: dict[str, dict[str, list[list[float]]]] = {}
    with torch.inference_mode():
        for path in panel:
            with np.load(path) as values:
                frames = torch.from_numpy(values["images"]).to(device).float() / 255.0
                decoded = decode(model(frames.contiguous(memory_format=torch.channels_last)))
                proposals[path.stem] = {
                    str(t): [row for row in decoded_rows if row[2] > row[0] and row[3] > row[1]]
                    for t, decoded_rows in zip(values["times"], decoded, strict=True)
                }
    out.mkdir(parents=True)
    torch.save(model.state_dict(), out / "model.pt")
    payload = json.dumps(proposals, allow_nan=False, separators=(",", ":")).encode()
    (out / "proposals.json").write_bytes(payload)
    metadata = {
        "schema": "phase_ttc_event_detector_aug_training_v1",
        "seed": SEED,
        "train_rows": len(x),
        "epochs": len(history),
        "history": history,
        "smoke": smoke,
        "seconds": time.monotonic() - started,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "python": platform.python_version(),
        "device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
        "peak_bytes": torch.cuda.max_memory_allocated() if device.type == "cuda" else None,
        "method": {
            "scale": [SCALE_LOW, SCALE_HIGH],
            "translate_raster_px": TRANSLATE_RASTER_PX,
            "flip_probability": 0.5,
            "iou_weight": IOU_WEIGHT,
        },
        "proposals_sha256": hashlib.sha256(payload).hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "input_sha256": {
            str(path.relative_to(cache)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in train + panel
        },
    }
    (out / "training.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run(args.cache, args.out, torch.device(args.device), args.smoke)
