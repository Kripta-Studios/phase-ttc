"""Train the fixed center detector and seal class-agnostic event-plane proposals."""

import argparse
import hashlib
import json
import math
import platform
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional


def block(inp: int, out: int, stride: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(inp, out, 3, stride, 1, bias=False), nn.BatchNorm2d(out), nn.SiLU()
    )


class CenterDetector(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.base = nn.Sequential(block(2, 16, 2), block(16, 32, 2), block(32, 32, 1))
        self.context = nn.Sequential(block(32, 48, 2), block(48, 48, 1))
        self.wide = nn.Sequential(block(48, 64, 2), block(64, 48, 1))
        self.head = nn.Sequential(block(128, 32, 1), nn.Conv2d(32, 5, 1))
        nn.init.constant_(self.head[-1].bias[0:1], -3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = self.base(x)
        context = self.context(base)
        wide = self.wide(context)
        return self.head(
            torch.cat(
                [
                    base,
                    functional.interpolate(context, size=base.shape[2:]),
                    functional.interpolate(wide, size=base.shape[2:]),
                ],
                1,
            )
        )


def targets(boxes: np.ndarray, mirrored: bool) -> np.ndarray:
    y = np.zeros((len(boxes), 5, 45, 80), np.float32)
    for i, frame in enumerate(boxes):
        for x1, y1, x2, y2 in frame:
            if x2 <= x1 or y2 <= y1:
                continue
            if mirrored:
                x1, x2 = 1279 - x2, 1279 - x1
            cx, cy = (x1 + x2) / 32, (y1 + y2) / 32
            ix, iy = int(np.clip(cx, 0, 79)), int(np.clip(cy, 0, 44))
            y[i, :, iy, ix] = (
                1,
                cx - ix,
                cy - iy,
                math.log((x2 - x1) / 16),
                math.log((y2 - y1) / 16),
            )
    return y


def loss_map(pred: torch.Tensor, truth: torch.Tensor) -> torch.Tensor:
    center = truth[:, 0]
    logits = pred[:, 0].float()
    prob = logits.sigmoid()
    focal = functional.binary_cross_entropy_with_logits(logits, center, reduction="none")
    focal = focal * (prob - center).square()
    reg = functional.smooth_l1_loss(pred[:, 1:].float(), truth[:, 1:], reduction="none")
    return (focal.sum() + (reg * center[:, None]).sum()) / center.sum().clamp_min(1)


def decode(pred: torch.Tensor) -> list[list[list[float]]]:
    p = pred.float()
    scores = p[:, :1].sigmoid()
    peaks = scores == functional.max_pool2d(scores, 3, 1, 1)
    score, idx = scores.masked_fill(~peaks, -1).flatten(1).topk(32)
    offsets = p[:, 1:].flatten(2).gather(2, idx[:, None].expand(-1, 4, -1))
    cx = ((idx % 80) + offsets[:, 0]) * 16
    cy = ((idx // 80) + offsets[:, 1]) * 16
    w, h = (offsets[:, 2:].clamp(-4, 5).exp() * 8).unbind(1)
    return (
        torch.stack(
            [
                (cx - w).clamp(0, 1279),
                (cy - h).clamp(0, 719),
                (cx + w).clamp(0, 1279),
                (cy + h).clamp(0, 719),
                score,
            ],
            -1,
        )
        .cpu()
        .tolist()
    )


def run(cache: Path, out: Path, device: torch.device, smoke: bool) -> None:
    torch.manual_seed(20261129)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    train = sorted((cache / "train").glob("*.npz"))
    panel = sorted((cache / "panel").glob("*.npz"))
    if len(train) != 12 or len(panel) != 20:
        raise ValueError(f"incomplete cache ({len(train)}, {len(panel)})")
    images, normal, mirrored = [], [], []
    for path in train:
        with np.load(path) as f:
            images.append(f["images"])
            normal.append(targets(f["boxes"], False))
            mirrored.append(targets(f["boxes"], True))
    x = torch.from_numpy(np.concatenate(images)).to(device)
    y = torch.from_numpy(np.concatenate(normal)).to(device)
    ym = torch.from_numpy(np.concatenate(mirrored)).to(device)
    del images, normal, mirrored
    model = CenterDetector().to(device=device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 30)
    start = time.monotonic()
    hist = []
    for epoch in range(1 if smoke else 30):
        losses = []
        for ids in torch.randperm(len(x), device=device).split(32):
            flip = torch.rand(len(ids), device=device) < 0.5
            batch = x[ids]
            batch = torch.where(flip[:, None, None, None], batch.flip(-1), batch).float() / 255
            truth = torch.where(flip[:, None, None, None], ym[ids], y[ids])
            opt.zero_grad(set_to_none=True)
            with torch.autocast(
                device.type,
                dtype=torch.bfloat16,
                enabled=device.type == "cuda" and torch.cuda.is_bf16_supported(),
            ):
                pred = model(batch.contiguous(memory_format=torch.channels_last))
            loss = loss_map(pred, truth)
            loss.backward()
            opt.step()
            losses.append(loss.detach())
            if smoke:
                break
        hist.append(float(torch.stack(losses).mean()))
        if not math.isfinite(hist[-1]):
            raise ValueError("nonfinite training loss")
        print(epoch + 1, hist[-1], round(time.monotonic() - start, 1), flush=True)
        scheduler.step()
    out.mkdir(parents=True, exist_ok=True)
    model.eval()
    proposals = {}
    with torch.inference_mode():
        for path in panel:
            with np.load(path) as f:
                frames = torch.from_numpy(f["images"]).to(device).float() / 255
                decoded = decode(model(frames.contiguous(memory_format=torch.channels_last)))
                proposals[path.stem] = {
                    str(t): [b for b in boxes if b[2] > b[0] and b[3] > b[1] and b[4] >= 0]
                    for t, boxes in zip(f["times"], decoded, strict=True)
                }
    torch.save(model.state_dict(), out / "model.pt")
    payload = json.dumps(proposals, allow_nan=False, separators=(",", ":")).encode()
    (out / "proposals.json").write_bytes(payload)
    metadata = dict(
        seed=20261129,
        train_rows=len(x),
        epochs=len(hist),
        loss=hist,
        smoke=smoke,
        seconds=time.monotonic() - start,
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        python=platform.python_version(),
        device=torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
        peak_bytes=torch.cuda.max_memory_allocated() if device.type == "cuda" else None,
        proposals_sha256=hashlib.sha256(payload).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        input_sha256={
            str(p.relative_to(cache)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in train + panel
        },
    )
    (out / "training.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run(args.cache, args.out, torch.device(args.device), args.smoke)
