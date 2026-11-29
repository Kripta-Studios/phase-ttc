"""Build causal, per-sequence event raster caches for the supervised detector."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from e_jepa_ttc.data.eap import EAPEventReader

ROWS, COLS = 180, 320


def raster(packet: dict[str, np.ndarray]) -> np.ndarray:
    x = np.asarray(packet["x"], dtype=np.int64) // 4
    y = np.asarray(packet["y"], dtype=np.int64) // 4
    if ((x < 0) | (x >= COLS) | (y < 0) | (y >= ROWS)).any():
        raise ValueError("unexpected event-plane resolution")
    index = ((packet["p"] > 0).astype(np.int64) * ROWS + y) * COLS + x
    counts = np.bincount(index, minlength=2 * ROWS * COLS).reshape(2, ROWS, COLS)
    return np.clip(np.log1p(counts) * 40.0, 0, 255).astype(np.uint8)


def extract(job: tuple) -> str:
    root, dest, seq, times, ends, boxes = job
    output = dest / f"{seq}.npz"
    max_boxes = max([0] + [len(b) for b in boxes])
    targets = np.zeros((len(times), max_boxes, 4), np.float32)
    for i, frame_boxes in enumerate(boxes):
        if len(frame_boxes):
            targets[i, : len(frame_boxes)] = frame_boxes
    if output.exists():
        with np.load(output) as existing:
            if not np.array_equal(existing["boxes"], targets):
                raise ValueError("existing cache box labels differ from the extraction inputs")
            if not np.array_equal(existing["times"], times) or not np.array_equal(
                existing["ends"], ends
            ):
                raise ValueError("existing cache calendar mismatch")
        return seq
    images = np.empty((len(times), 2, ROWS, COLS), dtype=np.uint8)
    with EAPEventReader(root / "data/train" / seq / "events.h5") as reader:
        for i, end in enumerate(ends):
            end = int(end) // 1000 * 1000
            images[i] = raster(reader.read_window(max(0, end - 40_000), end))
    dest.mkdir(parents=True, exist_ok=True)
    part = output.with_suffix(".part.npz")
    np.savez_compressed(part, images=images, boxes=targets, times=times, ends=ends)
    part.replace(output)
    return seq


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--eap", required=True, type=Path)
    p.add_argument("--garl", required=True, type=Path)
    p.add_argument("--cache", required=True, type=Path)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    partition = json.loads(Path("docs/sota_20261121/detector/PARTITION.json").read_text())
    train = set(partition["pilot_sequence_ids"])
    panel = json.loads(
        Path("artifacts/sota_20261121/detector/track_followup_dev20/tokens.json").read_text()
    )["calendar"]
    if (
        len(train) != 12
        or set(panel) & train
        or train | set(panel) != set(partition["development_sequence_ids"])
    ):
        raise ValueError("partition mismatch")
    df = pd.read_parquet(
        args.garl / "data/train.parquet",
        columns=["sequence_id", "timestamp_us", "boxes_xyxy", "event_windows_us"],
        filters=[("sequence_id", "in", sorted(train))],
    )
    jobs = []
    for seq, group in df.groupby("sequence_id", sort=True):
        ticks = np.sort(group.timestamp_us.unique())
        ticks = ticks[np.linspace(0, len(ticks) - 1, min(200, len(ticks)), dtype=int)]
        selected = group[group.timestamp_us.isin(ticks)].groupby("timestamp_us", sort=True)
        ends, targets = [], []
        for _, tick in selected:
            clocks = {int(v[-1][1]) for v in tick.event_windows_us}
            if len(clocks) != 1:
                raise ValueError("ambiguous clock")
            ends.append(clocks.pop())
            targets.append(np.stack([b[-1] for b in tick.boxes_xyxy]))
        jobs.append((args.eap, args.cache / "train", seq, ticks, ends, targets))
    for seq, clip in sorted(panel.items()):
        ticks, ends = zip(*clip, strict=True)
        jobs.append((args.eap, args.cache / "panel", seq, ticks, ends, [[] for _ in ticks]))
    with ProcessPoolExecutor(args.workers) as pool:
        for seq in pool.map(extract, jobs):
            print(seq, flush=True)


if __name__ == "__main__":
    main()
