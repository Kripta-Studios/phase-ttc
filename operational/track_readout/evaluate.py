"""Evaluate a fixed causal readout of released RGB and geometry predictions."""

import argparse
import hashlib
import json
import math
import runpy
import zipfile
from collections import deque
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd

from operational.phase_geometry import metrics
from operational.phase_geometry.data import FILES


def digest(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def valid(ttc: float) -> bool:
    return math.isfinite(ttc) and (ttc < 0 or ttc > 0.1)


class TrackReadout:
    """One stream per track. Feed original upstream predictions in time order."""

    def __init__(self) -> None:
        self.history: deque[tuple[int, float]] = deque()

    def update(self, timestamp_us: int, current: float) -> tuple[float, bool]:
        if self.history and timestamp_us <= self.history[-1][0]:
            raise ValueError("timestamps must increase within a track")
        while self.history and timestamp_us - self.history[0][0] > 400_000:
            self.history.popleft()
        earlier = [t - (timestamp_us - tick) / 1e6 for tick, t in self.history if valid(t)]
        self.history.append((timestamp_us, current))
        phases = [-math.log1p(-0.1 / t) for t in earlier if valid(t)]
        if len(phases) < 2 or not valid(current):
            return current, False
        phases.append(-math.log1p(-0.1 / current))
        phase = float(np.median(phases))
        return (0.1 / -math.expm1(-phase) if phase else 60.0), True


def selected_predictions(path: Path, tokens: pd.Series) -> np.ndarray:
    with np.load(path, allow_pickle=False) as archive:
        index = pd.Index(archive["sample_token"].astype(str))
    positions = index.get_indexer(tokens)
    if min(positions) < 0 or not tokens.is_unique:
        raise ValueError("missing or duplicate query")
    order = np.argsort(positions)
    sorted_pos = positions[order]
    output = np.empty(len(order))
    with zipfile.ZipFile(path) as archive, archive.open("baseline_ttc.npy") as stream:
        version = np.lib.format.read_magic(stream)
        reader = {
            (1, 0): np.lib.format.read_array_header_1_0,
            (2, 0): np.lib.format.read_array_header_2_0,
        }[version]
        shape, _, dtype = reader(stream)
        if shape != (len(index),) or dtype.kind != "f":
            raise ValueError("unexpected baseline layout")
        start = stream.tell()
        for group in np.split(np.arange(len(order)), np.flatnonzero(np.diff(sorted_pos) != 1) + 1):
            stream.seek(start + int(sorted_pos[group[0]]) * dtype.itemsize)
            output[order[group]] = np.frombuffer(stream.read(len(group) * dtype.itemsize), dtype)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path, required=True)
    args = parser.parse_args()
    docs = Path("docs/sota_20261121/track_readout")
    partition = json.loads((docs.parent / "detector/PARTITION.json").read_text())
    ids = partition["development_sequence_ids"]
    if len(set(ids)) != 32 or set(ids) & set(partition["sealed_sequence_ids"]):
        raise ValueError("unexpected partition")
    filters = [("sequence_id", "in", ids)]
    frame = pd.read_parquet(
        args.dataset / "data/train.parquet",
        filters=filters,
        columns=["sample_token", "sequence_id", "track_id", "timestamp_us"],
    )
    frame = frame.sort_values(["sequence_id", "track_id", "timestamp_us"]).reset_index(drop=True)
    if frame.isna().any().any() or set(frame.sequence_id) != set(ids):
        raise ValueError("incomplete development metadata")
    source = Path("artifacts/sota_20261121/test_candidate/OOF_PREDICTIONS.npz")
    source_hash = digest(source)
    if source_hash != "be89eef266cc0e19376f40f697177bfc6ca8d7e766cc469493ec26565e71deb3":
        raise ValueError("unexpected upstream archive")
    base = selected_predictions(source, frame.sample_token)
    pred, used = base.copy(), np.zeros(len(base), bool)
    for _, group in frame.groupby(["sequence_id", "track_id"], sort=False):
        readout = TrackReadout()
        for i, tick in group.timestamp_us.items():
            pred[i], used[i] = readout.update(int(tick), float(base[int(i)]))
    archive = Path("artifacts/sota_20261121/track_readout/predictions.npz")
    archive.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        archive,
        sample_token=frame.sample_token.to_numpy(dtype=str),
        sequence_id=frame.sequence_id.to_numpy(dtype=str),
        baseline=base,
        candidate=pred,
        used_history=used,
    )
    prediction_hash = digest(archive)
    truth_frame = pd.read_parquet(
        args.dataset / "annotations/train.parquet",
        filters=filters,
        columns=["sample_token", "sequence_id", "ttc"],
    )
    aligned = frame.merge(truth_frame, on=["sample_token", "sequence_id"], validate="one_to_one")
    if not np.array_equal(aligned.sample_token, frame.sample_token):
        raise ValueError("annotation coverage or order mismatch")
    truth = aligned.ttc.to_numpy()
    spec = FILES["official_scorer"]
    score = args.benchmark / spec["path"]
    if digest(score) != spec["sha256"]:
        raise ValueError("unexpected official scorer")
    official = ModuleType("garl_ttc_official_score")
    vars(official).update(runpy.run_path(str(score)))
    results = {}
    distributions = []
    draws = np.random.default_rng(20261129).integers(0, len(ids), (10_000, len(ids)))
    sequence = frame.sequence_id.to_numpy()
    for name, values in (("baseline", base), ("candidate", pred)):
        if metrics.official_check(official, truth, values) > 1e-8:
            raise ValueError("official scorer mismatch")
        mid = metrics.row_mid(truth, values)
        sums, counts, _ = metrics.cluster_sums(mid, metrics.band_index(truth), sequence)
        distributions.append((sums[draws].sum(1) / counts[draws].sum(1)) @ metrics.WEIGHT_VECTOR)
        results[name] = dict(
            metrics.summarize(truth, values),
            mae=float(np.mean(abs(truth - values))),
            failures=int(metrics.failed(values).sum()),
        )
    ci = np.quantile(distributions[1] - distributions[0], [0.025, 0.975])
    a, b = results["baseline"], results["candidate"]
    results.update(
        delta=b["overall_MiD"] - a["overall_MiD"],
        ci95=ci.tolist(),
        passed=bool(
            ci[1] < -2 and b["invalid_mid"] <= a["invalid_mid"] and b["failures"] <= a["failures"]
        ),
        used_history=int(used.sum()),
        source_sha256=source_hash,
        predictions_sha256=prediction_hash,
        sequences={
            key: {
                name: metrics.summarize(truth[ix], arr[ix])
                for name, arr in (("baseline", base), ("candidate", pred))
            }
            for key, ix in frame.groupby("sequence_id").indices.items()
        },
    )
    (docs / "RESULTS.json").write_text(json.dumps(metrics.json_safe(results), indent=2) + "\n")
    print({k: v for k, v in results.items() if k != "sequences"})


if __name__ == "__main__":
    main()
