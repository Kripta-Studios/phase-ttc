"""Plot the two latency boundaries from the three measured full-panel replays."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def plot(directory: Path, output: Path, uncertainty: Path | None = None) -> None:
    """Render empirical distributions and verify they reproduce measured p95s."""
    files = ["COMBINED_EVENT_OPTIMIZED_MEASUREMENT.json"] + [
        f"COMBINED_EVENT_OPTIMIZED_REPEAT_{i}.json" for i in (2, 3)
    ]
    runs = [json.loads((directory / filename).read_bytes()) for filename in files]
    ticks = [(r["sequence_id"], r["now_us"]) for r in runs[0]["rows"]]
    if len(set(ticks)) != 160:
        raise ValueError("Expected the 160 scored replay instants")
    sequences = np.asarray([s for s, _ in ticks])
    groups = [np.flatnonzero(sequences == s) for s in np.unique(sequences)]
    if len(groups) != 20 or any(len(group) != 8 for group in groups):
        raise ValueError("Expected eight scored instants per development sequence")
    draws = np.random.default_rng(20261129).integers(0, 20, (10000, 20))
    resampled_rows = np.stack(groups)[draws].reshape(len(draws), -1)
    summaries = {}
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained", sharey=True)
    y = 100 * np.arange(1, len(ticks) + 1) / len(ticks)
    for ax, field, title in zip(
        axes,
        ["inputs_ready_to_emission_ms", "archive_to_emission_ms"],
        ["Paquete en RAM → salida", "Lectura HDF5 → salida"],
        strict=True,
    ):
        for i, (run, color) in enumerate(zip(runs, ["#204a75", "#b45309", "#117766"], strict=True)):
            rows = run["rows"]
            if [(r["sequence_id"], r["now_us"]) for r in rows] != ticks:
                raise ValueError("Replays have different panel ordering")
            observed = np.asarray([row[field] for row in rows])
            values = np.sort(observed)
            p95 = np.percentile(values, 95)
            if not np.isclose(p95, run["summary"][field]["p95"]):
                raise ValueError("Published p95 differs from empirical quantile")
            if uncertainty is not None:
                boot = np.percentile(observed[resampled_rows], 95, axis=1)
                summaries.setdefault(files[i], {})[field] = {
                    "p95_ms": float(p95),
                    "sequence_bootstrap_ci95_ms": np.percentile(boot, [2.5, 97.5]).tolist(),
                    "ticks_at_or_above_20_ms": int(np.sum(observed >= 20)),
                    "ticks": len(rows),
                }
            ax.step(values, y, where="post", color=color, label=f"Pase {i + 1} · p95 {p95:.1f} ms")
        ax.axvline(20, color="0.3", ls="--", lw=1)
        ax.axhline(95, color="0.7", ls=":", lw=1)
        ax.set(title=title, xlabel="Latencia por instante (ms)", ylim=(0, 103), xlim=(0, None))
        ax.legend(loc="lower right", fontsize=8, frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Instantes acumulados (%)")
    fig.savefig(output, dpi=180)
    plt.close(fig)
    if uncertainty is not None:
        receipt = {
            "scope": (
                "retrospective sequence bootstrap on 20 exposed routes, conditional on each process"
            ),
            "seed": 20261129,
            "replicates": len(draws),
            "input_sha256": {
                f: hashlib.sha256((directory / f).read_bytes()).hexdigest() for f in files
            },
            "measurements": summaries,
        }
        uncertainty.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--uncertainty", type=Path)
    args = parser.parse_args()
    plot(args.directory, args.output, args.uncertainty)
