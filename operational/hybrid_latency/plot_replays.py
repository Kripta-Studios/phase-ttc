"""Plot the two latency boundaries from the three measured full-panel replays."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def plot(directory: Path, output: Path) -> None:
    """Render empirical distributions and verify they reproduce measured p95s."""
    files = ["COMBINED_EVENT_OPTIMIZED_MEASUREMENT.json"] + [
        f"COMBINED_EVENT_OPTIMIZED_REPEAT_{i}.json" for i in (2, 3)
    ]
    runs = [json.loads((directory / filename).read_bytes()) for filename in files]
    ticks = [(r["sequence_id"], r["now_us"]) for r in runs[0]["rows"]]
    if len(set(ticks)) != 160:
        raise ValueError("Expected the 160 scored replay instants")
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
            values = np.sort([row[field] for row in rows])
            p95 = np.percentile(values, 95)
            if not np.isclose(p95, run["summary"][field]["p95"]):
                raise ValueError("Published p95 differs from empirical quantile")
            ax.step(values, y, where="post", color=color, label=f"Pase {i + 1} · p95 {p95:.1f} ms")
        ax.axvline(20, color="0.3", ls="--", lw=1)
        ax.axhline(95, color="0.7", ls=":", lw=1)
        ax.set(title=title, xlabel="Latencia por instante (ms)", ylim=(0, 103), xlim=(0, None))
        ax.legend(loc="lower right", fontsize=8, frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Instantes acumulados (%)")
    fig.savefig(output, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.directory, args.output)
