"""Render the measured box-scale perturbations from the frozen diagnostic."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter


def render(results: Path, destination: Path) -> None:
    """Plot the control and sequence-bootstrap intervals on a shared error scale."""
    data = json.loads(results.read_bytes())
    (control,) = [row for row in data["conditions"] if row["family"] == "control"]
    threshold = data["threshold_overall_mid"]
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(8.4, 4.35))
    for ax, family, title, xlabel, color in zip(
        axes,
        ("constant_track", "independent_frame"),
        ("Persistent size bias", "Independent frame jitter"),
        ("Size multiplier across the track", "Frame-wise size noise (CV, %)"),
        ("#126256", "#AF4827"),
        strict=True,
    ):
        jitter = family == "independent_frame"
        values = [(0 if jitter else 1, control["overall"])]
        values.extend(
            (row["level"] * (100 if jitter else 1), row["overall"])
            for row in data["conditions"]
            if row["family"] == family
        )
        values.sort(key=lambda item: item[0])
        x = [level for level, _ in values]
        y = [metric["point"] for _, metric in values]
        yerr = [
            [m["point"] - m["ci95_low"] for _, m in values],
            [m["ci95_high"] - m["point"] for _, m in values],
        ]
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#d8dbda", linewidth=0.6)
        ax.axhline(threshold, color="#666666", ls="--", lw=1)
        ax.errorbar(x, y, yerr=yerr, fmt="o-", capsize=4, lw=1.6, color=color)
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold")
        ax.set_xlabel(xlabel, fontsize=10)
        ax.set_xticks(x, [f"{v:g}" for v in x])
        ax.tick_params(labelsize=9)
        ax.spines[["right", "top"]].set_visible(False)
    axes[0].set_yscale("log")
    axes[0].yaxis.set_minor_formatter(NullFormatter())
    axes[0].set_yticks([40, 60, 100, 200, 400], ["40", "60", "100", "200", "400"])
    axes[0].set_ylabel("Overall MiD (log scale; lower is better)")
    axes[1].text(
        0.98,
        threshold * 1.07,
        f"Study threshold {threshold:g}",
        transform=axes[1].get_yaxis_transform(),
        ha="right",
        fontsize=8,
    )
    fig.subplots_adjust(left=0.10, right=0.98, top=0.87, bottom=0.25, wspace=0.19)
    fig.text(
        0.10,
        0.05,
        "TRAIN40 · Box-only head · Seed 7 · 95% intervals resample whole sequences",
        fontsize=9,
    )
    fig.savefig(destination, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("pdf", type=Path)
    args = parser.parse_args()
    render(args.results, args.pdf)
