"""Plot coverage and paired calibration error from both frozen time panels."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    docs = Path("docs/sota_20261121")
    output = docs / "detector_calibration"
    fig, (coverage, error) = plt.subplots(1, 2, figsize=(10.6, 3.2), layout="constrained")
    colors = ("#667586", "#006f70")
    controls = ("Original head", "Pilot median")
    for i, (tracker_path, calibration) in enumerate(
        (
            ("track_followup_dev20", output),
            ("track_followup_dev20_temporal", output / "temporal_followup"),
        )
    ):
        filename = "RESULTS.json" if i == 0 else "RAW_RESULTS.json"
        tracker = json.loads((docs / "detector" / tracker_path / filename).read_text())
        rates = tracker["scores"]["0.5"]
        head = json.loads((calibration / "RESULTS.json").read_text())["heads"]["GEO_LEARNED"]
        for j, (tracker_key, comparison) in enumerate(
            (
                ("original", "isotonic_minus_original"),
                ("followup", "isotonic_minus_prior"),
            )
        ):
            y = (1 - i) * 2 + 0.47 * (1 - j)
            summary = rates[tracker_key]
            n = summary["arms"]["GEO_LEARNED"]["with_ttc"]
            total = summary["objects"]
            pct = 100 * n / total
            label = ("Original association", "Persistent association")[j] if i == 0 else None
            coverage.barh(y, pct, height=0.30, color=colors[j], label=label)
            coverage.text(pct + 1.6, y, f"{n}/{total}", va="center", fontsize=9)
            contrast = head[comparison]
            point = contrast["point_seconds"]
            low, high = contrast["ci95_seconds"]
            error.errorbar(
                point,
                y,
                xerr=[[point - low], [high - point]],
                fmt="o",
                ms=6,
                capsize=4,
                lw=1.8,
                color=colors[j],
                label=controls[j] if i == 0 else None,
            )
    for ax in (coverage, error):
        ax.set_yticks([2.235, 0.235], ["First clip", "Second clip"])
        ax.set_ylim(-0.4, 3)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.legend(
            frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=2
        )
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=0.15)
    coverage.set_xlim(0, 100)
    coverage.set_xlabel("Reference objects with a matched TTC estimate (%)")
    coverage.set_title("Coverage with the same detections", loc="left", fontsize=12)
    error.axvline(0, color="#46505c", lw=1, ls="--")
    error.set_xlabel("Calibrated minus comparator MAE (s), 95% CI")
    error.set_title("Error on identical matched objects", loc="left", fontsize=12)
    fig.savefig(output / "temporal_panels.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
