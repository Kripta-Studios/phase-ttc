"""Build the short research note from the sealed development measurements."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

from operational.box_tolerance.figure import render


def main() -> None:
    """Regenerate the figure, numerical macros and PDF using local pdfLaTeX."""
    root = Path(__file__).resolve().parents[2]
    docs = root / "docs/sota_20261121/box_tolerance"
    work = root / "artifacts/sota_20261121/box_tolerance/note"
    work.mkdir(parents=True, exist_ok=True)
    results = json.loads((docs / "RESULTS.json").read_bytes())
    followup = json.loads((docs / "FOLLOWUP_RESULTS.json").read_bytes())
    conditions = {(row["family"], row["level"]): row for row in results["conditions"]}
    noisy = conditions["independent_frame", 0.05]
    biased = conditions["constant_track", 2.0]
    delta = followup["paired_deltas_candidate_minus_control"]
    values = {
        "Rows": f"{results['population']['rows']:,}",
        "Sequences": str(results["population"]["sequences"]),
        "Clean": f"{conditions['control', 1.0]['overall']['point']:.2f}",
        "Jitter": f"{noisy['overall']['point']:.2f}",
        "JitterIoU": f"{noisy['iou_current']['point']:.3f}",
        "Bias": f"{biased['overall']['point']:.2f}",
        "BiasIoU": f"{biased['iou_current']['point']:.3f}",
        "FollowRows": f"{followup['population']['rows']:,}",
        "AlphaEMA": f"{followup['alpha']:.2f}",
    }
    for name, key in (("CleanDelta", "clean"), ("JitterDelta", "jitter5")):
        row = delta[key]
        values[name] = f"{row['point']:+.2f}\\;[{row['ci95_low']:+.2f},\\,{row['ci95_high']:+.2f}]"
    macros = "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in values.items())
    (work / "values.tex").write_text(macros, encoding="ascii")
    shutil.copyfile(docs / "SCALE_STABILITY.tex", work / "SCALE_STABILITY.tex")
    render(docs / "RESULTS.json", work / "BOX_SCALE.pdf")
    subprocess.run(
        ["pdflatex", "-interaction=batchmode", "-halt-on-error", "SCALE_STABILITY.tex"],
        cwd=work,
        check=True,
    )
    shutil.copyfile(work / "SCALE_STABILITY.pdf", docs / "SCALE_STABILITY.pdf")


if __name__ == "__main__":
    main()
