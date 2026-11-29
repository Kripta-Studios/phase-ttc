"""Measure the single-frame localization ceiling with all three frozen proposal banks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from operational import per_object_events as pilot
from operational.coverage226 import complementarity as panel
from operational.coverage226 import run as coverage
from operational.event_detector_aug.evaluate import CANDIDATE, FROZEN


def audit(garl: Path, eap: Path) -> dict:
    """Count one-to-one matches on identical dev20 instants at fixed IoU 0.5."""
    tokens = json.loads(coverage.TOKENS.read_text())
    scored = json.loads(coverage.BASELINE.read_text())["arms"]["followup"]
    calendar = tokens["calendar"]
    truth = pilot.references(garl, calendar)
    rgb, _ = coverage._oracle_frames(tokens, eap)
    event = panel._event_frames(json.loads(FROZEN.read_text()), scored)
    augmented = panel._event_frames(json.loads(CANDIDATE.read_text()), scored)
    counts = {}
    denominators = {}
    for sequence, instants in scored.items():
        row = {"old_rgb_event": 0, "both_event": 0, "all_three": 0}
        total = 0
        for tick in instants:
            refs = truth[sequence].get(tick, [])
            total += len(refs)
            boxes = rgb[sequence][tick]
            first = event[sequence][tick]
            second = augmented[sequence][tick]
            for arm, proposals in (
                ("old_rgb_event", boxes + first),
                ("both_event", first + second),
                ("all_three", boxes + first + second),
            ):
                row[arm] += len(coverage.match_indices(proposals, refs))
        counts[sequence] = row
        denominators[sequence] = total
    totals = {key: sum(s[key] for s in counts.values()) for key in next(iter(counts.values()))}
    if sum(denominators.values()) != 226 or totals["old_rgb_event"] != 189:
        raise ValueError("Prior reference population or proposal ceiling failed to reproduce")
    return dict(
        task="Exploratory retrospective localization ceiling, no tracker or TTC",
        iou=0.5,
        budgets=dict(rgb=50, frozen_event=32, augmented_event=32),
        references=sum(denominators.values()),
        per_sequence_references=denominators,
        matched=totals,
        per_sequence_matched=counts,
        sha256={
            p.name + "_" + p.parent.name: panel.digest(p)
            for p in (coverage.TOKENS, coverage.BASELINE, FROZEN, CANDIDATE)
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("garl", "eap", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.garl, args.eap)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(result["matched"])
