"""Score the actual timed emitter on the frozen 226-observation development panel."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from operational import per_object_events as pilot
from operational.detector.track_followup.run import _matched_predictions


def score(emissions: Path, timing: Path, garl: Path, output: Path) -> None:
    raw = emissions.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    report = json.loads(timing.read_text(encoding="utf-8"))
    if (
        report["emissions_sha256"] != digest
        or report["n"] != 160
        or report["verified_cache_packets"] != 320
    ):
        raise ValueError("timing/emission provenance mismatch")
    actual = json.loads(raw)
    frozen = json.loads(
        Path("artifacts/sota_20261121/detector/track_followup_dev20/tokens.json").read_text()
    )["calendar"]
    schedule = {s: clip[8:] for s, clip in frozen.items()}
    if set(actual) != set(schedule) or any(
        set(actual[s]) != {str(t) for t, _ in clip} for s, clip in schedule.items()
    ):
        raise ValueError("unexpected online calendar")
    truth = pilot.references(garl, schedule)
    n = sum(len(f) for seq in truth.values() for f in seq.values())
    if n != 226:
        raise ValueError("denominator mismatch")
    matches = _matched_predictions(actual, truth, 0.5)
    errors = [pred["ttc"] - target for pred, target in matches.values() if pred["ttc"] is not None]
    proposed = sum(len(f) for seq in actual.values() for f in seq.values())
    summary = dict(
        emissions_sha256=digest,
        timing_sha256=hashlib.sha256(timing.read_bytes()).hexdigest(),
        observations=n,
        localized=len(matches),
        with_ttc=len(errors),
        proposals=proposed,
        unmatched_proposals=proposed - len(matches),
        calibrated_mae_seconds=float(np.mean(np.abs(errors))) if errors else None,
        mean_signed_prediction_minus_reference_seconds=float(np.mean(errors)) if errors else None,
        event_packet_to_output_ms=report["metrics"]["event_packet_to_output_ms"],
    )
    output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("emissions", "timing", "garl", "output"):
        p.add_argument("--" + key, required=True, type=Path)
    score(**vars(p.parse_args()))
