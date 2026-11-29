"""Compare the class-agnostic online and cached event proposals on identical ticks."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment


def compare(online: Path, offline: Path) -> dict:
    service = json.loads(online.read_bytes())
    cached = json.loads(offline.read_bytes())["frames"]["event_only"]
    differences = []
    missing = 0
    ttc_errors = []
    for seq, frames in cached.items():
        for now, rows in frames.items():
            actual = service[seq][now]
            if len(rows) != len(actual):
                raise ValueError("proposal counts differ")
            boxes = np.asarray([a["box"] for a in rows])
            emitted = np.asarray([a["box"] for a in actual])
            distance = np.max(np.abs(boxes[:, None] - emitted[None]), axis=-1)
            r, c = linear_sum_assignment(distance)
            differences.extend(distance[r, c].tolist())
            for i, j in zip(r, c, strict=True):
                left = rows[i]["ttc"].get("GEO_LEARNED")
                right = actual[j]["ttc"]
                if (left is None) != (right is None):
                    missing += 1
                if left is not None and right is not None:
                    ttc_errors.append(abs(left - right))
    return dict(
        pairing="minimum sum of maximum absolute corner differences per tick",
        proposals_compared=len(differences),
        over_one_pixel=int(np.sum(np.array(differences) > 1)),
        maximum_corner_discrepancy_pixels=max(differences),
        availability_disagreements=missing,
        maximum_ttc_discrepancy_seconds=max(ttc_errors),
        online_sha256=hashlib.sha256(online.read_bytes()).hexdigest(),
        offline_sha256=hashlib.sha256(offline.read_bytes()).hexdigest(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("online", "offline", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    a.output.write_text(json.dumps(compare(a.online, a.offline), indent=2), encoding="utf-8")
