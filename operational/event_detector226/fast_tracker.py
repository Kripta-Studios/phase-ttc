"""Equivalent scalar association costs for small CPU-side track/detection pairs."""

import math

from e_jepa_ttc.detection.causal_tracker import Square, box_iou
from operational.detector.track_followup.tracker import PersistentCausalTracker


class ScalarCostTracker(PersistentCausalTracker):
    """Retain the frozen Hungarian update and avoid allocating arrays for each pair."""

    def _cost(self, predicted: Square, detection: Square) -> float | None:
        p0, p1, p2, p3 = predicted
        d0, d1, d2, d3 = detection
        pw, ph = p2 - p0, p3 - p1
        dw, dh = d2 - d0, d3 - d1
        dx = (p0 + p2) * 0.5 - (d0 + d2) * 0.5
        dy = (p1 + p3) * 0.5 - (d1 + d3) * 0.5
        center = math.hypot(dx, dy) / math.hypot(pw, ph)
        overlap = box_iou(predicted, detection)
        if overlap < self.minimum_iou and center > self.maximum_center_distance:
            return None
        scale = (abs(math.log(pw) - math.log(dw)) + abs(math.log(ph) - math.log(dh))) / (
            2 * math.log(2)
        )
        value = (
            self.iou_weight * (1 - overlap)
            + self.center_weight * min(center, 1.0)
            + self.scale_weight * min(scale, 1.0)
        )
        return value if value <= self.maximum_cost else None
