"""Single preregistered carry/RGB fusion rule."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from e_jepa_ttc.detection.causal_tracker import box_iou

MAX_PROPOSALS = 32
CARRY_QUOTA = 24
RGB_QUOTA = 8
RGB_SCORE_THRESHOLD = 0.20
CROSS_SOURCE_IOU = 0.60
ROAD_USER_LABELS = {1, 2, 3, 4, 6, 7, 8}


def select_rgb(output: Mapping[str, object]) -> list[dict[str, object]]:
    """Select up to eight official-COCO road-user detections in model order."""
    boxes = output["boxes"]
    scores = output["scores"]
    labels = output["labels"]
    rows: list[dict[str, object]] = []
    for box, score, label in zip(boxes, scores, labels, strict=True):
        confidence, class_id = float(score), int(label)
        if confidence < RGB_SCORE_THRESHOLD:
            break
        if class_id not in ROAD_USER_LABELS:
            continue
        values = [float(value) for value in box]
        if values[2] <= values[0] or values[3] <= values[1]:
            continue
        rows.append(
            {
                "id": f"ssdlite_coco_{len(rows):02d}",
                "box": values,
                "source": "torchvision_ssdlite320_coco_v1",
                "score": confidence,
                "coco_label": class_id,
            }
        )
        if len(rows) == RGB_QUOTA:
            break
    return rows


def fuse(
    carry: Sequence[Mapping[str, object]], rgb: Sequence[Mapping[str, object]]
) -> list[dict[str, object]]:
    """Retain the first 24 live-carry emissions, then add nonredundant RGB boxes."""
    selected = [dict(row) for row in carry[:CARRY_QUOTA]]
    for candidate in rgb:
        if any(
            box_iou(tuple(candidate["box"]), tuple(old["box"])) >= CROSS_SOURCE_IOU
            for old in selected
        ):
            continue
        selected.append(dict(candidate))
        if len(selected) == MAX_PROPOSALS:
            break
    return selected
