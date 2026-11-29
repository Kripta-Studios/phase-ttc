"""Unit checks for the preregistered detector diversity follow-up."""

import torch

from operational.event_detector_aug.evaluate import _proposal_arms
from operational.event_detector_aug.temporal import _nms
from operational.event_detector_aug.train import affine_batch, loss_map, target_tensor


def test_affine_batch_preserves_shapes_and_valid_box_bounds() -> None:
    images = torch.zeros(2, 2, 180, 320, dtype=torch.uint8)
    boxes = torch.tensor([[[100.0, 120.0, 300.0, 400.0]], [[0.0, 0.0, 0.0, 0.0]]])
    generator = torch.Generator().manual_seed(20261129)
    transformed, changed = affine_batch(images, boxes, generator)
    assert transformed.shape == images.shape
    assert changed.shape == boxes.shape
    assert torch.all((changed[..., 0::2] >= 0) & (changed[..., 0::2] <= 1279))
    assert torch.all((changed[..., 1::2] >= 0) & (changed[..., 1::2] <= 719))


def test_iou_objective_is_lower_for_exact_box() -> None:
    boxes = torch.tensor([[[160.0, 160.0, 320.0, 320.0]]])
    truth = target_tensor(boxes)
    exact = truth.clone()
    exact[:, 0] = torch.where(truth[:, 0].bool(), torch.tensor(12.0), torch.tensor(-12.0))
    shifted = exact.clone()
    shifted[:, 1] += truth[:, 0] * 0.75
    exact_loss, _ = loss_map(exact, truth)
    shifted_loss, _ = loss_map(shifted, truth)
    assert exact_loss < shifted_loss


def test_combined_arms_preserve_32_proposal_budget() -> None:
    mono = [({"score": 0.9}, (float(i * 40), 0.0, float(i * 40 + 20), 20.0)) for i in range(32)]
    frozen = [[float(i * 40), 40.0, float(i * 40 + 20), 60.0, 0.8] for i in range(32)]
    candidate = [[float(i * 40), 80.0, float(i * 40 + 20), 100.0, 0.7] for i in range(32)]
    arms = _proposal_arms(mono, frozen, candidate)
    assert all(len(rows) <= 32 for rows in arms.values())
    assert len(arms["combined_event_ceiling"]) == 32
    assert len(arms["combined_hybrid_ceiling"]) == 32


def test_temporal_nms_is_score_ordered_and_label_free() -> None:
    rows = [
        [0.0, 0.0, 20.0, 20.0, 0.9],
        [1.0, 1.0, 21.0, 21.0, 0.8],
        [40.0, 40.0, 60.0, 60.0, 0.7],
    ]
    assert _nms(rows, 32) == [rows[0], rows[2]]
