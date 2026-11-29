from __future__ import annotations

import torch

from operational.event_proposal_ssdlite.selection import fuse, select_rgb


def test_rgb_filter_and_budget() -> None:
    output = {
        "boxes": torch.tensor([[0, 0, 20, 20], [30, 0, 50, 20], [60, 0, 80, 20]]),
        "scores": torch.tensor([0.9, 0.8, 0.1]),
        "labels": torch.tensor([3, 10, 1]),
    }
    rows = select_rgb(output)
    assert len(rows) == 1
    carry = [{"box": [i * 30, 100, i * 30 + 20, 120]} for i in range(30)]
    assert len(fuse(carry, rows)) <= 32
