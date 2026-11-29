from __future__ import annotations

from operational.coverage226.run import match_indices


def test_matching_is_one_to_one_and_iou_gated() -> None:
    predictions = [
        {"box": [0, 0, 10, 10]},
        {"box": [1, 1, 11, 11]},
        {"box": [50, 50, 60, 60]},
    ]
    references = [{"box": [0, 0, 10, 10]}, {"box": [50, 50, 60, 60]}]
    pairs = match_indices(predictions, references)
    assert len(pairs) == 2
    assert {right for _, right in pairs} == {0, 1}


def test_matching_empty_inputs() -> None:
    assert match_indices([], [{"box": [0, 0, 1, 1]}]) == []
