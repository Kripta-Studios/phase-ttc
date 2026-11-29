"""Safety contract for the label-blind two-event-network selector."""

from operational.event_detector_aug.evaluate import _proposal_arms
from operational.hybrid_latency.combined_event import combined_rows_vectorized, valid_proposals


def test_combined_event_ceiling_depends_only_on_predicted_boxes() -> None:
    frozen = [[float(i * 20), 0.0, float(i * 20 + 10), 10.0, 0.9] for i in range(32)]
    candidate = [
        [float(i * 20), 30.0, float(i * 20 + 10), 40.0, 0.8] for i in range(32)
    ]
    result = _proposal_arms([], frozen, candidate)["combined_event_ceiling"]
    assert result[:16] == frozen[:16]
    assert result[16:] == candidate[:16]
    assert len(result) == 32


def test_validity_gate_drops_degenerate_or_negative_rows() -> None:
    rows = [
        [0.0, 0.0, 1.0, 1.0, 0.5],
        [0.0, 0.0, 0.0, 1.0, 0.5],
        [0.0, 0.0, 1.0, 1.0, -1.0],
    ]
    assert valid_proposals(rows) == rows[:1]


def test_vectorized_fusion_preserves_reference_selection() -> None:
    frozen = [[float(i * 20), 0.0, float(i * 20 + 10), 10.0, 0.9] for i in range(32)]
    candidate = [
        [0.0, 0.0, 10.0, 10.0, 0.8],
        *[[500.0 + i * 20, 0.0, 510.0 + i * 20, 10.0, 0.7] for i in range(31)],
    ]
    expected = _proposal_arms([], frozen, candidate)["combined_event_ceiling"]
    assert combined_rows_vectorized(frozen, candidate) == expected

