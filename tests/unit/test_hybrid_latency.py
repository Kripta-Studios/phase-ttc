"""Pure contract tests for the joint online hybrid benchmark."""

from operational.hybrid_latency.run import hybrid_rows, summarize


def test_hybrid_rows_keeps_24_rgb_and_adds_at_most_8_nonoverlapping_events() -> None:
    rgb = [[float(i * 10), 0.0, float(i * 10 + 5), 5.0, 0.9] for i in range(24)]
    event = [
        [0.0, 0.0, 5.0, 5.0, 0.8],  # overlaps the first RGB box
        *[[500.0 + i * 10, 0.0, 505.0 + i * 10, 5.0, 0.7] for i in range(10)],
    ]
    result = hybrid_rows(rgb, event)
    assert result[:24] == rgb
    assert len(result) == 32
    assert result[24][0] == 500.0


def test_summary_uses_observed_end_to_end_samples() -> None:
    rows = [
        {
            "archive_to_emission_ms": value,
            "inputs_ready_to_emission_ms": value - 1,
            "stages_ms": {"a": value / 2, "b": value / 2},
        }
        for value in (10.0, 20.0, 100.0)
    ]
    result = summarize(rows)
    assert result["archive_to_emission_ms"]["p95"] == 92.0
    assert result["inputs_ready_to_emission_ms"]["p95"] == 91.0

