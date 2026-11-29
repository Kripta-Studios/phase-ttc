"""CPU contract tests for the new full-route latency runner."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from operational.latency20.run import geometry_ttc, percentile


def _assignment(track_id: str, box: tuple[float, float, float, float]) -> SimpleNamespace:
    track = SimpleNamespace(object_id=track_id)
    detection = SimpleNamespace(event_square=box)
    return SimpleNamespace(track=track, detection=detection)


def test_percentile_is_linear_and_deterministic() -> None:
    assert percentile([1.0, 2.0, 3.0], 95) == pytest.approx(2.9)


def test_geometry_ttc_needs_two_causal_boxes() -> None:
    histories: dict[str, list] = {"track": []}
    first = geometry_ttc(histories, [_assignment("track", (0.0, 0.0, 2.0, 2.0))], 0)
    second = geometry_ttc(histories, [_assignment("track", (0.0, 0.0, 4.0, 4.0))], 100_000)
    assert first[0]["ttc_seconds"] is None
    assert second[0]["ttc_seconds"] == pytest.approx(0.1)


def test_geometry_ttc_rejects_nonexpansion() -> None:
    histories: dict[str, list] = {"track": []}
    geometry_ttc(histories, [_assignment("track", (0.0, 0.0, 4.0, 4.0))], 0)
    result = geometry_ttc(
        histories, [_assignment("track", (0.0, 0.0, 3.0, 3.0))], 100_000
    )
    assert result[0]["ttc_seconds"] is None
