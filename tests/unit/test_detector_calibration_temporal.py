import json
from pathlib import Path

import pytest

from operational.detector_calibration.temporal import validate_nonoverlap


def _write(path: Path, schedule: dict[str, list[list[int]]]) -> None:
    path.write_text(json.dumps({"schedule": schedule}), encoding="utf-8")


def test_temporal_calendar_requires_same_ids_and_no_overlap(tmp_path: Path) -> None:
    first = tmp_path / "first.json"
    second = tmp_path / "second.json"
    schedule_a = {str(index): [[100, 100]] for index in range(20)}
    schedule_b = {str(index): [[200, 200]] for index in range(20)}
    _write(first, schedule_a)
    _write(second, schedule_b)
    validate_nonoverlap(first, second)
    _write(second, schedule_a)
    with pytest.raises(ValueError, match="overlaps"):
        validate_nonoverlap(first, second)
