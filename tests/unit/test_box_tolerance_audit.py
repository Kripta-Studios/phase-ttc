from __future__ import annotations

import numpy as np

from operational.box_tolerance.audit import sequence_band_aggregates


def test_sequence_band_aggregates_expose_only_sufficient_statistics() -> None:
    groups = np.asarray(["a", "a", "b", "b"])
    truth = np.asarray([1.0, 4.0, 8.0, -2.0])
    prediction = np.asarray([1.1, 4.2, 7.5, -2.2])
    rows = sequence_band_aggregates(
        groups, truth, prediction, family="control", level=1.0
    )
    assert len(rows) == 8
    assert set(rows[0]) == {
        "family",
        "level",
        "prediction_key",
        "sequence_id",
        "band",
        "band_weight",
        "row_count",
        "finite_mid_count",
        "mid_sum",
    }
    assert sum(row["row_count"] for row in rows) == 4
