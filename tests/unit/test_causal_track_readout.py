from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from operational.track_readout.evaluate import TrackReadout, selected_predictions


def _prediction_archive(path: Path) -> tuple[np.ndarray, np.ndarray]:
    tokens = np.asarray([f"sample-{index}" for index in range(8)])
    predictions = np.asarray(
        [1.25, -2.5, 3.75, -4.125, 5.5, 6.625, -7.75, 8.875],
        dtype=np.float32,
    )
    np.savez_compressed(path, sample_token=tokens, baseline_ttc=predictions)
    return tokens, predictions


def test_selected_predictions_reads_sparse_zipped_numeric_rows_in_query_order(
    tmp_path: Path,
) -> None:
    path = tmp_path / "predictions.npz"
    tokens, predictions = _prediction_archive(path)
    query = pd.Series(tokens[[6, 1, 7, 3]])

    selected = selected_predictions(path, query)

    np.testing.assert_array_equal(selected, predictions[[6, 1, 7, 3]])


@pytest.mark.parametrize(
    "query",
    [
        pd.Series(["sample-1", "missing"]),
        pd.Series(["sample-1", "sample-1"]),
    ],
    ids=["missing", "duplicate"],
)
def test_selected_predictions_rejects_missing_or_duplicate_queries(
    tmp_path: Path,
    query: pd.Series,
) -> None:
    path = tmp_path / "predictions.npz"
    _prediction_archive(path)

    with pytest.raises(ValueError, match="missing or duplicate query"):
        selected_predictions(path, query)


def test_track_readout_matches_positive_numerical_reference() -> None:
    readout = TrackReadout()

    assert readout.update(0, 2.0) == (2.0, False)
    assert readout.update(100_000, 1.8) == (1.8, False)
    prediction, used_history = readout.update(200_000, 1.6)

    assert used_history is True
    assert prediction == pytest.approx(1.7, abs=1e-12)


def test_track_readout_retains_history_at_exact_expiry_boundary() -> None:
    readout = TrackReadout()
    readout.update(0, 1.0)
    readout.update(1, 1.0)

    prediction, used_history = readout.update(400_000, 0.8)

    assert used_history is True
    assert prediction == pytest.approx(0.600001, abs=1e-12)


def test_track_readout_expires_history_older_than_boundary() -> None:
    readout = TrackReadout()
    readout.update(0, 1.0)
    readout.update(1, 1.0)

    prediction, used_history = readout.update(400_001, 0.8)

    assert (prediction, used_history) == (0.8, False)


@pytest.mark.parametrize("timestamp_us", [100, 99], ids=["duplicate", "out_of_order"])
def test_track_readout_rejects_nonincreasing_timestamps(timestamp_us: int) -> None:
    readout = TrackReadout()
    readout.update(100, 1.0)

    with pytest.raises(ValueError, match="timestamps must increase within a track"):
        readout.update(timestamp_us, 0.9)


def test_track_readout_treats_negative_ttc_as_valid() -> None:
    readout = TrackReadout()
    readout.update(0, -2.0)
    readout.update(100_000, -1.8)

    prediction, used_history = readout.update(200_000, -1.6)

    assert used_history is True
    assert prediction == pytest.approx(-1.9, abs=1e-12)


def test_track_readout_does_not_use_history_at_positive_validity_boundary() -> None:
    readout = TrackReadout()
    readout.update(0, 1.0)
    readout.update(100_000, 0.9)

    prediction, used_history = readout.update(200_000, 0.1)

    assert (prediction, used_history) == (0.1, False)
