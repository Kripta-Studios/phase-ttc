import numpy as np

from operational.detector_calibration.run import _calibrate, _paired_summary, _weighted_median


def test_weighted_median_respects_sequence_balancing() -> None:
    values = np.array([1.0, 2.0, 100.0])
    weights = np.array([0.25, 0.25, 0.5])
    assert _weighted_median(values, weights) == 2.0


def test_serialized_isotonic_map_clips_out_of_bounds_and_is_monotone() -> None:
    model = {"x_thresholds": [1.0, 2.0, 4.0], "y_thresholds": [1.5, 1.5, 3.0]}
    output = _calibrate(model, np.array([-5.0, 1.5, 9.0]))
    np.testing.assert_allclose(output, [1.5, 1.5, 3.0])
    assert np.all(np.diff(output) >= 0)


def test_paired_summary_reports_truth_and_prediction_signs() -> None:
    rows = {
        "a": [(2.0, 1.5, 1.0, 1.0), (-3.0, -2.0, 1.0, -2.0)],
        "b": [(4.0, 3.0, 1.0, 3.0)],
    }
    result = _paired_summary(rows)
    diagnostic = result["ttc_sign_diagnostic"]
    assert diagnostic["truth_groups"]["truth_positive"]["denominator"] == 2
    assert diagnostic["truth_groups"]["truth_negative"]["denominator"] == 1
    assert diagnostic["prediction_signs"]["prior"]["negative"] == 0
    assert result["isotonic_minus_prior"]["point_seconds"] < 0
