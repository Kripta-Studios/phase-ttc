import numpy as np
import pytest

from operational.agreement_blend.evaluate import agreement_mask, phase_blend
from operational.agreement_blend.runtime import AgreementBlendRuntime, combine_predictions
from operational.phase_geometry import metrics


def test_agreement_mask_is_exactly_same_sign_and_ratio_at_most_two() -> None:
    rgb = np.array([2.0, 2.0, -2.0, -2.0, 4.0, 2.0])
    boost = np.array([4.0, 4.01, -1.0, 1.0, 2.0, 3.0])
    np.testing.assert_array_equal(
        agreement_mask(rgb, boost, 2.0),
        np.array([True, False, True, False, True, True]),
    )


def test_phase_blend_is_the_existing_exact_75_25_operation() -> None:
    rgb = np.array([-4.0, 2.0, 8.0])
    boost = np.array([-2.0, 4.0, 6.0])
    expected_phase = 0.75 * metrics.ttc_to_phase(rgb) + 0.25 * metrics.ttc_to_phase(boost)
    actual = phase_blend(rgb, boost)
    np.testing.assert_allclose(metrics.ttc_to_phase(actual), expected_phase)


def test_runtime_falls_back_to_rgb_for_nonfinite_boost() -> None:
    rgb = np.array([2.0, -3.0, 4.0])
    boost = np.array([3.0, np.nan, np.inf])
    prediction, activated, fallback = combine_predictions(rgb, boost)
    assert activated.tolist() == [True, False, False]
    assert fallback.tolist() == [False, True, True]
    np.testing.assert_array_equal(prediction[1:], rgb[1:])


class _FiniteBoost:
    def predict_ttc(self, features: np.ndarray) -> np.ndarray:
        return np.full(len(features), 3.0)


def test_runtime_rejects_reordered_batch_and_stream_tokens() -> None:
    runtime = AgreementBlendRuntime(_FiniteBoost(), tuple(f"f{i}" for i in range(10)), "test")
    tokens = np.array(["a", "b"])
    features = np.ones((2, 10), dtype=np.float32)
    with pytest.raises(ValueError, match="order"):
        runtime.predict_batch(tokens, np.array([2.0, 2.0]), features, expected_tokens=tokens[::-1])
    stream = runtime.stream(tokens)
    with pytest.raises(ValueError, match="out of expected order"):
        stream.predict_one("b", 2.0, features[0])

