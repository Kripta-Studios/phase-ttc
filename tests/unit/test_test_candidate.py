from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from operational.test_candidate.evaluate import (
    WP3_PREDICTIONS_SHA256,
    WP3_PROTOCOL_SHA256,
    decide,
    failure_records,
    paired_contrast,
    project_test_level,
    seed_policy_from_wp3,
    stitch_jobs,
)


def _wp3(*, passes: bool) -> dict[str, object]:
    return {
        "schema": "wp3_seed_average_results_v2",
        "protocol_sha256": WP3_PROTOCOL_SHA256,
        "arm": "RGB_ROBUST_CS",
        "seeds": [7, 13, 21],
        "bootstrap": {"replicates": 10_000, "seed": 20261128, "unit": "whole_sequence"},
        "decision": {
            "passes": passes,
            "population": "NOSAT",
            "candidate": "MEAN_S7_S13_S21",
            "comparator": "S7",
        },
        "artifact": {
            "sha256": WP3_PREDICTIONS_SHA256,
            "rows": 88_744,
            "columns": [
                "row_index",
                "sample_token",
                "sequence_id",
                "fold",
                "SINGLE_S7_ttc",
                "MEAN_S7_S13_S21_ttc",
            ],
        },
    }


def _write_job(path: Path, rows: list[int], orig: list[float], aug: list[float]) -> None:
    np.savez(
        path,
        rows=np.asarray(rows, dtype=np.int64),
        ttc_orig=np.asarray(orig, dtype=np.float64),
        ttc_aug=np.asarray(aug, dtype=np.float64),
    )


def test_stitch_jobs_enforces_fold_ownership_and_exact_coverage(tmp_path: Path) -> None:
    """Catches accepting a duplicated row or a prediction from its training fold."""
    folds = np.asarray([0, 1, 0, 1])
    _write_job(tmp_path / "RGB__F0__S7.npz", [2, 0], [12, 10], [22, 20])
    _write_job(tmp_path / "RGB__F1__S7.npz", [3, 1], [13, 11], [23, 21])

    stitched = stitch_jobs(tmp_path, "RGB", (7,), folds)

    np.testing.assert_array_equal(stitched["orig"], [[10, 11, 12, 13]])
    np.testing.assert_array_equal(stitched["aug"], [[20, 21, 22, 23]])

    _write_job(tmp_path / "RGB__F0__S7.npz", [0, 0], [10, 12], [20, 22])
    with pytest.raises(ValueError, match="duplicate|coverage"):
        stitch_jobs(tmp_path, "RGB", (7,), folds)


@pytest.mark.parametrize(
    ("wp3", "expected"),
    [
        (_wp3(passes=True), "MEAN_S7_S13_S21"),
        (_wp3(passes=False), "SINGLE_S7"),
    ],
)
def test_seed_policy_depends_only_on_verified_wp3_verdict(
    wp3: dict[str, object], expected: str
) -> None:
    """Catches selecting the ensemble from WP2 scores or an incomplete WP3 run."""
    assert seed_policy_from_wp3(wp3) == expected


@pytest.mark.parametrize(
    "mutation",
    [
        {"schema": "arbitrary"},
        {"protocol_sha256": "0" * 64},
        {"decision": {"passes": True}},
        {"bootstrap": {"replicates": 9, "seed": 20261128, "unit": "whole_sequence"}},
    ],
)
def test_seed_policy_rejects_unbound_or_incomplete_wp3_verdict(mutation: dict[str, object]) -> None:
    """Catches treating any JSON containing decision.passes=true as WP3 authority."""
    evidence = _wp3(passes=True) | mutation

    with pytest.raises(ValueError, match="WP3"):
        seed_policy_from_wp3(evidence)


def test_paired_contrast_resamples_whole_sequences_and_renormalizes_present_bands() -> None:
    """Catches row bootstrap and fixed four-band weights inside a one-band stratum."""
    candidate_mid = np.asarray([8.0, 1.0, 4.0, 2.0])
    baseline_mid = np.asarray([10.0, 2.0, 5.0, 4.0])
    bands = np.asarray([0, 1, 0, 1])
    groups = np.asarray(["A", "A", "B", "B"])
    only_crucial = bands == 0

    result = paired_contrast(
        candidate_mid,
        baseline_mid,
        bands,
        groups,
        only_crucial,
        replicates=32,
        seed=5,
    )

    assert result["point"] == pytest.approx(-1.5)
    assert result["ci95"] == pytest.approx([-2.0, -1.0])
    assert result["rows"] == 2
    assert result["sequences"] == 2


def test_decision_requires_minus_three_upper_bound_clean_bands_and_full_support() -> None:
    """Catches weakening the head-fold threshold or overlooking a regressing band."""
    passing = {
        "ci95": [-4.2, -3.01],
        "band_ci95": {"c": [-5, -2], "s": [-2, 0.2], "l": [-1, 0.1], "n": [0, 0]},
    }
    assert decide(passing, coverage_exact=True, failures=0)["passes"] is True
    assert (
        decide(passing | {"ci95": [-4.2, -3.0]}, coverage_exact=True, failures=0)["passes"] is False
    )
    worse_band = passing | {"band_ci95": passing["band_ci95"] | {"n": [0.01, 0.5]}}
    assert decide(worse_band, coverage_exact=True, failures=0)["passes"] is False
    assert decide(passing, coverage_exact=False, failures=0)["passes"] is False


def test_projection_is_suppressed_for_mixed_seed_policy_anchor() -> None:
    """Catches projecting ensemble OOF gains from a non-comparable S7 test anchor."""
    result = project_test_level(
        test_anchor=23.47,
        oof_baseline=41.27,
        delta_point=-4.0,
        delta_ci=(-5.0, -3.0),
        test_anchor_policy="SINGLE_S7",
        oof_policy="MEAN_S7_S13_S21",
    )

    assert result["status"] == "SUPPRESSED_NONCOMPARABLE_MIXED_SEED_POLICY"
    assert "expected_range" not in result
    assert result["descriptive_only"] is True


def test_failure_records_identifies_official_subpoint_one_predictions() -> None:
    """Catches reporting zero operational failures when a mean TTC crosses ±0.1 s."""
    rows = failure_records(
        np.asarray(["a", "b"]),
        np.asarray(["S1", "S2"]),
        np.asarray([-0.05, 2.0]),
        np.asarray([1.0, 4.0]),
        np.asarray([1.0, 4.0]),
    )

    assert rows == [["a", "S1", "candidate", -0.05, "official_failure"]]
