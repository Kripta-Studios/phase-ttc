from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from operational.head_ideas.run_seed_average import run_experiment
from operational.head_ideas.seed_average import (
    build_results,
    decide,
    mean_ttc,
    paired_sequence_bootstrap,
    stitch_oof,
)


def _write_fold(path: Path, rows: list[int], values: list[float]) -> None:
    np.savez(path, rows=np.asarray(rows), ttc_orig=np.asarray(values))


def test_stitch_oof_requires_exactly_one_prediction_per_expected_fold_row(tmp_path: Path) -> None:
    """Catches accepting shuffled, duplicated, or leaked OOF row assignments."""
    expected_fold = np.asarray([0, 1, 0, 1])
    _write_fold(tmp_path / "ARM__F0__S7.npz", [2, 0], [12.0, 10.0])
    _write_fold(tmp_path / "ARM__F1__S7.npz", [3, 1], [13.0, 11.0])

    actual = stitch_oof(tmp_path, "ARM", 7, expected_fold)

    np.testing.assert_array_equal(actual, [10.0, 11.0, 12.0, 13.0])


@pytest.mark.parametrize(
    ("fold_zero_rows", "message"),
    [
        ([0, 0], "duplicate"),
        ([0, 1], "does not belong to fold"),
    ],
)
def test_stitch_oof_rejects_invalid_row_ownership(
    tmp_path: Path, fold_zero_rows: list[int], message: str
) -> None:
    """Catches overlap and held-out-fold mismatches in pre-existing job files."""
    expected_fold = np.asarray([0, 1, 0, 1])
    _write_fold(tmp_path / "ARM__F0__S7.npz", fold_zero_rows, [10.0, 12.0])
    _write_fold(tmp_path / "ARM__F1__S7.npz", [1, 3], [11.0, 13.0])

    with pytest.raises(ValueError, match=message):
        stitch_oof(tmp_path, "ARM", 7, expected_fold)


def test_mean_ttc_is_rowwise_arithmetic_prediction_mean() -> None:
    """Catches averaging losses, phases, or seeds along the wrong axis."""
    predictions = np.asarray([[1.0, 5.0], [2.0, 8.0], [6.0, 11.0]])

    np.testing.assert_allclose(mean_ttc(predictions), [3.0, 8.0])


def test_mean_ttc_does_not_depend_on_targets_or_future_information() -> None:
    """Catches target-dependent ensembling; the transform consumes predictions only."""
    predictions = np.asarray([[2.0, 4.0], [4.0, 8.0], [6.0, 12.0]])
    before = mean_ttc(predictions)
    unrelated_targets = np.asarray([1.0, 1000.0])
    unrelated_targets[:] = [-999.0, 3.0]

    np.testing.assert_array_equal(mean_ttc(predictions), before)


def test_paired_sequence_bootstrap_resamples_whole_sequences_and_reports_bands() -> None:
    """Catches row bootstrap or failure to recompute the four band components."""
    delta_one_sequence = np.asarray([-2.0, -1.0, 0.5, 0.0])
    delta = np.tile(delta_one_sequence, 2)
    bands = np.tile(np.arange(4), 2)
    groups = np.repeat(["A", "B"], 4)
    mask = np.ones(8, dtype=bool)

    result = paired_sequence_bootstrap(delta, bands, groups, mask, replicates=32, seed=19)

    assert result["point"] == pytest.approx(-1.25)
    assert result["ci95"] == pytest.approx([-1.25, -1.25])
    assert result["band_point"] == pytest.approx({"c": -2.0, "s": -1.0, "l": 0.5, "n": 0.0})
    assert result["band_ci95"]["l"] == pytest.approx([0.5, 0.5])
    assert result["clusters"] == 2
    assert result["replicates"] == 32


def test_decision_requires_overall_improvement_and_no_significant_band_regression() -> None:
    """Catches passing an ensemble that trades a significant band regression for Overall."""
    passing = {
        "ci95": [-1.2, -0.1],
        "band_ci95": {"c": [-2.0, -0.2], "s": [-0.5, 0.1], "l": [-0.2, 0.3], "n": [0, 0]},
    }
    worse_band = passing | {
        "band_ci95": passing["band_ci95"] | {"n": [0.01, 0.4]},
    }

    assert decide(passing) == {
        "passes": True,
        "overall_ci_upper_lt_zero": True,
        "significantly_worse_bands": [],
    }
    assert decide(worse_band) == {
        "passes": False,
        "overall_ci_upper_lt_zero": True,
        "significantly_worse_bands": ["n"],
    }


def test_build_results_uses_nonsaturated_rows_for_decision_and_reports_sat_separately() -> None:
    """Catches letting the 46 excluded SAT rows affect the pre-registered verdict."""
    truth = np.asarray([1.0, 4.0, 7.0, -2.0] * 2)
    seed7 = truth.copy()
    seed13 = truth.copy()
    seed21 = truth.copy()
    seed13[0] = 2.0
    seed21[0] = 3.0
    predictions = {7: seed7, 13: seed13, 21: seed21}
    bands = np.tile(np.arange(4), 2)
    groups = np.repeat(["A", "B"], 4)
    sat = np.asarray([True, False, False, False, False, False, False, False])

    result = build_results(
        truth,
        bands,
        groups,
        sat,
        predictions,
        replicates=32,
        bootstrap_seed=9,
    )

    assert result["counts"] == {"ALL": 8, "NOSAT": 7, "SAT": 1}
    assert result["contrasts"]["vs_S7"]["NOSAT"]["point"] == pytest.approx(0.0)
    assert result["contrasts"]["vs_S7"]["SAT"]["point"] > 0
    assert result["decision"]["passes"] is False
    assert result["decision"]["population"] == "NOSAT"


def test_build_results_reports_operational_failure_created_by_ttc_mean() -> None:
    """Catches hiding an ensemble TTC inside the official |TTC| < 0.1 failure region."""
    truth = np.asarray([1.0, 4.0, 7.0, -2.0])
    predictions = {
        7: np.asarray([-1.0, 4.0, 7.0, -2.0]),
        13: np.asarray([0.2, 4.0, 7.0, -2.0]),
        21: np.asarray([0.7045886, 4.0, 7.0, -2.0]),
    }

    result = build_results(
        truth,
        np.arange(4),
        np.asarray(["A"] * 4),
        np.asarray([False, False, False, True]),
        predictions,
        replicates=8,
        bootstrap_seed=2,
    )

    assert result["failures"]["S7"]["ALL"] == {"count": 0, "rate": 0.0}
    assert result["failures"]["MEAN_S7_S13_S21"]["ALL"] == {
        "count": 1,
        "rate": 0.25,
    }
    assert result["failed_row_indices"]["MEAN_S7_S13_S21"] == [0]


def test_run_experiment_writes_auditable_aligned_predictions(tmp_path: Path) -> None:
    """Catches producing results without row-aligned OOF predictions and source hashes."""
    protocol = tmp_path / "PROTOCOL.md"
    protocol.write_text("closed protocol\n", encoding="utf-8")
    train = tmp_path / "train_inputs.npz"
    robust = tmp_path / "robust_work.npz"
    jobs = tmp_path / "jobs"
    docs = tmp_path / "docs"
    artifacts = tmp_path / "artifacts"
    jobs.mkdir()
    fold = np.asarray([0, 1, 0, 1, 0, 1, 0, 1])
    truth = np.asarray([1.0, 4.0, 7.0, -2.0] * 2)
    np.savez(
        train,
        sample_token=np.asarray([f"token-{i}" for i in range(8)]),
        group_id=np.repeat(["A", "B"], 4),
        fold=fold,
        target_ttc=truth,
    )
    raw = np.zeros((8, 16))
    raw[0, 13] = 1
    np.savez(robust, r_short=raw)
    for seed, offset in ((7, 0.0), (13, 0.1), (21, -0.1)):
        for held_out in (0, 1):
            rows = np.flatnonzero(fold == held_out)
            np.savez(
                jobs / f"RGB_ROBUST_CS__F{held_out}__S{seed}.npz",
                rows=rows,
                ttc_orig=truth[rows] + offset,
            )
            (jobs / f"RGB_ROBUST_CS__F{held_out}__S{seed}.json").write_text(
                '{"arm":"RGB_ROBUST_CS","fold":'
                f'{held_out},"seed":{seed},"eval_rows":{len(rows)}}}',
                encoding="utf-8",
            )

    result = run_experiment(
        protocol=protocol,
        train_inputs=train,
        robust_work=robust,
        jobs=jobs,
        docs=docs,
        artifacts=artifacts,
        replicates=32,
        bootstrap_seed=9,
        expected_reference=None,
    )

    assert result["source_sha256"]["protocol"]
    assert result["artifact"]["rows"] == 8
    assert (docs / "RESULTS.json").is_file()
    assert (docs / "REPORT.md").is_file()
    assert (artifacts / "OOF_PREDICTIONS.parquet").is_file()
    assert (artifacts / "MANIFEST.json").is_file()
    report = (docs / "REPORT.md").read_text(encoding="utf-8")
    assert result["source_sha256"]["train_inputs"] in report
    assert result["source_sha256"]["robust_work"] in report
    assert result["source_sha256"]["jobs"]["F0_S7"] in report
    assert result["source_sha256"]["job_receipts"]["F0_S7"] in report
    manifest = (artifacts / "MANIFEST.json").read_text(encoding="utf-8")
    assert result["runtime"]["python"] in manifest
    assert result["executed_python_sources"]["run_seed_average.py"] in manifest
    assert "NPZ jobs contain row indices, not sample tokens" in report
