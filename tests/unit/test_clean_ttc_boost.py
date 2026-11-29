from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from operational.clean_ttc_boost.audit import audit_arrays
from operational.clean_ttc_boost.final_refit import load_boost, save_boost
from operational.clean_ttc_boost.run import (
    fit_boost,
    load_frozen_protocol,
    partition_development_fold,
)


def test_protocol_requires_exact_external_seal(tmp_path: Path) -> None:
    protocol = tmp_path / "protocol.json"
    protocol.write_text(json.dumps({"status": "FROZEN_BEFORE_SCORING"}), encoding="utf-8")
    with pytest.raises(ValueError, match="protocol SHA-256 differs"):
        load_frozen_protocol(protocol, "0" * 64)


def test_development_fold_excludes_sealed_groups_and_derives_train_only_mass() -> None:
    groups = np.asarray(["a", "a", "b", "b", "c", "c", "sealed", "sealed"])
    folds = np.asarray([0, 0, 1, 1, 2, 2, 3, 3])
    truth = np.asarray([1.0, 2.0, 4.0, 5.0, -1.0, -2.0, 8.0, 9.0])
    split = partition_development_fold(
        groups,
        folds,
        truth,
        development={"a", "b", "c"},
        sealed={"sealed"},
        fold=1,
    )
    assert set(groups[split.train_rows]) == {"a", "c"}
    assert set(groups[split.eval_rows]) == {"b"}
    assert set(groups[split.train_rows]).isdisjoint(set(groups[split.eval_rows]))
    assert split.mass.shape == split.train_rows.shape
    assert float(split.mass.sum()) == pytest.approx(1.0)


def test_boost_outputs_finite_signed_ttc() -> None:
    rng = np.random.default_rng(11)
    x = rng.normal(size=(800, 2))
    truth = np.where(x[:, 0] >= 0, 1.0 + x[:, 0], -1.0 - np.abs(x[:, 0]))
    mass = np.full(len(x), 1.0 / len(x), dtype=np.float32)
    model = fit_boost(
        x,
        truth,
        mass,
        {
            "loss": "absolute_error",
            "max_iter": 60,
            "learning_rate": 0.1,
            "max_leaf_nodes": 15,
            "min_samples_leaf": 10,
            "l2_regularization": 0.0,
            "early_stopping": False,
            "random_state": 11,
        },
    )
    prediction = model.predict_ttc(np.asarray([[-1.0, 0.0], [1.0, 0.0]]))
    assert np.isfinite(prediction).all()
    assert prediction[0] < 0 < prediction[1]


def test_official_audit_rejects_scorer_drift() -> None:
    class WrongScorer:
        @staticmethod
        def evaluate_rows(
            reference: object, values: object, **kwargs: float
        ) -> dict[str, float]:
            return {"overall_MiD": 999.0}

    with pytest.raises(ValueError, match="official scorer parity differs"):
        audit_arrays(
            np.asarray([1.0, 4.0, 8.0, -2.0]),
            {"candidate": np.asarray([1.1, 4.1, 8.1, -2.1])},
            WrongScorer(),
        )


def test_boost_roundtrip_is_prediction_identical(tmp_path: Path) -> None:
    rng = np.random.default_rng(17)
    x = rng.normal(size=(500, 2))
    truth = np.where(x[:, 0] > 0, 2.0, -2.0)
    mass = np.full(len(x), 1.0 / len(x), dtype=np.float32)
    model = fit_boost(
        x,
        truth,
        mass,
        {
            "loss": "absolute_error",
            "max_iter": 20,
            "learning_rate": 0.1,
            "max_leaf_nodes": 7,
            "min_samples_leaf": 10,
            "l2_regularization": 0.0,
            "early_stopping": False,
            "random_state": 17,
        },
    )
    path = tmp_path / "boost.joblib"
    save_boost(model, path)
    assert np.array_equal(model.predict_ttc(x), load_boost(path).predict_ttc(x))
