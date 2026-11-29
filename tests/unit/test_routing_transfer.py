"""Persistence, aggregation and tamper checks for the external quality-router transfer."""

from __future__ import annotations

import numpy as np
import pytest

from operational.phase_geometry import metrics
from operational.quality_routing.run import train_gate
from operational.routing_transfer.run import load_gate, routed_ensemble, save_gate


def test_gate_persistence_has_exact_probability_parity_and_hash_guard(tmp_path) -> None:
    rng = np.random.default_rng(4)
    clean = rng.normal(0, 1, (300, 10))
    noisy = clean + rng.normal(0, 0.7, clean.shape)
    gate = train_gate(clean, noisy)
    path = tmp_path / "gate.pickle"
    digest = save_gate(gate, path)
    restored = load_gate(path, digest)
    np.testing.assert_array_equal(gate.predict_proba(clean), restored.predict_proba(clean))
    path.write_bytes(path.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="changed after freeze"):
        load_gate(path, digest)


def test_routed_ensemble_applies_seed_then_fold_phase_aggregation() -> None:
    control = np.broadcast_to(np.array([2.0, 4.0]), (5, 3, 2)).copy()
    robust = np.broadcast_to(np.array([8.0, 16.0]), (5, 3, 2)).copy()
    weights = np.zeros((5, 2))
    weights[2:] = 1.0
    c, r, routed = routed_ensemble(control, robust, weights)
    np.testing.assert_allclose(c, [2.0, 4.0])
    np.testing.assert_allclose(r, [8.0, 16.0])
    expected_phase = (
        2 * metrics.ttc_to_phase(np.array([2.0, 4.0]))
        + 3 * metrics.ttc_to_phase(np.array([8.0, 16.0]))
    ) / 5
    np.testing.assert_allclose(routed, metrics.phase_to_ttc(expected_phase))


def test_routed_ensemble_rejects_bad_fold_weights() -> None:
    values = np.ones((5, 3, 2)) * 2.0
    with pytest.raises(ValueError, match="gate weights"):
        routed_ensemble(values, values, np.ones((5, 2)) * 1.1)
