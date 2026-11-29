from __future__ import annotations

import hashlib

import numpy as np
import torch

from operational.clean_ttc_boost.run import fit_boost
from operational.phase_geometry.weights import band_mass


def _sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def test_blind_checkpoint_then_score_artifact_roundtrip(tmp_path) -> None:
    # Both temporal producer populations and variable causal history support are represented.
    tokens = np.asarray(["seqA_t2_l1", "seqA_t3_l2", "seqB_t3_l5", "seqB_t2_l1"])
    producer_frame_count = np.asarray([2, 3, 3, 2], np.int8)
    history_length = np.asarray([1, 2, 5, 1], np.int8)
    x = np.arange(24, dtype=np.float32).reshape(4, 6) / 10
    truth = np.asarray([0.5, 4.0, 8.0, -2.0])
    recipe = {
        "loss": "absolute_error",
        "max_iter": 1,
        "learning_rate": 0.05,
        "max_leaf_nodes": 3,
        "min_samples_leaf": 2,
        "l2_regularization": 0.0,
        "early_stopping": False,
        "random_state": 7,
    }
    boost = fit_boost(x, truth, band_mass(truth), recipe)
    checkpoint = tmp_path / "CHECKPOINT.pt"
    torch.save(
        {
            "boost_estimator": boost.estimator,
            "normalization_mean": np.zeros(17, np.float32),
            "normalization_scale": np.ones(17, np.float32),
        },
        checkpoint,
    )
    loaded = torch.load(checkpoint, weights_only=False)
    prediction = loaded["boost_estimator"].predict(x)
    blind = tmp_path / "BLIND_PREDICTIONS.npz"
    np.savez_compressed(
        blind,
        sample_token=tokens,
        producer_frame_count=producer_frame_count,
        history_length=history_length,
        agreement=prediction,
    )
    blind_hash = _sha256(blind)
    with np.load(blind, allow_pickle=False) as archive:
        assert _sha256(blind) == blind_hash
        assert set(archive["producer_frame_count"]) == {2, 3}
        assert set(archive["history_length"]) == {1, 2, 5}
        sealed = {name: archive[name] for name in archive.files}
    # Truth is introduced only after blind read-back.
    scored = tmp_path / "SCORED_PREDICTIONS.npz"
    np.savez_compressed(scored, truth_ttc=truth, **sealed)
    with np.load(scored, allow_pickle=False) as archive:
        assert np.array_equal(archive["truth_ttc"], truth)
        assert np.isfinite(archive["agreement"]).all()
