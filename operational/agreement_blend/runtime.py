"""Reloadable batch and streaming runtime for the frozen agreement blend."""

from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import sklearn
from numpy.typing import NDArray

from operational.clean_ttc_boost.final_refit import load_boost
from operational.clean_ttc_boost.run import BoostModel

from .evaluate import agreement_mask, phase_blend

FloatArray = NDArray[np.float64]


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of a runtime input."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _validate_rgb(rgb: NDArray[Any]) -> FloatArray:
    value = np.asarray(rgb, dtype=np.float64)
    if not np.isfinite(value).all() or not (((value < 0) | (value > 0.1)).all()):
        raise ValueError("RGB TTC must be finite and in an official valid signed domain")
    return value


def combine_predictions(
    rgb: NDArray[Any], boost: NDArray[Any]
) -> tuple[FloatArray, NDArray[np.bool_], NDArray[np.bool_]]:
    """Combine predictions with the frozen filter and non-finite boost fallback."""
    rgb_value = _validate_rgb(rgb)
    boost_value = np.asarray(boost, dtype=np.float64)
    if boost_value.shape != rgb_value.shape:
        raise ValueError("RGB and boost shapes differ")
    boost_fallback = ~np.isfinite(boost_value)
    safe_boost = np.where(boost_fallback, rgb_value, boost_value)
    activated = agreement_mask(rgb_value, safe_boost, 2.0) & ~boost_fallback
    blended = phase_blend(rgb_value, safe_boost)
    return np.where(activated, blended, rgb_value), activated, boost_fallback


@dataclass
class AgreementBlendRuntime:
    """Signed runtime that owns one reloadable clean-box boost model."""

    model: BoostModel
    feature_order: tuple[str, ...]
    model_sha256: str

    @classmethod
    def load(
        cls, manifest_path: Path, expected_manifest_sha256: str
    ) -> AgreementBlendRuntime:
        """Load only artifacts whose signatures match the runtime manifest."""
        if sha256(manifest_path) != expected_manifest_sha256.lower():
            raise ValueError("runtime manifest signature differs")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("status") != "SIGNED" or manifest.get("filter") != {
            "same_sign": True,
            "maximum_magnitude_ratio": 2.0,
            "rgb_weight": 0.75,
            "boost_weight": 0.25,
            "space": "official_phase",
            "fallback": "rgb",
        }:
            raise ValueError("runtime manifest does not bind the frozen rule")
        observed_environment = {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "sklearn": sklearn.__version__,
        }
        if observed_environment != manifest["runtime_environment"]:
            raise ValueError(
                f"runtime environment differs from signed model environment: {observed_environment}"
            )
        for key in ("protocol", "boost_model", "boost_contract"):
            item = manifest["inputs"][key]
            path = Path(item["path"])
            if sha256(path) != item["sha256"]:
                raise ValueError(f"signed runtime input differs: {key}")
        contract = json.loads(
            Path(manifest["inputs"]["boost_contract"]["path"]).read_text(encoding="utf-8")
        )
        feature_order = tuple(contract["feature_order"])
        if feature_order != tuple(manifest["feature_order"]):
            raise ValueError("feature order differs from the signed boost contract")
        model_path = Path(manifest["inputs"]["boost_model"]["path"])
        return cls(load_boost(model_path), feature_order, sha256(model_path))

    def predict_batch(
        self,
        sample_tokens: NDArray[Any],
        rgb_ttc: NDArray[Any],
        geometry_features: NDArray[Any],
        *,
        expected_tokens: NDArray[Any] | None = None,
    ) -> dict[str, NDArray[Any]]:
        """Predict an ordered batch, rejecting duplicate or reordered tokens."""
        tokens = np.asarray(sample_tokens).astype(str)
        if len(np.unique(tokens)) != len(tokens):
            raise ValueError("sample tokens must be unique within a batch")
        if expected_tokens is not None and not np.array_equal(
            tokens, np.asarray(expected_tokens).astype(str)
        ):
            raise ValueError("sample token order differs from the signed caller order")
        features = np.asarray(geometry_features, dtype=np.float32)
        if features.shape != (len(tokens), len(self.feature_order)):
            raise ValueError("geometry feature shape/order differs from the signed contract")
        if not np.isfinite(features).all():
            raise ValueError("geometry features must be finite")
        rgb = _validate_rgb(rgb_ttc)
        if rgb.shape != (len(tokens),):
            raise ValueError("RGB batch shape differs from sample tokens")
        boost = np.asarray(self.model.predict_ttc(features), dtype=np.float64)
        prediction, activated, fallback = combine_predictions(rgb, boost)
        return {
            "sample_token": tokens,
            "prediction_ttc": prediction,
            "boost_ttc": boost,
            "agreement_activated": activated,
            "boost_nonfinite_fallback": fallback,
        }

    def stream(self, expected_tokens: NDArray[Any] | None = None) -> AgreementBlendStream:
        """Create a batch-1 ordered streaming adapter."""
        expected = None if expected_tokens is None else np.asarray(expected_tokens).astype(str)
        return AgreementBlendStream(self, expected)


@dataclass
class AgreementBlendStream:
    """Stateful order validator around batch-1 runtime inference."""

    runtime: AgreementBlendRuntime
    expected_tokens: NDArray[np.str_] | None = None
    cursor: int = 0

    def predict_one(
        self, sample_token: str, rgb_ttc: float, geometry_features: NDArray[Any]
    ) -> dict[str, Any]:
        """Predict one query while enforcing the optional signed stream order."""
        token = str(sample_token)
        if self.expected_tokens is not None:
            exhausted = self.cursor >= len(self.expected_tokens)
            out_of_order = not exhausted and token != self.expected_tokens[self.cursor]
            if exhausted or out_of_order:
                raise ValueError("stream sample token is out of expected order")
        result = self.runtime.predict_batch(
            np.asarray([token]),
            np.asarray([rgb_ttc], dtype=np.float64),
            np.asarray(geometry_features, dtype=np.float32).reshape(1, -1),
            expected_tokens=np.asarray([token]),
        )
        self.cursor += 1
        return {name: value[0].item() for name, value in result.items()}


__all__ = [
    "AgreementBlendRuntime",
    "AgreementBlendStream",
    "combine_predictions",
    "sha256",
]

