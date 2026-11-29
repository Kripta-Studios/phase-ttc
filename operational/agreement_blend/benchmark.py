"""Verify OOF fusion parity and benchmark the signed CPU runtime."""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import sklearn

from operational.phase_geometry import metrics

from .runtime import AgreementBlendRuntime, combine_predictions, sha256


def _median_ms(samples: list[float]) -> float:
    return float(np.median(np.asarray(samples, dtype=np.float64)) * 1e3)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--oof-study", type=Path, required=True)
    parser.add_argument("--dev32-features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-repeats", type=int, default=20)
    parser.add_argument("--batch1-repeats", type=int, default=200)
    args = parser.parse_args()
    runtime = AgreementBlendRuntime.load(args.manifest, args.manifest_sha256)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    for key, path in (("oof_study", args.oof_study), ("dev32_features", args.dev32_features)):
        if sha256(path) != manifest["inputs"][key]["sha256"]:
            raise ValueError(f"signed benchmark input differs: {key}")
    with np.load(args.oof_study, allow_pickle=False) as oof:
        tokens = oof["sample_token"].astype(str)
        rgb = np.asarray(oof["rgb_control"], dtype=np.float64)
        boost = np.asarray(oof["clean_boost"], dtype=np.float64)
        expected_prediction = np.asarray(oof["agreement_candidate"], dtype=np.float64)
        expected_activated = np.asarray(oof["agreement_activated"], dtype=bool)
    parity_prediction, parity_activated, parity_fallback = combine_predictions(rgb, boost)
    exact_parity = np.array_equal(parity_prediction, expected_prediction) and np.array_equal(
        parity_activated, expected_activated
    )
    if not exact_parity or parity_fallback.any():
        raise RuntimeError("runtime fusion differs from frozen OOF study")
    with np.load(args.dev32_features, allow_pickle=False) as source:
        source_tokens = source["sample_token"].astype(str)
        source_features = np.asarray(source["clean_direct_x"], dtype=np.float32)
    index = {token: i for i, token in enumerate(source_tokens.tolist())}
    if len(index) != len(source_tokens) or any(token not in index for token in tokens):
        raise ValueError("dev32 feature token coverage differs")
    positions = np.asarray([index[token] for token in tokens], dtype=np.int64)
    features = source_features[positions]

    # Warm up model deserialization paths and CPU caches; no metric is computed here.
    for _ in range(3):
        runtime.predict_batch(tokens, rgb, features, expected_tokens=tokens)
        runtime.predict_batch(tokens[:1], rgb[:1], features[:1], expected_tokens=tokens[:1])
    batch_total: list[float] = []
    batch_boost: list[float] = []
    batch_fusion: list[float] = []
    for _ in range(args.batch_repeats):
        start = time.perf_counter()
        boost_prediction = runtime.model.predict_ttc(features)
        batch_boost.append(time.perf_counter() - start)
        start = time.perf_counter()
        combine_predictions(rgb, boost_prediction)
        batch_fusion.append(time.perf_counter() - start)
        start = time.perf_counter()
        runtime.predict_batch(tokens, rgb, features, expected_tokens=tokens)
        batch_total.append(time.perf_counter() - start)
    one_total: list[float] = []
    one_boost: list[float] = []
    one_fusion: list[float] = []
    for _ in range(args.batch1_repeats):
        start = time.perf_counter()
        boost_prediction = runtime.model.predict_ttc(features[:1])
        one_boost.append(time.perf_counter() - start)
        start = time.perf_counter()
        combine_predictions(rgb[:1], boost_prediction)
        one_fusion.append(time.perf_counter() - start)
        start = time.perf_counter()
        runtime.predict_batch(tokens[:1], rgb[:1], features[:1], expected_tokens=tokens[:1])
        one_total.append(time.perf_counter() - start)
    batch_total_ms = _median_ms(batch_total)
    batch_boost_ms = _median_ms(batch_boost)
    batch_fusion_ms = _median_ms(batch_fusion)
    one_total_ms = _median_ms(one_total)
    one_boost_ms = _median_ms(one_boost)
    one_fusion_ms = _median_ms(one_fusion)
    result = {
        "schema": "phase_ttc_agreement_blend_runtime_benchmark_v1",
        "status": "PASS",
        "scope": "runtime verification only; no new accuracy study or cohort",
        "oof_fusion_parity": {
            "exact_prediction": bool(np.array_equal(parity_prediction, expected_prediction)),
            "exact_activation": bool(np.array_equal(parity_activated, expected_activated)),
            "rows": len(tokens),
            "maximum_absolute_difference": float(
                np.max(np.abs(parity_prediction - expected_prediction))
            ),
            "fallbacks": int(parity_fallback.sum()),
        },
        "signed_inputs": {
            "manifest_sha256": sha256(args.manifest),
            "model_sha256": runtime.model_sha256,
            "oof_study_sha256": sha256(args.oof_study),
            "dev32_features_sha256": sha256(args.dev32_features),
        },
        "cpu_latency": {
            "platform": platform.platform(),
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "sklearn": sklearn.__version__,
            "batch_rows": len(tokens),
            "batch_repeats": args.batch_repeats,
            "batch_total_median_ms": batch_total_ms,
            "batch_boost_only_median_ms": batch_boost_ms,
            "batch_fusion_filter_overhead_median_ms": batch_fusion_ms,
            "batch1_repeats": args.batch1_repeats,
            "batch1_total_median_ms": one_total_ms,
            "batch1_boost_only_median_ms": one_boost_ms,
            "batch1_fusion_filter_overhead_median_ms": one_fusion_ms,
        },
        "fallback_contract": {
            "nonfinite_boost": "RGB",
            "invalid_RGB": "raise",
            "observed_nonfinite_boost_in_oof_parity": int(parity_fallback.sum()),
        },
        "rgb_identity_boundary": (
            "the study RGB OOF arm is a three-seed aggregate and is not the official S7 model"
        ),
        "official_metric_calls": 0,
        "other_cohorts_opened": 0,
        "test12_prepared": False,
    }
    args.output.write_text(
        json.dumps(metrics.json_safe(result), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(result["cpu_latency"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

