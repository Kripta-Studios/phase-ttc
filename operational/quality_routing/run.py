"""Fit a fold-local box quality classifier and evaluate fixed clean/robust experts."""

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from operational.phase_geometry import metrics


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def train_gate(clean: np.ndarray, noisy: np.ndarray) -> HistGradientBoostingClassifier:
    """Estimate corruption probability using paired original and perturbed histories."""
    model = HistGradientBoostingClassifier(
        max_iter=100,
        max_leaf_nodes=15,
        learning_rate=0.08,
        min_samples_leaf=100,
        early_stopping=False,  # pyright: ignore[reportArgumentType] -- sklearn accepts bool.
        random_state=20261129,
    )
    return model.fit(np.concatenate([clean, noisy]), np.repeat([0, 1], len(clean)))


def run(source: Path, docs: Path, output: Path) -> None:
    upstream = json.loads((source / "RECEIPT.json").read_text())
    geo_path = source / "development_geometry.npz"
    pred_path = source / "predictions.npz"
    if (
        digest(geo_path) != "019f4611c7704f71af53cf40fb225b182127e3dce0fd5b36bace918f13ff9aa4"
        or digest(pred_path) != "ad76c25bc18df0d9be7a6f07bedf405dfc0f0b293a1c87457ec1badf659f9cb6"
    ):
        raise ValueError("unrecognized source")
    # The original producer stored string identifiers as object arrays. Only read
    # these locally produced archives after verifying the exact preregistered inputs.
    with (
        np.load(geo_path, allow_pickle=True) as geometry,
        np.load(pred_path, allow_pickle=True) as experts,
    ):
        tokens = geometry["sample_token"].astype(str)
        sequences = geometry["sequence_id"].astype(str)
        if not np.array_equal(experts["sample_token"].astype(str), tokens) or not np.array_equal(
            experts["sequence_id"].astype(str), sequences
        ):
            raise ValueError("unaligned upstream inputs")
        fold = experts["fold"]
        partition = json.loads((docs.parent / "detector/PARTITION.json").read_text())
        if set(sequences) != set(partition["development_sequence_ids"]) or set(fold) != set(
            range(5)
        ):
            raise ValueError("unexpected development identities")
        clean = geometry["g_clean"]
        training = geometry["g_train_jitter"]
        views = {"clean": clean, "eval_jitter": geometry["g_eval_jitter"]}
        weights = {name: np.zeros(len(tokens)) for name in views}
        for k in range(5):
            test = fold == k
            if set(sequences[test]) & set(sequences[~test]):
                raise ValueError("fold crosses a sequence boundary")
            with threadpool_limits(limits=2):
                gate = train_gate(clean[~test], training[~test])
                for key, features in views.items():
                    weights[key][test] = gate.predict_proba(features[test])[:, 1]
        outputs = {}
        for name, w in weights.items():
            clean_phase, noisy_phase = (
                metrics.ttc_to_phase(experts[f"{arm}_{name}"]).mean(axis=0)
                for arm in ("control", "robust")
            )
            outputs[name] = {
                "control": metrics.phase_to_ttc(clean_phase),
                "robust": metrics.phase_to_ttc(noisy_phase),
                "routed": metrics.phase_to_ttc((1 - w) * clean_phase + w * noisy_phase),
                "original": experts[f"mean_control_{name}"],
            }
        output.parent.mkdir(exist_ok=True, parents=True)
        arrays: dict[str, Any] = {"sample_token": tokens, "sequence_id": sequences, "fold": fold}
        for name, arms in outputs.items():
            arrays.update({f"{name}_{arm}": values for arm, values in arms.items()})
        arrays.update({f"{k}_weight": v for k, v in weights.items()})
        np.savez_compressed(output, **arrays)
        frozen_hash = digest(output)
        truth = experts["target_ttc"]
    results = {
        "prediction_sha256": frozen_hash,
        "protocol_sha256": digest(docs / "PROTOCOL.md"),
        "upstream": upstream,
        "conditions": {},
    }
    passed = True
    for name, arms in outputs.items():
        scores = {
            k: dict(
                metrics.summarize(truth, v),
                mae=float(np.mean(np.abs(truth - v))),
                failures=int(metrics.failed(v).sum()),
            )
            for k, v in arms.items()
        }
        delta = metrics.row_mid(truth, arms["routed"]) - metrics.row_mid(truth, arms["control"])
        if not np.isfinite(delta).all():
            raise ValueError("nonfinite paired MiD, audit required")
        paired = metrics.bootstrap_overall(
            delta, metrics.band_index(truth), sequences, seed=20261129
        )
        passed &= (
            paired["ci95_high"] <= (3 if name == "clean" else -20)
            and scores["routed"]["failures"] <= scores["control"]["failures"]
            and scores["routed"]["invalid_mid"] <= scores["control"]["invalid_mid"]
        )
        results["conditions"][name] = {
            "arms": scores,
            "paired": paired,
            "mean_robust_weight": float(weights[name].mean()),
        }
    results["passed"] = bool(passed)
    (docs / "RESULTS.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(
        [
            (k, v["paired"]["point"], v["paired"]["ci95_high"])
            for k, v in results["conditions"].items()
        ],
        passed,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--docs", type=Path, default=Path("docs/sota_20261121/quality_routing"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/sota_20261121/quality_routing/predictions.npz"),
    )
    args = parser.parse_args()
    run(args.source, args.docs, args.output)
