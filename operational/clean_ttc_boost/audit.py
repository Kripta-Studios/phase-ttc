"""Cross-check saved clean-box predictions against the pinned official scorer."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from operational.phase_geometry.metrics import official_check, summarize

from .run import sha256


def audit_arrays(
    truth: NDArray[Any], predictions: dict[str, NDArray[Any]], scorer: ModuleType
) -> dict[str, dict[str, float]]:
    """Require numerical parity with the official scorer for every saved arm."""
    output: dict[str, dict[str, float]] = {}
    for name, prediction in predictions.items():
        difference = official_check(scorer, truth, prediction)
        if not np.isfinite(difference) or difference > 1e-6:
            raise ValueError(f"official scorer parity differs for {name}: {difference}")
        output[name] = {
            "overall_MiD": summarize(truth, prediction)["overall_MiD"],
            "official_absolute_difference": difference,
        }
    return output


def _load_scorer(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location("clean_ttc_boost_official_scorer", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import official scorer: {path.name}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--partition", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--official-scorer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    partition = json.loads(args.partition.read_text(encoding="utf-8"))
    development = list(map(str, partition["development_sequence_ids"]))
    with np.load(args.source, allow_pickle=False) as source:
        mask = np.isin(source["group_id"].astype(str), development)
        tokens = source["sample_token"][mask].astype(str)
    annotation = pd.read_parquet(
        args.annotations,
        columns=["sample_token", "sequence_id", "ttc"],
        filters=[("sequence_id", "in", development)],
    ).set_index("sample_token")
    truth = annotation.loc[tokens, "ttc"].to_numpy(np.float64)
    with np.load(args.predictions, allow_pickle=False) as archive:
        predictions = {name: archive[name] for name in archive.files}
    metrics = audit_arrays(truth, predictions, _load_scorer(args.official_scorer))
    output = {
        "schema": "phase_ttc_clean_box_boost_official_audit_v1",
        "status": "PASS",
        "rows": len(truth),
        "development_sequences": len(development),
        "identity_manifest_scope_sequences": 40,
        "sealed_feature_rows_materialized_by_audit": 0,
        "sealed_label_rows_read_by_audit": 0,
        "sealed_rows_scored": 0,
        "tolerance": 1e-6,
        "metrics": metrics,
        "source_sha256": sha256(args.source),
        "partition_sha256": sha256(args.partition),
        "annotations_sha256": sha256(args.annotations),
        "predictions_sha256": sha256(args.predictions),
        "official_scorer_sha256": sha256(args.official_scorer),
    }
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": "PASS", "arms": len(metrics)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
