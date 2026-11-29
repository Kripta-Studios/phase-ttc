"""Fit and seal deployment refits on dev32 without producing a new measurement."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import joblib
import numpy as np
from numpy.typing import NDArray

from operational.phase_geometry.geometry import G_FIELDS
from operational.phase_geometry.heads import fit_head, predict_head
from operational.phase_geometry.metrics import ttc_to_phase
from operational.phase_geometry.weights import band_mass

from .run import (
    BoostModel,
    _development_inputs,
    _partition,
    fit_boost,
    load_frozen_protocol,
    sha256,
)


def save_boost(model: BoostModel, path: Path) -> None:
    """Serialize one fitted boosting model."""
    joblib.dump(model, path, compress=3)


def load_boost(path: Path) -> BoostModel:
    """Load a trusted locally generated boosting artifact."""
    value = joblib.load(path)
    if not isinstance(value, BoostModel):
        raise TypeError("boost artifact has unexpected type")
    return value


def _array_sha256(value: NDArray[np.float64]) -> str:
    return hashlib.sha256(np.asarray(value, dtype="<f8").tobytes()).hexdigest()


def main() -> int:
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--partition", type=Path, required=True)
    parser.add_argument("--train-data", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--docs", type=Path, required=True)
    args = parser.parse_args()
    started = time.time()
    protocol = load_frozen_protocol(args.protocol, args.protocol_sha256)
    development, sealed = _partition(args.partition)
    arrays, truth = _development_inputs(
        args.source, args.train_data, args.annotations, development, sealed
    )
    mass = band_mass(truth)
    boost = fit_boost(arrays["clean_g"], truth, mass, protocol["candidate"])
    control = fit_head(
        arrays["clean_g"],
        arrays["clean_anchor"],
        np.zeros((len(truth), 2), dtype=np.float32),
        ttc_to_phase(truth).astype(np.float32),
        mass,
        seed=int(protocol["control"]["seed"]),
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.docs.mkdir(parents=True, exist_ok=True)
    boost_path = args.output_dir / "clean_box_boost_dev32.joblib"
    control_path = args.output_dir / "clean_box_control_dev32.state.pt"
    save_boost(boost, boost_path)
    torch.save(control.state_dict, control_path)
    candidate_before = boost.predict_ttc(arrays["clean_g"])
    candidate_after = load_boost(boost_path).predict_ttc(arrays["clean_g"])
    control_before = predict_head(
        control.state_dict,
        arrays["clean_g"],
        arrays["clean_anchor"],
        np.zeros((len(truth), 2), dtype=np.float32),
    )["ttc"]
    reloaded_state = torch.load(control_path, map_location="cpu", weights_only=True)
    control_after = predict_head(
        reloaded_state,
        arrays["clean_g"],
        arrays["clean_anchor"],
        np.zeros((len(truth), 2), dtype=np.float32),
    )["ttc"]
    if not np.array_equal(candidate_before, candidate_after):
        raise RuntimeError("boost reload changed inference")
    if not np.array_equal(control_before, control_after):
        raise RuntimeError("control reload changed inference")
    contract = {
        "schema": "phase_ttc_clean_box_dev32_inference_contract_v1",
        "status": "COMPLETE",
        "scope": "deployment refit on dev32; not a new accuracy measurement",
        "feature_order": list(G_FIELDS),
        "feature_definition": {
            "phi_area": "clip(phase(log sqrt area slope), -0.5, 0.5) / 0.03",
            "phi_height": "clip(phase(log height slope), -0.5, 0.5) / 0.03",
            "phi_width": "clip(phase(log width slope), -0.5, 0.5) / 0.03",
            "phi_area_last2": "clip(phase(last-two log sqrt area slope), -0.5, 0.5) / 0.03",
            "n_frames": "causal frame count / 7",
            "span": "causal span seconds / 0.6 seconds",
            "trunc_x_current": "binary current horizontal border contact",
            "trunc_y_current": "binary current vertical border contact",
            "rms_residual": "100 * RMS residual of log sqrt area OLS",
            "log_size": "log(sqrt(width*height) / 720)",
        },
        "box_window_us": 600000,
        "boost_api": "load_boost(path).predict_ttc(geometry_g_float32_Nx10)",
        "control_api": "predict_head(state, geometry_g, clipped_phi_area_anchor, zeros_Nx2)['ttc']",
        "output": "signed TTC seconds, finite, clipped by phase_to_ttc to |TTC| <= 60",
    }
    contract_path = args.docs / "INFERENCE_CONTRACT.json"
    contract_path.write_text(
        json.dumps(contract, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    receipt = {
        "schema": "phase_ttc_clean_box_dev32_refit_receipt_v1",
        "status": "COMPLETE_DEPLOYMENT_REFIT_NOT_NEW_MEASUREMENT",
        "population": {
            "rows": len(truth),
            "development_sequences": len(development),
            "identity_manifest_scope_sequences": len(development | sealed),
            "sealed_feature_rows_materialized": 0,
            "sealed_label_rows_read": 0,
            "sealed_rows_fit_predicted_or_scored": 0,
        },
        "artifacts": {
            "candidate": {"path": boost_path.as_posix(), "sha256": sha256(boost_path)},
            "control": {"path": control_path.as_posix(), "sha256": sha256(control_path)},
            "inference_contract": {
                "path": contract_path.as_posix(),
                "sha256": sha256(contract_path),
            },
        },
        "reload_verification": {
            "candidate_exact": True,
            "control_exact": True,
            "candidate_prediction_sha256": _array_sha256(candidate_after),
            "control_prediction_sha256": _array_sha256(control_after),
            "rows": len(truth),
        },
        "recipe": protocol,
        "control_updates": control.updates,
        "control_fit_seconds": control.seconds,
        "protocol_sha256": sha256(args.protocol),
        "partition_sha256": sha256(args.partition),
        "source_identity_sha256": sha256(args.source),
        "train_data_sha256": sha256(args.train_data),
        "annotations_sha256": sha256(args.annotations),
        "elapsed_seconds": time.time() - started,
        "accuracy_metrics_computed": False,
    }
    receipt_path = args.docs / "MODEL_RECEIPT.json"
    receipt_path.write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "status": receipt["status"],
                "candidate_sha256": receipt["artifacts"]["candidate"]["sha256"],
                "control_sha256": receipt["artifacts"]["control"]["sha256"],
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
