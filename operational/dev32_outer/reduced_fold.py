"""Close one reduced real P/H/V fold through TTC scoring.

The producer architectures, losses, 18-epoch schedule, S7 head architecture,
clean-boost estimator and agreement rule are authentic.  The population is a
predeclared 32-row-per-role pilot and the RGB readout is a documented reduced
surrogate because the exact R_CTX/PAIR_R outer-fold caches do not yet exist.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from e_jepa_ttc.data.object_event_v4 import ObjectEventV4Batch
from e_jepa_ttc.losses.causal_scale_ttc import CausalScaleTTCLossConfig
from e_jepa_ttc.rgb_port.data import TarFrameReader, decode_query
from e_jepa_ttc.simplex_t.expert_phase import expert_phase_from_ttc
from e_jepa_ttc.training.causal_scale_eap import _autocast, _foreground_only_loss_config
from operational.agreement_blend.evaluate import agreement_mask, phase_blend
from operational.clean_ttc_boost.run import fit_boost
from operational.phase_geometry.geometry import RAW_FIELDS, learned_inputs, window_features
from operational.phase_geometry.heads import fit_head, predict_head
from operational.phase_geometry.metrics import json_safe, summarize
from operational.phase_geometry.weights import band_mass
from operational.rgb_port.recipe import resolved_recipe
from operational.rgb_port.train_producers import (
    _producer_loss,
    _validate_batch,
    build_producer,
    producer_features,
)

from .pilot import _dino_relations, _folds, _read_role_rows, sha256


def _select(frame: pd.DataFrame, count: int) -> pd.DataFrame:
    candidates = frame.loc[frame["producer_frame_count"].astype(int) == 2].sort_values(
        ["sequence_id", "sample_token"], kind="stable"
    )
    chosen = candidates.groupby("sequence_id", sort=True).head(1)
    if len(chosen) > count:
        chosen = chosen.head(count)
    extra = candidates.loc[~candidates.index.isin(chosen.index)].head(count - len(chosen))
    chosen = pd.concat([chosen, extra]).reset_index(drop=True)
    if len(chosen) != count:
        raise ValueError("role lacks enough genuine T2 rows")
    return chosen


def _decode(frame: pd.DataFrame, root: Path) -> list[dict[str, Any]]:
    reader = TarFrameReader(root, max_open=4)
    try:
        return [
            decode_query(row, eap_root=root, reader=reader)
            for row in frame.to_dict("records")
        ]
    finally:
        reader.close()


def _batch(
    frame: pd.DataFrame,
    records: list[dict[str, Any]],
    dino: tuple[torch.Tensor, torch.Tensor] | None,
) -> ObjectEventV4Batch:
    values, valid = dino if dino is not None else (None, None)
    return ObjectEventV4Batch(
        events=torch.from_numpy(np.stack([record["rgb"] for record in records])).float(),
        delta_t_s=torch.from_numpy(
            np.stack([record["delta_t_s"] for record in records])
        ).float(),
        observable_motion=torch.empty((len(records), 0), dtype=torch.float32),
        visible_heights_px=torch.from_numpy(
            np.stack([record["visible_heights_px"] for record in records])
        ).float(),
        target_ttc_s=torch.from_numpy(frame["target_ttc"].to_numpy(np.float32)),
        boxes_xyxy=torch.from_numpy(
            np.stack([record["boxes_in_crop_xyxy"] for record in records])
        ).float(),
        common_square_xyxy=torch.from_numpy(
            np.stack([record["roi_xyxy"] for record in records])
        ).float(),
        sequence_ids=frame["sequence_id"].astype(str).tolist(),
        sample_tokens=frame["sample_token"].astype(str).tolist(),
        track_ids=frame["track_id"].astype(str).tolist(),
        dinov3_relation_targets=values,
        dinov3_relation_valid=valid,
    )


def _fit(
    fit_id: str,
    batch: ObjectEventV4Batch,
    recipe_path: Path,
    device: torch.device,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    identity = __import__("hashlib").sha256("\n".join(batch.sample_tokens).encode()).hexdigest()
    recipe = resolved_recipe(
        recipe_path,
        fit_id=fit_id,
        producer_population=len(batch.sample_tokens),
        role_manifest_sha256=identity,
        microbatch_size=len(batch.sample_tokens),
    )
    torch.manual_seed(recipe.seed)
    torch.cuda.manual_seed_all(recipe.seed)
    model = build_producer(recipe).to(device).train()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(recipe.training_config["learning_rate"]),
        weight_decay=float(recipe.training_config["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=recipe.epochs,
        eta_min=float(recipe.training_config["minimum_learning_rate"]),
    )
    config = CausalScaleTTCLossConfig(**recipe.loss_config)
    warmup = _foreground_only_loss_config(config)
    device_batch = batch.to(device)
    _validate_batch(device_batch, recipe)
    losses: list[float] = []
    started = time.perf_counter()
    for epoch in range(1, recipe.epochs + 1):
        optimizer.zero_grad(set_to_none=True)
        with _autocast(device, str(recipe.training_config["precision"])):
            total, _ = _producer_loss(
                model, device_batch, warmup if epoch <= 3 else config
            )
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        losses.append(float(total.detach().float().cpu()))
    torch.cuda.synchronize(device)
    return model.eval(), {
        "epochs": recipe.epochs,
        "updates": recipe.epochs,
        "seconds": time.perf_counter() - started,
        "first_loss": losses[0],
        "final_loss": losses[-1],
    }


def _producer_matrix(
    models: list[torch.nn.Module], batch: ObjectEventV4Batch, device: torch.device
) -> tuple[np.ndarray, np.ndarray]:
    outputs: list[dict[str, torch.Tensor]] = []
    with torch.inference_mode():
        for model in models:
            outputs.append(
                producer_features(
                    model,
                    batch.events.to(device).float(),
                    batch.delta_t_s.to(device).float(),
                )
            )
    columns = []
    for output in outputs:
        columns.extend(
            [
                output["point_phase"], output["log_variance"], output["flow"],
                output["margin"], output["support"][:, -1],
            ]
        )
    rgb10 = torch.stack(columns, 1).cpu().numpy().astype(np.float32)
    anchor = outputs[0]["point_phase"].cpu().numpy().astype(np.float32)
    return rgb10, anchor


def _geometry(frame: pd.DataFrame) -> np.ndarray:
    raw = np.asarray(
        [
            [
                window_features(
                    np.asarray(list(row.producer_sensor_times_us), dtype=np.int64),
                    np.stack(
                        [np.asarray(value, dtype=np.float64) for value in row.producer_boxes_xyxy]
                    ),
                    int(np.asarray(row.producer_sensor_times_us)[-1]),
                )[name]
                for name in RAW_FIELDS
            ]
            for row in frame.itertuples(index=False)
        ],
        dtype=np.float64,
    )
    return learned_inputs(raw)


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    partition = json.loads(args.partition.read_text(encoding="utf-8"))
    blocks = _folds(protocol)
    dev = set(map(str, partition["development_sequence_ids"]))
    sealed = set(map(str, partition["sealed_sequence_ids"]))
    v_sequences = blocks[args.outer_fold] & dev
    h_sequences = blocks[args.inner_fold] & dev
    p_sequences = dev - v_sequences - h_sequences
    roles = {
        "P": _select(_read_role_rows(args.role_rows, p_sequences), args.rows),
        "H": _select(_read_role_rows(args.role_rows, h_sequences), args.rows),
        "V": _select(_read_role_rows(args.role_rows, v_sequences), args.rows),
    }
    if any(set(frame["sequence_id"].astype(str)) & sealed for frame in roles.values()):
        raise RuntimeError("sealed sequence entered reduced fold")
    decoded = {name: _decode(frame, args.eap_root) for name, frame in roles.items()}
    p_rgb = torch.from_numpy(np.stack([record["rgb"] for record in decoded["P"]])).float()
    dino_values, dino_valid, teacher = _dino_relations(p_rgb, args.dino_model, args.device)
    batches = {
        name: _batch(
            roles[name], decoded[name],
            (dino_values.float(), dino_valid) if name == "P" else None,
        )
        for name in ("P", "H", "V")
    }
    models, producer_runs = [], {}
    for fit_id in ("R_A5", "R_C2F"):
        model, receipt = _fit(fit_id, batches["P"], args.recipe, args.device)
        models.append(model)
        producer_runs[fit_id] = receipt
    matrices: dict[str, np.ndarray] = {}
    anchors: dict[str, np.ndarray] = {}
    geometry = {name: _geometry(roles[name]) for name in ("H", "V")}
    for name in ("H", "V"):
        rgb10, anchor = _producer_matrix(models, batches[name], args.device)
        matrices[name] = np.concatenate([rgb10, geometry[name]], axis=1)
        anchors[name] = anchor
    h_truth = roles["H"]["target_ttc"].to_numpy(np.float64)
    h_phase = expert_phase_from_ttc(h_truth).astype(np.float32)
    mass = band_mass(h_truth)
    head_started = time.perf_counter()
    head = fit_head(
        matrices["H"], anchors["H"], np.zeros((args.rows, 2), np.float32),
        h_phase, mass, seed=7,
    )
    control = predict_head(
        head.state_dict, matrices["V"], anchors["V"],
        np.zeros((args.rows, 2), np.float32),
    )["ttc"]
    boost_protocol = json.loads(args.boost_protocol.read_text(encoding="utf-8"))
    boost = fit_boost(
        geometry["H"], h_truth, mass, boost_protocol["candidate"]
    ).predict_ttc(geometry["V"])
    activated = agreement_mask(control, boost, 2.0)
    candidate = np.where(activated, phase_blend(control, boost), control)
    truth = roles["V"]["target_ttc"].to_numpy(np.float64)
    result = {
        "schema": "phase_ttc_dev32_outer_reduced_fold_v1",
        "status": "COMPLETE_SCORED_REDUCED_FOLD",
        "scope": (
            "32 rows per P/H/V; authentic producers/loss/schedule/head/boost/agreement, "
            "reduced RGB10 surrogate; not exact S7 and not campaign evidence"
        ),
        "roles": {
            name: {
                "rows": len(frame),
                "sequences": sorted(set(frame["sequence_id"].astype(str))),
                "tokens_sha256": __import__("hashlib").sha256(
                    "\n".join(frame["sample_token"].astype(str)).encode()
                ).hexdigest(),
            }
            for name, frame in roles.items()
        },
        "sealed_or_test_rows_opened": 0,
        "producer_runs": producer_runs,
        "teacher": teacher,
        "head": {
            "updates": head.updates,
            "seconds": head.seconds,
            "wall_with_boost_and_inference": time.perf_counter() - head_started,
            "exact_architecture": "ResidualPhaseHead(20)",
            "feature_fidelity": "REDUCED_RGB10_NOT_R_CTX_OR_PAIR_R",
        },
        "activation": {"rows": int(activated.sum()), "rate": float(activated.mean())},
        "scores": {
            "reduced_control": summarize(truth, control),
            "reduced_agreement": summarize(truth, candidate),
        },
        "timing_seconds": {"total": time.perf_counter() - started},
        "prohibitions_observed": {
            "historical_learned_cache_read": False,
            "historical_checkpoint_loaded": False,
            "test_opened": False,
        },
    }
    args.output_dir.mkdir(parents=True, exist_ok=False)
    predictions = args.output_dir / "PREDICTIONS.npz"
    np.savez_compressed(
        predictions,
        sample_token=roles["V"]["sample_token"].astype(str).to_numpy(),
        sequence_id=roles["V"]["sequence_id"].astype(str).to_numpy(),
        truth_ttc=truth,
        reduced_control=control,
        clean_boost=boost,
        activated=activated,
        reduced_agreement=candidate,
    )
    result["predictions_sha256"] = sha256(predictions)
    (args.output_dir / "RESULTS.json").write_text(
        json.dumps(json_safe(result), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({"status": result["status"], "timing": result["timing_seconds"]}, indent=2))
    return result


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--protocol", type=Path, required=True)
    value.add_argument("--partition", type=Path, required=True)
    value.add_argument("--role-rows", type=Path, action="append", required=True)
    value.add_argument("--eap-root", type=Path, required=True)
    value.add_argument("--dino-model", type=Path, required=True)
    value.add_argument("--recipe", type=Path, required=True)
    value.add_argument("--boost-protocol", type=Path, required=True)
    value.add_argument("--output-dir", type=Path, required=True)
    value.add_argument("--outer-fold", type=int, default=0)
    value.add_argument("--inner-fold", type=int, default=2)
    value.add_argument("--rows", type=int, default=32)
    value.add_argument("--device", type=torch.device, default=torch.device("cuda"))
    return value


def main() -> int:
    run(parser().parse_args())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
