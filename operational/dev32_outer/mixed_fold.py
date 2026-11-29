"""Run one frozen mixed T2/T3 dev32 fold with authentic causal histories."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from e_jepa_ttc.data.object_event_v4 import ObjectEventV4Batch
from e_jepa_ttc.data.stage61_pair_feature_cache import PairFeatureBatch
from e_jepa_ttc.losses.causal_scale_ttc import CausalScaleTTCLossConfig
from e_jepa_ttc.rgb_port.data import TarFrameReader, decode_query, history_observations
from e_jepa_ttc.rgb_port.features import pair133, rgb_phase17
from e_jepa_ttc.simplex_t.expert_phase import expert_phase_from_ttc
from e_jepa_ttc.simplex_t.model import TemporalConfig, TemporalRefiner, training_loss
from e_jepa_ttc.training.causal_scale_eap import _autocast, _foreground_only_loss_config
from operational.agreement_blend.evaluate import agreement_mask, phase_blend
from operational.clean_ttc_boost.run import fit_boost
from operational.dev32_teacher import Dev32TeacherView
from operational.final_refit.features import frozen_context_state
from operational.phase_geometry.heads import fit_head, predict_head
from operational.phase_geometry.metrics import json_safe, summarize
from operational.phase_geometry.variants import scaled_phase20
from operational.phase_geometry.weights import band_mass
from operational.rgb_port.infer_experts import clock_features
from operational.rgb_port.recipe import resolved_recipe
from operational.rgb_port.train_producers import (
    _producer_loss,
    _validate_batch,
    build_producer,
    producer_features,
)

from .dev32_history import HISTORY_COLUMNS, _sha256
from .exact_reduced_fold import _fit_pair, _geometry
from .reduced_fold import _batch

PINNED_PANEL_SHA256 = "413f103a10cbe305cddfbe2b8bf49cb1f34d2fc5f7a4ab3d53521064504ece15"


def _filtered_rows(paths: list[Path], columns: list[str], tokens: list[str]) -> pd.DataFrame:
    frame = pd.concat(
        [
            pd.read_parquet(path, columns=columns, filters=[("sample_token", "in", tokens)])
            for path in paths
        ],
        ignore_index=True,
    )
    if len(frame) != len(tokens) or set(frame.sample_token.astype(str)) != set(tokens):
        raise ValueError("pushdown result differs from frozen tokens")
    return frame


def _load_targets(paths: list[Path], tokens: list[str]) -> dict[str, float]:
    frame = _filtered_rows(paths, ["sample_token", "target_ttc"], tokens)
    return dict(zip(frame.sample_token.astype(str), frame.target_ttc.astype(float), strict=True))


def _teacher(frame: pd.DataFrame, receipt: Path) -> tuple[torch.Tensor, torch.Tensor]:
    relation = np.empty((len(frame), 2, 6, 32, 32), np.float32)
    valid = np.empty((len(frame), 2, 6, 32, 32), np.bool_)
    for source_role in ("P", "H", "V"):
        ids = np.flatnonzero(frame.role.astype(str).to_numpy() == source_role)
        if not len(ids):
            continue
        view = Dev32TeacherView(receipt, source_role)
        values, masks = view.batch(frame.iloc[ids].sample_token.astype(str).tolist())
        relation[ids], valid[ids] = values, masks
    return torch.from_numpy(relation), torch.from_numpy(valid)


def _batches(
    frame: pd.DataFrame,
    records: list[dict[str, Any]],
    teacher: tuple[torch.Tensor, torch.Tensor] | None,
) -> list[ObjectEventV4Batch]:
    result: list[ObjectEventV4Batch] = []
    counts = frame.producer_frame_count.astype(int).to_numpy()
    for count in (2, 3):
        bucket = np.flatnonzero(counts == count)
        for start in range(0, len(bucket), 32):
            ids = bucket[start : start + 32]
            selected_teacher = None
            if teacher is not None:
                selected_teacher = (teacher[0][ids], teacher[1][ids])
            result.append(
                _batch(
                    frame.iloc[ids].reset_index(drop=True),
                    [records[i] for i in ids],
                    selected_teacher,
                )
            )
    return result


def _fit_producer(
    fit_id: str,
    batches: list[ObjectEventV4Batch],
    recipe_path: Path,
    device: torch.device,
    population: int,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    recipe = resolved_recipe(
        recipe_path,
        fit_id=fit_id,
        producer_population=population,
        role_manifest_sha256="0" * 64,
        microbatch_size=32,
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
        T_max=recipe.epochs * len(batches),
        eta_min=float(recipe.training_config["minimum_learning_rate"]),
    )
    config = CausalScaleTTCLossConfig(**recipe.loss_config)
    warmup = _foreground_only_loss_config(config)
    device_batches = [batch.to(device) for batch in batches]
    for batch in device_batches:
        _validate_batch(batch, recipe)
    losses: list[float] = []
    began = time.perf_counter()
    for epoch in range(1, recipe.epochs + 1):
        for batch in device_batches:
            optimizer.zero_grad(set_to_none=True)
            with _autocast(device, str(recipe.training_config["precision"])):
                loss, _ = _producer_loss(model, batch, warmup if epoch <= 3 else config)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            losses.append(float(loss.detach().float().cpu()))
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return model.eval(), {
        "epochs": recipe.epochs,
        "updates": recipe.epochs * len(batches),
        "seconds": time.perf_counter() - began,
        "first_loss": losses[0],
        "final_loss": losses[-1],
    }


def _infer_records(
    models: dict[str, torch.nn.Module],
    records: list[dict[str, Any]],
    device: torch.device,
) -> dict[str, dict[str, torch.Tensor]]:
    output: dict[str, dict[str, torch.Tensor]] = {}
    for count in (2, 3):
        ids = [i for i, record in enumerate(records) if len(record["producer_members"]) == count]
        for start in range(0, len(ids), 32):
            selected = ids[start : start + 32]
            decoded = [
                decode_query(records[i], eap_root=records[i]["_root"], reader=records[i]["_reader"])
                for i in selected
            ]
            sensor = torch.from_numpy(np.stack([x["rgb"] for x in decoded])).to(device).float()
            delta = torch.from_numpy(np.stack([x["delta_t_s"] for x in decoded])).to(device).float()
            with torch.inference_mode():
                values = {
                    name: producer_features(model, sensor, delta) for name, model in models.items()
                }
            for local, index in enumerate(selected):
                output[str(records[index]["observation_id"])] = {
                    f"{name}.{key}": value[local].detach().cpu()
                    for name, features in values.items()
                    for key, value in features.items()
                    if isinstance(value, torch.Tensor)
                } | {"rgb": sensor[local, -1].detach().cpu(), "dt": delta[local, -1].detach().cpu()}
    return output


def run(args: argparse.Namespace) -> dict[str, Any]:
    began = time.perf_counter()
    panel_sha_before = _sha256(args.panel)
    expected_panel_sha256 = getattr(args, "expected_panel_sha256", None) or PINNED_PANEL_SHA256
    if panel_sha_before != expected_panel_sha256:
        raise RuntimeError("panel differs from pinned pre-output identity")
    frozen = json.loads(args.panel.read_text(encoding="utf-8"))["folds"][str(args.fold)]
    allowed = [token for role in ("P", "H", "V") for token in frozen[role]["tokens"]]
    rows = _filtered_rows(args.role_rows, HISTORY_COLUMNS, allowed)
    lookup = {str(token): index for index, token in enumerate(rows.sample_token.astype(str))}
    roles = {
        role: rows.iloc[[lookup[token] for token in frozen[role]["tokens"]]].reset_index(drop=True)
        for role in ("P", "H", "V")
    }
    if _sha256(args.panel) != panel_sha_before:
        raise RuntimeError("panel changed")
    reader = TarFrameReader(args.eap_root, max_open=8)
    try:
        p_targets = _load_targets(args.role_rows, frozen["P"]["tokens"])
        roles["P"]["target_ttc"] = roles["P"].sample_token.astype(str).map(p_targets)
        decoded = {
            role: [
                decode_query(row, eap_root=args.eap_root, reader=reader)
                for row in frame.to_dict("records")
            ]
            for role, frame in roles.items()
        }
        teacher = _teacher(roles["P"], args.teacher_receipt)
        train_batches = _batches(roles["P"], decoded["P"], teacher)
        models: dict[str, torch.nn.Module] = {}
        stages: dict[str, Any] = {}
        for fit in ("R_A5", "R_C2F"):
            models[fit], stages[fit] = _fit_producer(
                fit, train_batches, args.recipe, args.device, len(roles["P"])
            )

        observations: dict[str, dict[str, Any]] = {}
        histories: dict[str, list[list[str]]] = {}
        for role, frame in roles.items():
            histories[role] = []
            for row in frame.to_dict("records"):
                selected = history_observations(row)[-8:]
                histories[role].append([str(item["observation_id"]) for item in selected])
                for item in selected:
                    identity = str(item["observation_id"])
                    item = dict(item)
                    item["_root"], item["_reader"] = args.eap_root, reader
                    observations.setdefault(identity, item)
        observation_list = list(observations.values())
        inferred = _infer_records(models, observation_list, args.device)
        # PAIR_R is trained on current P observations only.
        p_ids = [history[-1] for history in histories["P"]]
        p_a5 = [inferred[i] for i in p_ids]
        pair_x = torch.stack(
            [
                pair133(
                    v["R_A5.token128"],
                    v["dt"],
                    torch.stack(
                        (
                            v["R_A5.support"][-1],
                            torch.minimum(v["R_A5.support"][-2], v["R_A5.support"][-1]),
                        )
                    ),
                )
                for v in p_a5
            ]
        )
        target = {
            "P": expert_phase_from_ttc(roles["P"].target_ttc.to_numpy(np.float64)).astype(
                np.float32
            )
        }
        pair_model, stages["PAIR_R"] = _fit_pair(
            pair_x,
            target["P"],
            roles["P"].sequence_id.astype(str).tolist(),
            roles["P"].sample_token.astype(str).tolist(),
            math.ceil(6840 * len(roles["P"]) / 53890),
        )
        raw17: dict[str, np.ndarray] = {}
        expert: dict[str, np.ndarray] = {}
        for identity, values in inferred.items():
            a5_support = values["R_A5.support"]
            px = pair133(
                values["R_A5.token128"],
                values["dt"],
                torch.stack((a5_support[-1], torch.minimum(a5_support[-2], a5_support[-1]))),
            )
            with torch.inference_mode():
                pp = pair_model(PairFeatureBatch(px[None]))[0]
            ex = torch.stack((values["R_A5.point_phase"], values["R_C2F.point_phase"], pp))

            def diag(prefix: str, source: dict[str, torch.Tensor] = values) -> torch.Tensor:
                return torch.stack(
                    (
                        source[f"{prefix}.flow"],
                        source[f"{prefix}.margin"],
                        source[f"{prefix}.log_variance"],
                    )
                )

            raw17[identity] = rgb_phase17(
                values["rgb"][None], diag("R_A5")[None], diag("R_C2F")[None], ex[None]
            )[0].numpy()
            expert[identity] = ex.numpy()
        h_targets = _load_targets(args.role_rows, frozen["H"]["tokens"])
        roles["H"]["target_ttc"] = roles["H"].sample_token.astype(str).map(h_targets)
        target["H"] = expert_phase_from_ttc(roles["H"].target_ttc.to_numpy(np.float64)).astype(
            np.float32
        )
        h_unique = sorted({identity for history in histories["H"] for identity in history})
        mean = np.stack([raw17[i] for i in h_unique]).mean(0, dtype=np.float64).astype(np.float32)
        scale = np.stack([raw17[i] for i in h_unique]).std(0, dtype=np.float64).astype(np.float32)
        scale = np.where(scale > 1e-6, scale, 1).astype(np.float32)

        caches: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        for role, frame in roles.items():
            x = np.zeros((len(frame), 8, 17), np.float32)
            timing = np.zeros((len(frame), 8, 4), np.float32)
            valid = np.zeros((len(frame), 8), np.bool_)
            current = np.empty((len(frame), 3), np.float32)
            for row_id, (row, history) in enumerate(
                zip(frame.to_dict("records"), histories[role], strict=True)
            ):
                obs = [observations[i] for i in history]
                length = len(history)
                x[row_id, -length:] = [(raw17[i] - mean) / scale for i in history]
                valid[row_id, -length:] = True
                timing[row_id, -length:] = clock_features(
                    [int(o["anchor_us"]) for o in obs],
                    [int(max(o["producer_available_us"])) for o in obs],
                    int(row["query_time_us"]),
                )
                current[row_id] = expert[history[-1]]
            caches[role] = x, timing, valid, current

        # Exact R_CTX optimizer with real L1/L5 histories.
        torch.manual_seed(7)
        ctx = TemporalRefiner(TemporalConfig(17, 160, "gru", "residual")).to(args.device)
        optimizer = torch.optim.AdamW(ctx.parameters(), lr=3e-4, weight_decay=1e-3, foreach=False)
        hx, ht, hv, he = [torch.from_numpy(v).to(args.device) for v in caches["H"]]
        hy = torch.from_numpy(target["H"]).to(args.device)
        mass = torch.from_numpy(np.full(len(hy), 1 / len(hy), np.float32)).to(args.device)
        updates = math.ceil(2500 * len(hy) / 18422)
        gen = torch.Generator().manual_seed(7)
        ctx_started = time.perf_counter()
        for _update in range(1, updates + 1):
            ids = torch.randint(len(hy), (128,), generator=gen).to(args.device)
            optimizer.zero_grad(set_to_none=True)
            loss = training_loss(
                ctx(hx[ids], ht[ids], hv[ids], he[ids]), hy[ids], he[ids], mass[ids], len(hy)
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ctx.parameters(), 1.0)
            optimizer.step()
        stages["R_CTX"] = {"updates": updates, "seconds": time.perf_counter() - ctx_started}
        states, widths = {}, {}
        for role in ("H", "V"):
            tensors = [torch.from_numpy(v).to(args.device) for v in caches[role]]
            block, width, _ = frozen_context_state(ctx.eval(), *tensors)
            states[role], widths[role] = block[:, 160:170].cpu().numpy(), width.cpu().numpy()
        geometry = {role: _geometry(roles[role]) for role in ("P", "H", "V")}
        design = {
            role: np.concatenate((scaled_phase20(states[role])[:, :10], geometry[role]), 1)
            for role in ("H", "V")
        }
        h_truth = roles["H"].target_ttc.to_numpy(np.float64)
        hm = band_mass(h_truth)
        head = fit_head(design["H"], states["H"][:, 0], widths["H"], target["H"], hm, seed=7)
        control = predict_head(head.state_dict, design["V"], states["V"][:, 0], widths["V"])["ttc"]
        boost_cfg = json.loads(args.boost_protocol.read_text(encoding="utf-8"))["candidate"]
        boost_truth = np.concatenate((roles["P"].target_ttc.to_numpy(np.float64), h_truth))
        boost_geometry = np.concatenate((geometry["P"], geometry["H"]), axis=0)
        boost_model = fit_boost(boost_geometry, boost_truth, band_mass(boost_truth), boost_cfg)
        boost = boost_model.predict_ttc(geometry["V"])
        activated = agreement_mask(control, boost, 2.0)
        candidate = np.where(activated, phase_blend(control, boost), control)
        # Persist and hash the target-free V outputs before labels become available.
        args.output_dir.mkdir(parents=True, exist_ok=False)
        checkpoint = args.output_dir / "CHECKPOINT.pt"
        torch.save(
            {
                "schema": "phase_ttc_dev32_mixed_fold_checkpoint_v1",
                "fold": args.fold,
                "panel_sha256": panel_sha_before,
                "producer": {name: model.state_dict() for name, model in models.items()},
                "pair": pair_model.state_dict(),
                "context": ctx.state_dict(),
                "head": head.state_dict,
                "normalization_mean": mean,
                "normalization_scale": scale,
                "boost_estimator": boost_model.estimator,
                "boost_recipe": boost_cfg,
            },
            checkpoint,
        )
        checkpoint_sha256 = _sha256(checkpoint)
        blind_predictions = args.output_dir / "BLIND_PREDICTIONS.npz"
        np.savez_compressed(
            blind_predictions,
            sample_token=roles["V"].sample_token.to_numpy(str),
            sequence_id=roles["V"].sequence_id.to_numpy(str),
            control=control,
            boost=boost,
            activated=activated,
            agreement=candidate,
        )
        blind_sha256 = _sha256(blind_predictions)
        with np.load(blind_predictions, allow_pickle=False) as archive:
            if _sha256(blind_predictions) != blind_sha256 or not np.array_equal(
                archive["sample_token"], roles["V"].sample_token.to_numpy(str)
            ):
                raise RuntimeError("blind prediction read-back failed before V opening")
        if args.predict_only:
            result = {
                "schema": "phase_ttc_dev32_mixed_fold_blind_v1",
                "status": "BLIND_COMPLETE",
                "fold": args.fold,
                "rows_per_role": {role: len(frame) for role, frame in roles.items()},
                "history_lengths": {role: sorted(set(map(len, histories[role]))) for role in roles},
                "stages": stages,
                "activation_rows": int(activated.sum()),
                "blind_predictions_sha256": blind_sha256,
                "checkpoint_sha256": checkpoint_sha256,
                "seconds": time.perf_counter() - began,
                "panel_sha256_before": panel_sha_before,
                "panel_sha256_after": _sha256(args.panel),
                "parquet_pushdown": True,
                "v_targets_loaded_after_prediction": False,
                "v_targets_loaded": False,
                "boost_fit_roles": ["P", "H"],
            }
            (args.output_dir / "BLIND_RESULTS.json").write_text(
                json.dumps(json_safe(result), indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            print(json.dumps(result, indent=2, default=str))
            return result
        # V labels are loaded only after every prediction is physically frozen.
        v_targets = _load_targets(args.role_rows, frozen["V"]["tokens"])
        truth = roles["V"].sample_token.astype(str).map(v_targets).to_numpy(np.float64)
        predictions = args.output_dir / "SCORED_PREDICTIONS.npz"
        np.savez_compressed(
            predictions,
            sample_token=roles["V"].sample_token.to_numpy(str),
            truth_ttc=truth,
            control=control,
            boost=boost,
            activated=activated,
            agreement=candidate,
        )
        result = {
            "schema": "phase_ttc_dev32_mixed_fold_v1",
            "status": "COMPLETE",
            "fold": args.fold,
            "rows_per_role": {role: len(frame) for role, frame in roles.items()},
            "history_lengths": {role: sorted(set(map(len, histories[role]))) for role in roles},
            "stages": stages,
            "activation_rows": int(activated.sum()),
            "scores": {
                "control": summarize(truth, control),
                "agreement": summarize(truth, candidate),
            },
            "predictions_sha256": _sha256(predictions),
            "blind_predictions_sha256": blind_sha256,
            "checkpoint_sha256": checkpoint_sha256,
            "seconds": time.perf_counter() - began,
            "panel_sha256_before": panel_sha_before,
            "panel_sha256_after": _sha256(args.panel),
            "parquet_pushdown": True,
            "v_targets_loaded_after_prediction": True,
            "boost_fit_roles": ["P", "H"],
        }
        (args.output_dir / "RESULTS.json").write_text(
            json.dumps(json_safe(result), indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(json.dumps(result, indent=2, default=str))
        return result
    finally:
        reader.close()


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel", type=Path, required=True)
    p.add_argument("--role-rows", type=Path, action="append", required=True)
    p.add_argument("--eap-root", type=Path, required=True)
    p.add_argument("--teacher-receipt", type=Path, required=True)
    p.add_argument("--recipe", type=Path, required=True)
    p.add_argument("--boost-protocol", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--fold", type=int, required=True)
    p.add_argument("--device", type=torch.device, default=torch.device("cuda"))
    p.add_argument("--expected-panel-sha256")
    p.add_argument("--predict-only", action="store_true")
    return p


if __name__ == "__main__":
    run(parser().parse_args())
