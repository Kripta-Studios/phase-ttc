"""Execute a predeclared reduced dev32 fold through the exact RGB S7 chain.

The population is deliberately small (32 T2 rows per disjoint P/H/V role), but
the learned chain is the released one: R_A5/R_C2F, PAIR_R, R_CTX,
RGB_GEO_BAND, clean boost and agreement.  Context is a valid causal one-slot
history; this is a compute pilot, not a full-population scientific result.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional

from e_jepa_ttc.data.object_event_v4 import ObjectEventV4Batch
from e_jepa_ttc.data.stage61_pair_feature_cache import PairFeatureBatch
from e_jepa_ttc.rgb_port.features import pair133, rgb_phase17
from e_jepa_ttc.simplex_t.expert_phase import expert_phase_from_ttc
from e_jepa_ttc.simplex_t.model import TemporalConfig, TemporalRefiner, training_loss
from e_jepa_ttc.training.incremental_residual import deterministic_sequence_grouped_schedule
from e_jepa_ttc.training.stage61_pair_head import CachedPairDirectPhase
from operational.agreement_blend.evaluate import agreement_mask, phase_blend
from operational.clean_ttc_boost.run import fit_boost
from operational.dev32_teacher import Dev32FoldTeacherView
from operational.final_refit.features import frozen_context_state
from operational.phase_geometry.heads import fit_head, predict_head
from operational.phase_geometry.metrics import json_safe, summarize
from operational.phase_geometry.variants import scaled_phase20
from operational.phase_geometry.weights import band_mass
from operational.rgb_port.train_producers import producer_features

from .pilot import _folds, _read_role_rows, sha256
from .reduced_fold import _batch, _decode, _fit, _geometry, _select


def _group_mass(groups: np.ndarray) -> np.ndarray:
    names = np.asarray(groups).astype(str)
    _, inverse, counts = np.unique(names, return_inverse=True, return_counts=True)
    return (1.0 / (len(counts) * counts[inverse])).astype(np.float32)


def _outputs(
    model: torch.nn.Module, batch: ObjectEventV4Batch, device: torch.device
) -> dict[str, torch.Tensor]:
    with torch.inference_mode():
        return {
            key: value.detach().cpu()
            for key, value in producer_features(
                model, batch.events.to(device).float(), batch.delta_t_s.to(device).float()
            ).items()
            if isinstance(value, torch.Tensor)
        }


def _pair_features(out: dict[str, torch.Tensor], batch: ObjectEventV4Batch) -> torch.Tensor:
    dt = batch.delta_t_s[:, -1].float()
    support = out["support"].float()
    return pair133(
        out["token128"].float(),
        dt,
        torch.stack((support[:, -1], torch.minimum(support[:, -2], support[:, -1])), -1),
    )


def _fit_pair(
    features: torch.Tensor,
    truth: np.ndarray,
    groups: list[str],
    tokens: list[str],
    updates: int,
) -> tuple[CachedPairDirectPhase, dict[str, Any]]:
    schedule, schedule_sha = deterministic_sequence_grouped_schedule(
        groups, tokens, seed=7, batch_size=32, updates=updates
    )
    torch.manual_seed(7)
    model = CachedPairDirectPhase(dropout=0.05).float().train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4, foreach=False)
    x = PairFeatureBatch(features.float())
    y = torch.from_numpy(truth.astype(np.float32))
    losses: list[float] = []
    started = time.perf_counter()
    for ids_array in schedule:
        ids = torch.from_numpy(ids_array)
        optimizer.zero_grad(set_to_none=True)
        loss = functional.smooth_l1_loss(model(PairFeatureBatch(x.features[ids])), y[ids])
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    return model.eval(), {
        "updates": updates,
        "seconds": time.perf_counter() - started,
        "final_loss": losses[-1],
        "seed": 7,
        "batch_schedule_sha256": schedule_sha,
    }


def _diagnostics(out: dict[str, torch.Tensor]) -> torch.Tensor:
    return torch.stack((out["flow"], out["margin"], out["log_variance"]), -1).float()


def _phase17(
    decoded: list[dict[str, Any]],
    a5: dict[str, torch.Tensor],
    c2f: dict[str, torch.Tensor],
    pair_model: CachedPairDirectPhase,
    pair_x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    with torch.inference_mode():
        pair_phase = pair_model(PairFeatureBatch(pair_x.float()))
    experts = torch.stack((a5["point_phase"], c2f["point_phase"], pair_phase), -1).float()
    current_rgb = torch.from_numpy(np.stack([x["rgb"][-1] for x in decoded])).float()
    return rgb_phase17(current_rgb, _diagnostics(a5), _diagnostics(c2f), experts), experts


def _fit_context(
    features: np.ndarray,
    experts: np.ndarray,
    truth: np.ndarray,
    groups: np.ndarray,
    updates: int,
    device: torch.device,
) -> tuple[TemporalRefiner, dict[str, Any]]:
    torch.manual_seed(7)
    model = TemporalRefiner(TemporalConfig(17, 160, "gru", "residual")).to(device).float().train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-3, foreach=False)
    x = torch.from_numpy(features[:, None].astype(np.float32)).to(device)
    e = torch.from_numpy(experts.astype(np.float32)).to(device)
    y = torch.from_numpy(truth.astype(np.float32)).to(device)
    timing = torch.zeros((len(x), 1, 4), device=device)
    valid = torch.ones((len(x), 1), dtype=torch.bool, device=device)
    mass = torch.from_numpy(_group_mass(groups)).to(device)
    generator = torch.Generator().manual_seed(7)
    losses: list[float] = []
    started = time.perf_counter()
    for update in range(1, updates + 1):
        ids_cpu = torch.randint(len(x), (128,), generator=generator)
        ids = ids_cpu.to(device)
        warmup = math.ceil(100 * updates / 2500)
        if update <= warmup:
            lr = 3e-4 * update / warmup
        else:
            progress = (update - warmup) / max(1, updates - warmup)
            lr = 3e-5 + (3e-4 - 3e-5) * (1 + math.cos(math.pi * progress)) / 2
        optimizer.param_groups[0]["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        output = model(x[ids], timing[ids], valid[ids], e[ids])
        loss = training_loss(output, y[ids], e[ids], mass[ids], len(x))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        losses.append(float(loss.detach()))
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return model.eval(), {
        "updates": updates,
        "seconds": time.perf_counter() - started,
        "final_loss": losses[-1],
        "seed": 7,
    }


def _state(
    model: TemporalRefiner, features: np.ndarray, experts: np.ndarray, device: torch.device
) -> tuple[np.ndarray, np.ndarray]:
    x = torch.from_numpy(features[:, None].astype(np.float32)).to(device)
    timing = torch.zeros((len(x), 1, 4), device=device)
    valid = torch.ones((len(x), 1), dtype=torch.bool, device=device)
    e = torch.from_numpy(experts.astype(np.float32)).to(device)
    block, width, _ = frozen_context_state(model, x, timing, valid, e)
    return block[:, 160:170].cpu().numpy(), width.cpu().numpy()


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    runner_sha256_before_fit = sha256(Path(__file__))
    protocol_sha256_before_fit = sha256(args.protocol)
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    panel = json.loads(args.panel.read_text(encoding="utf-8"))
    partition = json.loads(args.partition.read_text(encoding="utf-8"))
    blocks = _folds(protocol)
    dev = set(map(str, partition["development_sequence_ids"]))
    sealed = set(map(str, partition["sealed_sequence_ids"]))
    roles = {
        "P": _select(
            _read_role_rows(
                args.role_rows, dev - blocks[args.outer_fold] - blocks[args.inner_fold]
            ),
            args.rows,
        ),
        "H": _select(_read_role_rows(args.role_rows, blocks[args.inner_fold] & dev), args.rows),
        "V": _select(_read_role_rows(args.role_rows, blocks[args.outer_fold] & dev), args.rows),
    }
    if any(set(frame.sequence_id.astype(str)) & sealed for frame in roles.values()):
        raise RuntimeError("sealed/test sequence entered pilot")
    identities = {
        role: hashlib.sha256("\n".join(frame.sample_token.astype(str)).encode()).hexdigest()
        for role, frame in roles.items()
    }
    if identities != panel["role_token_sha256"]:
        raise RuntimeError("deterministic role identities differ from frozen replay panel")
    decoded = {role: _decode(frame, args.eap_root) for role, frame in roles.items()}
    teacher_receipt_initial_sha256 = sha256(args.teacher_receipt)
    teacher_started = time.perf_counter()
    teacher_view = Dev32FoldTeacherView(args.teacher_receipt)
    relation, valid = teacher_view.batch(roles["P"].sample_token.astype(str).tolist())
    teacher_seconds = time.perf_counter() - teacher_started
    batches = {
        role: _batch(
            frame,
            decoded[role],
            (torch.from_numpy(relation), torch.from_numpy(valid)) if role == "P" else None,
        )
        for role, frame in roles.items()
    }
    models: dict[str, torch.nn.Module] = {}
    producer_runs: dict[str, Any] = {}
    for fit_id in ("R_A5", "R_C2F"):
        models[fit_id], producer_runs[fit_id] = _fit(fit_id, batches["P"], args.recipe, args.device)
    if sha256(args.teacher_receipt) != teacher_receipt_initial_sha256:
        raise RuntimeError("teacher receipt changed after pre-fit admission")
    outputs = {
        role: {fit: _outputs(model, batches[role], args.device) for fit, model in models.items()}
        for role in roles
    }
    pair_x = {role: _pair_features(outputs[role]["R_A5"], batches[role]) for role in roles}
    target = {
        role: expert_phase_from_ttc(roles[role].target_ttc.to_numpy(np.float64)).astype(np.float32)
        for role in roles
    }
    pair_updates = math.ceil(6840 * args.rows / 53890)
    pair_model, pair_run = _fit_pair(
        pair_x["P"],
        target["P"],
        roles["P"].sequence_id.astype(str).tolist(),
        roles["P"].sample_token.astype(str).tolist(),
        pair_updates,
    )
    raw17: dict[str, np.ndarray] = {}
    experts: dict[str, np.ndarray] = {}
    for role in roles:
        value, expert = _phase17(
            decoded[role], outputs[role]["R_A5"], outputs[role]["R_C2F"], pair_model, pair_x[role]
        )
        raw17[role], experts[role] = value.numpy(), expert.numpy()
    mean = raw17["H"].mean(0, dtype=np.float64).astype(np.float32)
    scale = raw17["H"].std(0, dtype=np.float64).astype(np.float32)
    scale = np.where(scale > 1e-6, scale, 1.0).astype(np.float32)
    normalized = {
        role: ((value - mean) / scale).astype(np.float32) for role, value in raw17.items()
    }
    ctx_updates = math.ceil(2500 * args.rows / 18422)
    ctx, ctx_run = _fit_context(
        normalized["H"],
        experts["H"],
        target["H"],
        roles["H"].sequence_id.to_numpy(str),
        ctx_updates,
        args.device,
    )
    states, widths = {}, {}
    for role in ("H", "V"):
        states[role], widths[role] = _state(ctx, normalized[role], experts[role], args.device)
    geometry = {role: _geometry(roles[role]) for role in ("H", "V")}
    design = {
        role: np.concatenate((scaled_phase20(states[role])[:, :10], geometry[role]), 1)
        for role in ("H", "V")
    }
    mass = band_mass(roles["H"].target_ttc.to_numpy(np.float64))
    head = fit_head(design["H"], states["H"][:, 0], widths["H"], target["H"], mass, seed=7)
    control = predict_head(head.state_dict, design["V"], states["V"][:, 0], widths["V"])["ttc"]
    boost_protocol = json.loads(args.boost_protocol.read_text(encoding="utf-8"))
    boost = fit_boost(
        geometry["H"], roles["H"].target_ttc.to_numpy(np.float64), mass, boost_protocol["candidate"]
    ).predict_ttc(geometry["V"])
    activated = agreement_mask(control, boost, 2.0)
    candidate = np.where(activated, phase_blend(control, boost), control)
    truth = roles["V"].target_ttc.to_numpy(np.float64)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    checkpoints = args.output_dir / "CHECKPOINTS.pt"
    torch.save(
        {
            "R_A5": models["R_A5"].state_dict(),
            "R_C2F": models["R_C2F"].state_dict(),
            "PAIR_R": pair_model.state_dict(),
            "R_CTX": ctx.state_dict(),
            "RGB_GEO_BAND": head.state_dict,
        },
        checkpoints,
    )
    predictions = args.output_dir / "PREDICTIONS.npz"
    np.savez_compressed(
        predictions,
        sample_token=roles["V"].sample_token.to_numpy(str),
        sequence_id=roles["V"].sequence_id.to_numpy(str),
        truth_ttc=truth,
        s7_control=control,
        clean_boost=boost,
        activated=activated,
        s7_agreement=candidate,
    )
    result = {
        "schema": "phase_ttc_dev32_outer_complete_components_reduced_fold_v1",
        "status": "COMPLETE_SCORED_ORIGINAL_COMPONENTS_REDUCED_PANEL",
        "scope": (
            "32 deterministic T2 rows per disjoint P/H/V; original component architectures "
            "and reduced-exposure recipes; causal L1 R_CTX history versus official up-to-L8; "
            "not equivalent to official S7 and not full-population evidence"
        ),
        "lineage": {
            "runner_sha256_before_fit": runner_sha256_before_fit,
            "protocol_sha256_before_fit": protocol_sha256_before_fit,
            "panel": str(args.panel),
            "panel_sha256_before_fit": sha256(args.panel),
            "panel_was_frozen_after_an_earlier_diagnostic_replay": True,
        },
        "roles": {
            role: {
                "rows": len(frame),
                "sequences": sorted(set(frame.sequence_id.astype(str))),
                "tokens_sha256": identities[role],
            }
            for role, frame in roles.items()
        },
        "teacher": {
            "receipt": str(args.teacher_receipt),
            "receipt_sha256_before_fit": teacher_receipt_initial_sha256,
            "receipt_sha256_after_fit": sha256(args.teacher_receipt),
            "read_seconds": teacher_seconds,
            "historical_exact_for_selected_dev32_rows": True,
            "upstream_conversion_opened_mixed_train40_shards": True,
            "saved_targets_dev32_only": True,
            "sealed8_targets_or_labels_used_by_this_fit": False,
        },
        "stages": {
            "R_A5": producer_runs["R_A5"],
            "R_C2F": producer_runs["R_C2F"],
            "PAIR_R": pair_run,
            "R_CTX": ctx_run,
            "RGB_GEO_BAND": {"updates": head.updates, "seconds": head.seconds},
        },
        "history_slots": 1,
        "normalizer_fit_role": "H",
        "sealed_or_test_rows_opened": 0,
        "activation": {"rows": int(activated.sum()), "rate": float(activated.mean())},
        "scores": {
            "s7_control": summarize(truth, control),
            "s7_agreement": summarize(truth, candidate),
        },
        "checkpoints_sha256": sha256(checkpoints),
        "predictions_sha256": sha256(predictions),
        "timing_seconds": {"total": time.perf_counter() - started},
        "prohibitions_observed": {
            "trained_producer_cache_read": False,
            "historical_checkpoint_loaded": False,
            "test_opened": False,
            "runpod_reserved": False,
        },
    }
    (args.output_dir / "RESULTS.json").write_text(
        json.dumps(json_safe(result), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({"status": result["status"], "timing": result["timing_seconds"]}, indent=2))
    return result


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    for name in (
        "protocol",
        "partition",
        "panel",
        "eap-root",
        "teacher-receipt",
        "recipe",
        "boost-protocol",
        "output-dir",
    ):
        value.add_argument(f"--{name}", type=Path, required=True)
    value.add_argument("--role-rows", type=Path, action="append", required=True)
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
