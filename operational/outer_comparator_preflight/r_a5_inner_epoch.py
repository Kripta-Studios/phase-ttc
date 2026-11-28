"""Run one exact train-only R_A5 epoch for a matching frozen inner split."""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import platform
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from e_jepa_ttc.losses.causal_scale_ttc import CausalScaleTTCLossConfig
from e_jepa_ttc.training.causal_scale_eap import _autocast, _foreground_only_loss_config
from operational.independent_refit.fitter import state_tensor_sha256
from operational.rgb_port.recipe import ProducerRecipe
from operational.rgb_port.run import make_bound_rgb_producer_source
from operational.rgb_port.train_producers import (
    _epoch_order,
    _producer_loss,
    _validate_batch,
    build_producer,
    resolved_recipe,
)
from operational.rgb_port_revision.loss import EffectiveSource

PARITY_DEPENDENCY_PATHS = frozenset(
    {
        "configs/rgb_port/producers.json",
        "operational/rgb_port/recipe.py",
        "operational/rgb_port/run.py",
        "operational/rgb_port/train_producers.py",
        "operational/rgb_port_revision/loss.py",
        "src/e_jepa_ttc/data/object_event_v4.py",
        "src/e_jepa_ttc/distillation/dinov3_relational.py",
        "src/e_jepa_ttc/losses/causal_scale_ttc.py",
        "src/e_jepa_ttc/models/causal_scale_ttc.py",
        "src/e_jepa_ttc/reproducibility.py",
        "src/e_jepa_ttc/rgb_port/data.py",
        "src/e_jepa_ttc/training/causal_scale_eap.py",
    }
)


def file_sha256(path: Path) -> str:
    """Return SHA-256 without loading a large artifact at once."""

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compare_frozen_roles(
    query_index: pd.DataFrame,
    protocol: dict[str, Any],
    *,
    outer_fold: int,
    inner_validation_fold: int,
) -> dict[str, Any]:
    """Require exact P/H/V equality with one frozen nested split."""

    blocks = {
        index: set(map(str, protocol["outer_design"][f"fold_{index}"]))
        for index in range(int(protocol["outer_design"]["folds"]))
    }
    observed = {
        role: set(
            query_index.loc[query_index["role"].astype(str) == role, "sequence_id"].astype(str)
        )
        for role in ("P", "H", "V")
    }
    expected = {
        "V": blocks[outer_fold],
        "H": blocks[inner_validation_fold],
        "P": set().union(
            *(
                block
                for index, block in blocks.items()
                if index not in {outer_fold, inner_validation_fold}
            )
        ),
    }
    if observed != expected:
        raise ValueError("RGB P/H/V roles do not exactly equal the requested nested split")
    return {
        "status": "EXACT_MATCH",
        "outer_fold": outer_fold,
        "inner_validation_fold": inner_validation_fold,
        "train_role": "P",
        "validation_role": "H",
        "outer_role": "V",
        "sequence_counts": {role: len(values) for role, values in observed.items()},
        "row_counts": {
            role: int((query_index["role"].astype(str) == role).sum())
            for role in ("P", "H", "V")
        },
    }


def _one_historical_update(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    source: EffectiveSource,
    indices: list[int],
    recipe: ProducerRecipe,
    loss_config: CausalScaleTTCLossConfig,
    device: torch.device,
) -> tuple[float, dict[str, torch.Tensor]]:
    """Delegate batching and reduction to the exact historical corrected path."""

    optimizer.zero_grad(set_to_none=True)
    batch = source.batch(indices, "rgb").to(device)
    _validate_batch(batch, recipe)
    with _autocast(device, str(recipe.training_config["precision"])):
        total, _ = _producer_loss(model, batch, loss_config)
    total.backward()
    gradients = {
        name: parameter.grad.detach().clone()
        for name, parameter in model.named_parameters()
        if parameter.grad is not None
    }
    torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        float(recipe.training_config["grad_clip_norm"]),
        error_if_nonfinite=True,
    )
    optimizer.step()
    return float(total.detach().float().cpu()), gradients


def verify_historical_step_parity(
    source: EffectiveSource, recipe: ProducerRecipe, *, device: torch.device
) -> dict[str, Any]:
    """Compare wrapper versus the literal historical path for three mixed-T updates."""

    t2 = [index for index, count in enumerate(source.frame_counts) if int(count) == 2]
    t3 = [index for index, count in enumerate(source.frame_counts) if int(count) == 3]
    batches = [t2[start : start + 16] + t3[start : start + 16] for start in (0, 16, 32)]
    if any(len(indices) != 32 for indices in batches):
        raise ValueError("Mixed T2/T3 parity fixture is incomplete")
    torch.manual_seed(recipe.seed)
    torch.cuda.manual_seed_all(recipe.seed)
    wrapped = build_producer(recipe).to(device).train()
    reference = build_producer(recipe).to(device).train()
    reference.load_state_dict(wrapped.state_dict(), strict=True)
    wrapped_opt = torch.optim.AdamW(
        wrapped.parameters(),
        lr=float(recipe.training_config["learning_rate"]),
        weight_decay=float(recipe.training_config["weight_decay"]),
    )
    reference_opt = torch.optim.AdamW(
        reference.parameters(),
        lr=float(recipe.training_config["learning_rate"]),
        weight_decay=float(recipe.training_config["weight_decay"]),
    )
    loss_config = _foreground_only_loss_config(CausalScaleTTCLossConfig(**recipe.loss_config))
    losses: list[float] = []
    for indices in batches:
        cpu_rng = torch.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state_all()
        wrapped_loss, wrapped_gradients = _one_historical_update(
            wrapped, wrapped_opt, source, indices, recipe, loss_config, device
        )
        torch.set_rng_state(cpu_rng)
        torch.cuda.set_rng_state_all(cuda_rng)
        reference_opt.zero_grad(set_to_none=True)
        batch = source.batch(indices, "rgb").to(device)
        _validate_batch(batch, recipe)
        with _autocast(device, str(recipe.training_config["precision"])):
            total, _ = _producer_loss(reference, batch, loss_config)
        total.backward()
        reference_gradients = {
            name: parameter.grad.detach().clone()
            for name, parameter in reference.named_parameters()
            if parameter.grad is not None
        }
        torch.nn.utils.clip_grad_norm_(
            reference.parameters(),
            float(recipe.training_config["grad_clip_norm"]),
            error_if_nonfinite=True,
        )
        reference_opt.step()
        reference_loss = float(total.detach().float().cpu())
        if wrapped_loss != reference_loss or wrapped_gradients.keys() != reference_gradients.keys():
            raise RuntimeError("Historical loss/gradient parity differs")
        if any(
            not torch.equal(wrapped_gradients[name], reference_gradients[name])
            for name in wrapped_gradients
        ):
            raise RuntimeError("Historical gradient tensors differ")
        if any(
            not torch.equal(wrapped.state_dict()[name], reference.state_dict()[name])
            for name in wrapped.state_dict()
        ):
            raise RuntimeError("Historical optimizer weights differ")
        losses.append(wrapped_loss)
    return {
        "status": "PASS_EXACT_THREE_MIXED_T_UPDATES",
        "updates": 3,
        "batch_size": 32,
        "t2_per_batch": 16,
        "t3_per_batch": 16,
        "losses_equal": True,
        "gradients_bit_equal": True,
        "weights_bit_equal": True,
        "final_model_state_sha256": state_tensor_sha256(wrapped.state_dict()),
        "losses": losses,
    }


def run_epoch(
    *,
    p_manifest: Path,
    query_index_path: Path,
    protocol_path: Path,
    recipe_path: Path,
    authority_path: Path,
    parity_receipt_path: Path,
    output_dir: Path,
    outer_fold: int,
    inner_validation_fold: int,
) -> dict[str, Any]:
    """Train fresh R_A5 for exactly one P-only epoch and checkpoint it."""

    process_started = time.perf_counter()
    start_time = datetime.now(UTC).isoformat()
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    metadata = pd.read_parquet(query_index_path, columns=["sequence_id", "role"])
    role_match = compare_frozen_roles(
        metadata,
        protocol,
        outer_fold=outer_fold,
        inner_validation_fold=inner_validation_fold,
    )
    manifest = json.loads(p_manifest.read_text(encoding="utf-8"))
    if set(map(str, manifest["group_ids"])) != set(
        metadata.loc[metadata["role"].astype(str) == "P", "sequence_id"].astype(str)
    ):
        raise ValueError("P manifest sequences differ from exact inner-train role")
    recipe = resolved_recipe(
        recipe_path,
        fit_id="R_A5",
        producer_population=int(manifest["population_size"]),
        role_manifest_sha256=file_sha256(p_manifest),
        microbatch_size=32,
    )
    if (
        recipe.seed != 7
        or recipe.epochs != 18
        or recipe.modality != "rgb"
        or recipe.effective_batch_size != 32
    ):
        raise ValueError("Frozen R_A5 recipe differs")
    # Authority is included as immutable provenance; no validation/outer source is constructed.
    authority_sha256 = file_sha256(authority_path)
    raw_source = make_bound_rgb_producer_source(p_manifest)
    if raw_source.population_size != 53_890 or set(raw_source.dataset.rows[0]) == set():
        raise ValueError("P-only R_A5 population differs")
    p_sequences = {str(row["sequence_id"]) for row in raw_source.dataset.rows}
    if p_sequences != set(map(str, manifest["group_ids"])):
        raise ValueError("P source opened a non-train sequence")
    revision_sha256 = file_sha256(Path(__file__))
    source = EffectiveSource(raw_source, recipe, revision_sha256)
    parity = json.loads(parity_receipt_path.read_text(encoding="utf-8"))
    core_sha256 = hashlib.sha256(
        inspect.getsource(_one_historical_update).encode("utf-8")
    ).hexdigest()
    if (
        parity.get("status") != "PASS_EXACT_THREE_MIXED_T_UPDATES"
        or parity.get("training_core_sha256") != core_sha256
        or parity.get("gradients_bit_equal") is not True
        or parity.get("weights_bit_equal") is not True
    ):
        raise ValueError("External historical-step parity receipt differs")
    repository = Path(__file__).resolve().parents[2]
    dependencies = parity.get("dependencies")
    if (
        not isinstance(dependencies, dict)
        or set(dependencies) != PARITY_DEPENDENCY_PATHS
        or any(
        file_sha256(repository / relative) != digest
        for relative, digest in dependencies.items()
        )
    ):
        raise ValueError("Historical-step parity dependencies changed")
    device = torch.device("cuda")
    if not torch.cuda.is_available():
        raise RuntimeError("One-epoch R_A5 measurement requires allocated CUDA")
    torch.manual_seed(recipe.seed)
    torch.cuda.manual_seed_all(recipe.seed)
    generator = torch.Generator(device="cpu").manual_seed(recipe.seed)
    order_tensor = _epoch_order(source, generator)
    order = order_tensor.tolist()
    order_sha256 = hashlib.sha256(order_tensor.numpy().astype(np.int64).tobytes()).hexdigest()
    torch.cuda.reset_peak_memory_stats(device)
    model = build_producer(recipe).to(device).train()
    initial_state = state_tensor_sha256(model.state_dict())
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
    loss_config = CausalScaleTTCLossConfig(**recipe.loss_config)
    warmup = _foreground_only_loss_config(loss_config)
    loss_sum = 0.0
    examples = 0
    updates = 0
    started = time.perf_counter()
    for start in range(0, len(order), recipe.effective_batch_size):
        indices = order[start : start + recipe.effective_batch_size]
        total, _ = _one_historical_update(
            model, optimizer, source, indices, recipe, warmup, device
        )
        if not np.isfinite(total):
            raise FloatingPointError("R_A5 epoch loss is non-finite")
        loss_sum += total * len(indices)
        examples += len(indices)
        updates += 1
        if updates % 100 == 0:
            print(json.dumps({"updates": updates, "examples": examples}), flush=True)
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    if examples != source.population_size or updates != int(np.ceil(source.population_size / 32)):
        raise RuntimeError("R_A5 epoch coverage differs")
    scheduler.step()
    order2_tensor = _epoch_order(source, generator)
    order2_sha256 = hashlib.sha256(
        order2_tensor.numpy().astype(np.int64).tobytes()
    ).hexdigest()
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = output_dir / "r_a5_outer0_inner_fold1_epoch1.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "sampler_generator_state": generator.get_state(),
            "cursor": {
                "epoch": 2,
                "position": 0,
                "order": order2_tensor,
                "loss_sums": {},
                "examples": 0,
                "pending_curve": [],
            },
            "updates": updates,
            "examples": examples,
            "initial_state_sha256": initial_state,
            "recipe_identity_sha256": recipe.identity_sha256,
            "epoch1_order_sha256": order_sha256,
            "epoch2_order_sha256": order2_sha256,
        },
        checkpoint,
    )
    result = {
        "schema": "phase_ttc_r_a5_exact_inner_epoch_measurement_v1",
        "status": "COMPLETE_ONE_TRAIN_ONLY_EPOCH",
        "role_match": role_match,
        "consumer": "R_A5_RGB",
        "train_role_opened": "P",
        "validation_role_opened": False,
        "outer_role_opened": False,
        "validation_or_outer_target_values_read": False,
        "precision_evaluated": False,
        "recipe_sha256": file_sha256(recipe_path),
        "recipe_identity_sha256": recipe.identity_sha256,
        "authority_sha256": authority_sha256,
        "protocol_sha256": file_sha256(protocol_path),
        "p_manifest_sha256": file_sha256(p_manifest),
        "source_identity": dict(source.identity),
        "historical_step_parity_receipt_sha256": file_sha256(parity_receipt_path),
        "historical_step_parity": parity,
        "seed": recipe.seed,
        "epoch": 1,
        "examples": examples,
        "updates": updates,
        "epoch1_order_sha256": order_sha256,
        "epoch2_order_sha256": order2_sha256,
        "checkpoint_cursor": "epoch2_position0_pilot_state_only_nonresumable",
        "checkpoint_resumable_by_producer_checkpoint": False,
        "wall_seconds": elapsed,
        "examples_per_second": examples / elapsed,
        "updates_per_second": updates / elapsed,
        "peak_cuda_bytes": int(torch.cuda.max_memory_allocated(device)),
        "gpu_name": torch.cuda.get_device_name(device),
        "mean_training_objective": loss_sum / examples,
        "checkpoint_sha256": file_sha256(checkpoint),
        "model_state_sha256": state_tensor_sha256(model.state_dict()),
        "initial_state_sha256": initial_state,
        "runner_sha256": revision_sha256,
        "repository_commit": "7c4fb82eb355f749b40ad440725a084f4b5a1683",
        "runtime": {
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
            "host": "local_windows_host_redacted",
            "platform": platform.system(),
        },
        "start_time": start_time,
        "end_time": datetime.now(UTC).isoformat(),
        "process_wall_seconds": time.perf_counter() - process_started,
        "scope": (
            "one fresh epoch timing only; pilot state is nonresumable; "
            "no validation, outer inference, selection, or accuracy"
        ),
    }
    (output_dir / "R_A5_INNER_EPOCH_RECEIPT.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--p-manifest", type=Path, required=True)
    parser.add_argument("--query-index", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--authority", type=Path, required=True)
    parser.add_argument("--parity-receipt", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--outer-fold", type=int, default=0)
    parser.add_argument("--inner-validation-fold", type=int, default=1)
    args = parser.parse_args()
    result = run_epoch(
        p_manifest=args.p_manifest,
        query_index_path=args.query_index,
        protocol_path=args.protocol,
        recipe_path=args.recipe,
        authority_path=args.authority,
        parity_receipt_path=args.parity_receipt,
        output_dir=args.output_dir,
        outer_fold=args.outer_fold,
        inner_validation_fold=args.inner_validation_fold,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
