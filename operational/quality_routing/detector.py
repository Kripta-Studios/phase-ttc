"""Replay a frozen tracker and evaluate fold-excluded experts on observed proposals."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from operational import per_object_events as pilot
from operational.detector.run_learned_control import select_projected
from operational.detector.track_followup import run as tracking
from operational.phase_geometry import geometry, metrics
from operational.phase_geometry.heads import predict_head
from operational.quality_routing.run import digest, train_gate


def observations(eap: Path, archive: dict) -> tuple[list, np.ndarray]:
    calendar = archive["schedule"]
    tokens = json.loads(tracking.TOKENS.read_text())["sample_tokens"]
    inference = json.loads(tracking.INFERENCE.read_text())
    if tokens != inference["sample_tokens"]:
        raise ValueError("schedule mismatch")
    media = pd.read_parquet(
        eap / "data/train.parquet",
        columns=["sample_token", "K_event", "T_event_ego"],
        filters=[("sample_token", "in", tokens)],
    ).set_index("sample_token")
    if set(tokens) != set(media.index) or not media.index.is_unique:
        raise ValueError("media does not cover exactly the schedule")
    sequence_tokens = iter(tokens)
    keys, rows = [], []
    for seq in sorted(calendar):
        histories = {}
        tracker = tracking.PersistentCausalTracker(**tracking.TRACKER_CONFIG)
        for step, (now, _) in enumerate(calendar[seq]):
            token = next(sequence_tokens)
            if not token.startswith(seq + ":"):
                raise ValueError("wrong sequence for token")
            meta = media.loc[token]
            boxes = select_projected(
                inference["predictions"][token], meta.K_event, meta.T_event_ego
            )
            assignments = tracker.update(
                now, tracking.observations_from_projected(boxes)
            ).assignments
            original = archive["frames"][seq][str(now)] if step >= pilot.WARMUP else []
            if step >= pilot.WARMUP and len(original) != len(assignments):
                raise ValueError("detector replay count mismatch")
            for i, item in enumerate(assignments):
                track = item.track.object_id
                box = item.detection.event_square
                history = histories.setdefault(track, {})
                history[now] = box
                if step < pilot.WARMUP:
                    continue
                old = original[i]
                if (
                    old["id"] != track
                    or not np.array_equal(old["box"], box)
                    or bool(old["ttc"]) != item.phase_admissible
                ):
                    raise ValueError("detection or history eligibility changed")
                if item.phase_admissible:
                    features = geometry.window_features(list(history), list(history.values()), now)
                    rows.append([features[k] for k in geometry.RAW_FIELDS])
                    keys.append((seq, str(now), i))
    return keys, np.asarray(rows)


def evaluate(source: Path, eap: Path, garl: Path, docs: Path, output: Path) -> None:
    base = Path("artifacts/sota_20261121/detector/track_followup")
    archived = base / "predictions.json"
    if digest(archived) != json.loads((base / "seal.json").read_text())["predictions_sha256"]:
        raise ValueError("tracker seal mismatch")
    archive = json.loads(archived.read_text())
    keys, raw = observations(eap, archive)
    x = geometry.learned_inputs(raw)
    anchor = np.clip(geometry.raw_column(raw, "phi_area"), -0.5, 0.5).astype(np.float32)
    upstream = json.loads((docs.parent / "robust_scale_training/RESULTS.json").read_text())
    if (
        digest(source / "development_geometry.npz")
        != upstream["inputs"]["development_geometry_sha256"]
    ):
        raise ValueError("unknown development cache")
    with np.load(source / "development_geometry.npz", allow_pickle=True) as cache:
        clean, noisy = cache["g_clean"], cache["g_train_jitter"]
        seq = cache["sequence_id"].astype(str)
    detection_sequences = np.asarray([key[0] for key in keys])
    estimates = np.full((len(keys), 3), np.nan)
    for k, excluded in upstream["population"]["folds"].items():
        test = np.isin(detection_sequences, excluded)
        if not test.any():
            continue
        train = ~np.isin(seq, excluded)
        gate = train_gate(clean[train], noisy[train])
        w = gate.predict_proba(x[test])[:, 1]
        phases = []
        for arm in ("control", "robust"):
            seeds = []
            for fit in upstream["fits"]:
                if fit["fold"] != int(k):
                    continue
                state = source / "states" / f"seed{fit['seed']}" / f"fold{k}_{arm}.state.pt"
                if digest(state) != fit[f"{arm}_state_sha256"]:
                    raise ValueError("checkpoint hash mismatch")
                out = predict_head(
                    torch.load(state, weights_only=True),
                    x[test],
                    anchor[test],
                    np.zeros((sum(test), 2), np.float32),
                )
                seeds.append(metrics.ttc_to_phase(out["ttc"]))
            if len(seeds) != 3:
                raise ValueError("missing trained seed")
            phases.append(np.mean(seeds, axis=0))
        estimates[test] = np.column_stack(
            (
                metrics.phase_to_ttc(phases[0]),
                metrics.phase_to_ttc((1 - w) * phases[0] + w * phases[1]),
                w,
            )
        )
    if not np.isfinite(estimates).all():
        raise ValueError("uncovered detection")
    frames = archive["frames"]
    for (s, t, i), (a, b, w) in zip(keys, estimates, strict=True):
        frames[s][t][i]["quality"] = [float(a), float(b), float(w)]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(frames, separators=(",", ":")))
    frozen = digest(output)
    # Restrict both metadata and labels to matched schedule ticks at read time.
    filters = [
        [("sequence_id", "=", s), ("timestamp_us", "in", [int(t) for t in ticks])]
        for s, ticks in frames.items()
    ]
    rows = pd.read_parquet(
        garl / "data/train.parquet",
        columns=["sequence_id", "timestamp_us", "track_id", "sample_token", "boxes_xyxy"],
        filters=filters,
    )
    labels = pd.read_parquet(
        garl / "annotations/train.parquet",
        columns=["sample_token", "ttc"],
        filters=[("sample_token", "in", rows.sample_token.tolist())],
    )
    truth = {s: {t: [] for t in ticks} for s, ticks in frames.items()}
    joined = rows.merge(labels, on="sample_token", validate="one_to_one")
    if len(joined) != len(rows):
        raise ValueError("incomplete labels")
    columns = ["sequence_id", "timestamp_us", "track_id", "boxes_xyxy", "ttc"]
    for sequence_id, tick, track, boxes, ttc in joined[columns].itertuples(index=False, name=None):
        truth[sequence_id][str(tick)].append({"id": track, "box": boxes[-1], "ttc": float(ttc)})
    matched = tracking._matched_predictions(frames, truth, 0.5)
    groups = sorted(frames)
    sums = np.zeros((len(groups), 4))
    for (s, _, _), (prediction, t) in matched.items():
        if "quality" in prediction:
            a, b, w = prediction["quality"]
            sums[groups.index(s)] += [1, abs(a - t), abs(b - t), w]
    count, ea, eb, weight = sums.sum(0)
    draws = np.random.default_rng(20261129).integers(0, len(groups), (10000, len(groups)))
    boot = sums[draws].sum(1)
    boot = boot[boot[:, 0] > 0]
    ci = np.quantile((boot[:, 2] - boot[:, 1]) / boot[:, 0], [0.025, 0.975])
    results = dict(
        prediction_sha256=frozen,
        protocol_sha256=digest(docs / "DETECTOR_PROTOCOL.md"),
        references=len(rows),
        matched=len(matched),
        common_ttc=int(count),
        control_mae_s=ea / count,
        routed_mae_s=eb / count,
        delta_mae_s=(eb - ea) / count,
        ci95=ci.tolist(),
        mean_robust_weight=weight / count,
        failed_predictions=int(metrics.failed(estimates[:, :2]).sum()),
        passed=bool(ci[1] < 0 and not metrics.failed(estimates[:, :2]).any()),
        common_support_by_sequence={s: int(n) for s, n in zip(groups, sums[:, 0], strict=True)},
    )
    (docs / "DETECTOR_RESULTS.json").write_text(json.dumps(results, indent=2) + "\n")
    print(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "eap", "garl"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(limits=2):
        evaluate(
            args.source,
            args.eap,
            args.garl,
            Path("docs/sota_20261121/quality_routing"),
            Path("artifacts/sota_20261121/quality_routing/detector_predictions.json"),
        )
