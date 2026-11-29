# Latency-20 protocol

## Question

Can the existing public-train MonoDGP → event-plane projection → persistent
tracker → causal TTC route emit a batch-1 result with p95 below 20 ms on the
local RTX 5070 Ti Laptop GPU?

## Population and integrity

- Public eAP **train** media only; one contiguous 16-frame clip from the frozen
  dev20 token manifest (`2Y46OkK3ff`).
- Five chronological warm-up frames and eleven measured frames.
- The reader is label blind. It reads `train.parquet` media identity,
  calibration, RGB tar members and exposure clocks. It never opens label
  parquet files, Test12, AV2 validation or reserved sequences.
- Batch size 1, persistent model and tracker. Startup/checkpoint loading is not
  in the service boundary.

## Timing boundaries

Each CUDA stage is synchronized before and after with wall-clock timing. The
full measured path is: tar-member RGB decode → Pillow resize and ImageNet
normalization → host-to-device copy → MonoDGP → compact top-32 device-to-host
decode → 3D-to-event projection → persistent association → two-frame causal
area TTC → JSON serialization.

`RGB-ready` excludes tar/JPEG decode. Neither scope includes physical exposure,
camera transport or acquisition timestamps, so this is not a literal
sensor-to-emission measurement. Those components were unavailable locally.

## Arms

1. BF16, 640×384: deployed-shape feasibility measurement.
2. BF16, 320×192: structural resolution optimization using the same checkpoint.

The smaller arm is not P0-equivalent because the checkpoint was trained at
640×384 and no label-based precision evaluation was authorized for this lane.
The compact decoder ranks in FP32 and transfers only selected queries. Its
legacy-decoder check is included in each result artifact.

GPU isolation was not guaranteed. A concurrent training process was observed
during an earlier discarded attempt; no process was killed. Final results must
therefore be treated as shared-host measurements, not dedicated-GPU bounds.

## Reproduction

```powershell
.\.venv\Scripts\python.exe -m operational.latency20.run `
  --data-root E:\eAP_dataset `
  --tokens artifacts\sota_20261121\detector\track_followup_dev20\tokens.json `
  --checkpoint <pilot256_seed7_velocity_v1\checkpoint.pt> `
  --source-root <MonoDGP-portable-velocity> `
  --output artifacts\latency20\bf16.json `
  --warmup 5 --frames 11 --profile bf16
```

