# Train-only pilot epoch accounting

Both sealed real epochs cover the same 53,890-row, 24-sequence P train role.
The table is compute accounting only; objectives differ and no score was measured.

| Consumer | Batch | Updates | Wall s | Examples/s | Peak CUDA GiB | GPU | Host |
|---|---:|---:|---:|---:|---:|---|---|
| R_A5 | 32 | 1685 | 499.980 | 107.784 | 1.176 | NVIDIA GeForce RTX 4090 | runpod_linux_x86_64_redacted |
| GARL | 128 | 422 | 89.197 | 604.167 | 3.743 | NVIDIA GeForce RTX 4090 | runpod_host_redacted |

| Consumer | Compute wall s | Preparation operation sum s |
|---|---:|---:|
| R_A5 | 499.980 | 1068.008 |
| GARL | 89.197 | 3874.551 |

## Recipe and preparation limits

R_A5 uses the frozen RGB A5/DINO-distillation recipe at batch 32; GARL uses upstream visual_lhr/Adam at batch 128 with shard-local seeded sampling. Preparation operation sums are reported separately and are not critical-path time.
GARL sampler: shard-local seeded shuffle replaces upstream global DataLoader shuffle to avoid reopening compressed shards; every P row appears exactly once
Batch boundaries: 422 updates: two batches per each of 210 full 256-row shards, then 128+2 for final 130-row shard.
Sampler order SHA-256: `f5edfb56243dbe0e530d0d4677e3a4a25f026f6220dcfaa009de4ae0b4981654`.
R_A5 host provenance: the receipt's stale inherited host label is retained in JSON as `host_receipt_label`; the displayed Runpod Linux x86_64 host is bound by the sealed standalone return receipt.
No accuracy, validation or outer score was computed.
