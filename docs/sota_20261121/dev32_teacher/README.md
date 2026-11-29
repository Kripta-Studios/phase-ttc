# DEV32 exact R_A5 relational teacher

This lane exposes the historical **R_A5 RGB** DINOv3 ConvNeXt-Large relational
teacher.  It is deliberately not the E_A5 event producer cache.

The source sidecar is `P_DINO_MANIFEST.json` from the completed R_A5 fit.  Its
2,774 physical TRAIN40 shards contain 88,744 token/ordinal rows, including the
rows later assigned to H and V.  DEV32 is a label-free subset of that same
public-train universe: 69,448 rows, 32 sequences and 107 RGB TARs.

`operational.dev32_teacher.cache` creates zero-copy role views and proves each
row by `(sample_token, source_ordinal, common_square_roi)`.  It also checks the
historical shard receipt and tensor shape `[2,6,32,32]`.  P/H/V views never
fall back to another role.  Test12 paths are rejected and TTC columns are not
selected from the role parquet.

This is a DEV32 projection, not a sealed8-blind extraction.  The completed run
materialized complete P/H/V role-parquet metadata (while never selecting TTC
columns), so its receipt conservatively records that exposure.  The current
rerun code now applies a 32-sequence parquet predicate before materialization;
that improvement is not retroactively attributed to the completed run.
Selected TRAIN40 NPZ shards remain a separate boundary: NumPy loads a complete
compressed member, and a boundary shard can contain co-resident non-DEV32
token/ROI/relation rows.  Only DEV32 rows are indexed or saved.  The receipt records
`reserve_opened=true` and must not be cited as proof that no sealed8 feature
bytes were ever materialized.

The completed run opened 2,179 source shards.  Of these, 2,165 were DEV32-only
and 14 were boundary shards containing at most 256 co-resident non-DEV32 rows
in total.  `MIXED_SHARD_AUDIT.json` lists every boundary shard.  No TTC column
or Test12 artifact was read.

The completed audit additionally compared the last two producer annotation
timestamps against the two TRAIN40 teacher frame timestamps for all 69,448
rows: zero mismatches (`TIMESTAMP_AUDIT.json`).

`SUMMARY.json` is the tracked, compact index of the ignored runtime artifacts.
It records their exact paths, SHA-256 digests, population counts and measured
B32 read cost so a backup can verify the evidence without copying raw teacher
or regional RGB payloads.

Receipts previously communicated to consumers are preserved byte-for-byte in
`artifacts/dev32_teacher/receipt_history/`; they remain historical evidence but
are superseded by the current conservative-scope receipts indexed in
`SUMMARY.json`.

Build and verify:

```powershell
python -m operational.dev32_teacher.cache build `
  --dev32-manifest E:\PHASE_TTC_DEV32_RGB_V2\manifest.json `
  --role-metadata-dir E:\E_JEPA_TTC_RGB_PORT\metadata `
  --source-inputs E:\EJEPA_TRAIN40_CACHE_20261005\producer_inputs `
  --source-teacher ..\e-jepa-ttc-v12-efficient-context\artifacts\train40_system_20261005\teacher `
  --r-a5-manifest ..\e-jepa-ttc-v13-rgb-port\artifacts\rgb_port_20261008\P_DINO_MANIFEST.json `
  --output-dir artifacts\dev32_teacher\r_a5_exact

python -m operational.dev32_teacher.cache verify `
  artifacts\dev32_teacher\r_a5_exact\RECEIPT.json
```

Training opens only the authorized role:

```python
from pathlib import Path
from operational.dev32_teacher import Dev32TeacherView

teacher = Dev32TeacherView(Path("artifacts/dev32_teacher/r_a5_exact/RECEIPT.json"), "P")
relations, valid = teacher.batch(sample_tokens)
```

For a new nested fold, first seal its explicit P token list with
`create_fold_view(...)`, then consume it with `Dev32FoldTeacherView`.  This is
how a token historically assigned to H/V can become P in the new fold without
weakening the role boundary or pretending that historical R_A5 trained on it.

No DINO inference is necessary for P, H or V after this conversion.

The teacher is row-local: the frozen model runs in eval mode in FP32 and the
six cosine maps are computed independently for each observation.  It has no
TRAIN40/P/H/V fitted normalizer or running statistic.  The only normalization
is the fixed image mean/std shipped with revision
`e959efa74c867491dcfe3ec3e4f97382e39025b3`; optimizer updates are zero.

The fresh DEV32 pilot is a cost measurement, not a numerical replacement for
this cache.  Its current path upsamples an already prepared 128×128 crop to
256×256.  The historical target used by R_A5 was produced by resizing the raw
common-square crop directly to 256×256.  A second interpolation can change
features and cosine maps, so exact refits consume the historical tensors.

Historically R_A5 consumed only the P view.  Reassigning a pre-existing H/V
token to the training P role of a new nested fold is a new refit recipe, not a
claim that historical R_A5 trained on H/V.  It is valid because targets are
frozen, row-local and label-free, but the new fold receipt must name the exact
role view it consumed.
