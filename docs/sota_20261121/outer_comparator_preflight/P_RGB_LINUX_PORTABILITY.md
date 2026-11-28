# P RGB/DINO portable Linux route

## Result

The portable route is implemented in
`operational/outer_comparator_preflight/p_rgb_linux.py`. It leaves the frozen
Windows manifests byte-identical and resolves their file references externally
through `p_rgb_linux_path_map_v1`. Resolution is fail-closed: the helper
validates the four logical mappings, all frozen manifest hashes, every selected
RGB/DINO shard hash, populations and token identities before returning a
production-compatible `RGBProducerSource`.

No Pod, upload, rental or GPU action is part of this result.

## Bundle contract

```text
<bundle>/
  PATH_MAP_RECEIPT.json
  metadata/
    P_MANIFEST.json                 # original bytes
    P_DINO_MANIFEST.json            # original bytes
    P_RGB_CACHE_BINDING.json        # original bytes
    P_ROWS.parquet
    QUERY_INDEX.parquet               # projected role + sequence_id only
  prepared/P/
    CACHE_MANIFEST.json             # original bytes
    T2/<admitted RGB NPZ shards>    # T2/T3 namespaces are preserved
    T3/<admitted RGB NPZ shards>    # basenames overlap between buckets
  dino/P/
    <1697 DINO NPZ shards intersecting P ordinals>
```

The public receipt contains exactly four IDs: `p_rows`, `query_index`,
`rgb_cache_root`, and `dino_root`. Paths are POSIX-relative to a caller-supplied
bundle root. It contains no source path, username, credential, H/V row or
exterior target. Basenames are admitted only after the pristine manifests and
content hashes match; duplicate basenames, traversal, symlink escape, missing
files and any receipt change are rejected.

The original query index is not staged. The operator first generates a unique
40-row projection containing only `role` and `sequence_id`:

```bash
PYTHONPATH="$PWD:$PWD/src" \
python -m operational.outer_comparator_preflight.p_rgb_linux project-query-gate \
  --query-index /local/private/QUERY_INDEX.parquet \
  --output /workspace/r_a5_bundle/metadata/QUERY_INDEX.parquet
```

## Exact staging size

The read-only inventory of the current P population is 3,388 files and
6,404,481,237 bytes (5.965 GiB): 25,056,356 metadata bytes, 5,434,729,896
prepared-RGB bytes, and 944,694,985 selected-DINO bytes. The DINO selection is
1,697 of 2,774 shards. The plan is recorded in
`artifacts/outer_comparator_preflight/P_RGB_LINUX_STAGING_PLAN.json`.

This exceeds the local sub-1-GB scratch budget, so no local duplicate bundle was
created. Staging must be a selective transfer directly to remote storage or a
streaming copy performed by the operator; this work does not authorize or
perform that transfer.

The 40-row query-gate projection is currently 2,200 bytes. Its Parquet bytes
can vary with the pyarrow writer version even when rows and schema are exact,
so no historical projection hash is required: `verify` derives and seals the
actual staged hash in the receipt after enforcing the two-column schema, roles
and uniqueness.

## Commands

After the operator has staged the layout, create and verify the public receipt:

```bash
PYTHONPATH="$PWD:$PWD/src" \
python -m operational.outer_comparator_preflight.p_rgb_linux verify \
  --bundle-root /workspace/r_a5_bundle \
  --output /workspace/r_a5_bundle/PATH_MAP_RECEIPT.json
```

Run the sealed one-epoch runner without changing it:

```bash
PYTHONPATH="$PWD:$PWD/src" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -m operational.outer_comparator_preflight.p_rgb_linux run-r-a5 \
  --bundle-root /workspace/r_a5_bundle \
  --path-map-receipt /workspace/r_a5_bundle/PATH_MAP_RECEIPT.json \
  --protocol /workspace/code/matched_outer/PROTOCOL.json \
  --recipe /workspace/code/configs/rgb_port/producers.json \
  --authority /workspace/code/TRAINING_PROTOCOL.json \
  --parity-receipt /workspace/code/EXTERNAL_PARITY_RECEIPT.json \
  --output-dir /workspace/results/r_a5 \
  --outer-fold 0 --inner-validation-fold 1
```

The wrapper constructs and verifies the portable source before CUDA use, then
injects one process-local factory into the imported sealed runner and restores
the original factory in `finally`. It does not edit the runner or its dependency
hash.

The explicit `verify` command is the only eager full-bundle hash pass. Later
source construction checks the receipt, pristine manifests, tree identities,
file sizes and small metadata without rereading 6.4 GB. RGB and DINO shards are
then checked against their frozen SHA-256 on first use, before arrays are
accepted. This preserves fail-closed behavior while avoiding a second bulk read
before epoch 1.

## Evidence and limits

The DINO manifest states that the teacher did not read TTC targets. One
representative shard was inspected before any copy: its fields are only
`ordinals`, `tokens`, `rgb_sha256`, `relation_targets`, and `relation_valid`.
Here `relation_targets` are generic-DINO teacher relations, not supervised TTC
or phase labels. Selected whole shards can contain unreachable rows outside P;
they contain no H/V supervision, and only P rows are staged or indexed.

Synthetic Linux-layout tests cover full batch tensor/token ordering, DINO
non-monotonic order, source identity redaction, traversal rejection, receipt
tampering, and shard mutation. The earlier real P paired CPU benchmark already
established bit-identical RGB/DINO batch tensors and token order for the same
exact reader overlay. A second full 5.995-GiB local bundle was not created, so
the portable bundle itself remains gated `NO-GO` until the operator stages it
and the `verify` command succeeds there.
