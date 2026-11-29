# Portable local evidence archive — 2026-11-29

The campaign's irreplaceable derived evidence is stored locally at
`E:\PHASE_TTC_EVIDENCE_20261129`. It contains no raw FCWD/eAP dataset, image/video media,
HDF5, or source parquet. Git-tracked code and reports remain recoverable from Git and are not
duplicated except for explicitly selected binary prediction evidence.

The archive is content-addressed. Every manifest records a portable source root
(`repo`, `external/robust_scale_training`, `external/detector_p0`, or
`external/event226_inputs`), a relative path, byte
count, SHA-256 and object path. Objects are copied through `.staging`, verified before
publication, then read and hashed again. `JOURNAL.jsonl` is append-only. Repeated passes
deduplicate identical content.

## Verify

Choose a manifest under `E:\PHASE_TTC_EVIDENCE_20261129\manifests` and run:

```powershell
uv run python scripts/archive_evidence_20261129.py verify `
  --archive E:\PHASE_TTC_EVIDENCE_20261129 `
  --manifest E:\PHASE_TTC_EVIDENCE_20261129\manifests\EVIDENCE_FINAL.json
```

Also compare the manifest itself with the adjacent `.json.sha256` sidecar.

## Restore without overwriting

Restore only into a path that does not exist. The command refuses to merge with or overwrite
any existing directory:

```powershell
uv run python scripts/archive_evidence_20261129.py restore `
  --archive E:\PHASE_TTC_EVIDENCE_20261129 `
  --manifest E:\PHASE_TTC_EVIDENCE_20261129\manifests\EVIDENCE_FINAL.json `
  --destination E:\PHASE_TTC_EVIDENCE_20261129_RESTORE_TEST
```

The restored layout is:

```text
repo/<repository-relative path>
external/robust_scale_training/<path relative to the external evidence root>
external/detector_p0/<path relative to the external detector P0 root>
external/event226_inputs/<path relative to the frozen remote_package_final root>
```

After verification, manually copy only the required files into a clean checkout or a newly
created external root. Do not restore directly over an active repository or producer output.

## Add a later pass

Use a new snapshot name. Existing manifests and staging directories are never overwritten:

```powershell
uv run python scripts/archive_evidence_20261129.py archive `
  --snapshot FINAL `
  --archive E:\PHASE_TTC_EVIDENCE_20261129 `
  --external E:\PHASE_TTC_ROBUST_SCALE_TRAINING `
  --detector-p0 ..\phase-ttc-detection-local\output\portable_experiments\pilot256_seed7_velocity_v1 `
  --event226-inputs E:\PHASE_TTC_EVENT226\remote_package_final
```

The final pass must occur after CODa predictions/receipt and temporal detector signals close.

## Closed snapshots

- `EVIDENCE_FINAL.json`: 362 files, 830,912,653 logical bytes.
- `EVIDENCE_FINAL_HYBRID.json`: 370 files, 843,383,265 logical bytes; manifest SHA-256
  `5b69599089a2cd8170216bd795db063a16710fc399ac8da6f4bf6761e92a1231`.

`FINAL_HYBRID` is the terminal recovery snapshot. It adds the post-cut hybrid detector
evaluation, complementarity and trained parity receipts, both agreement-blend s7 prediction
arrays, and the local CODa scored-row receipt. Existing content-addressed objects were reused.

## Mac mini cold copy

The append-only Mac copy is stored at
`/Users/alvaroschwiedopsouto/PHASE_TTC_EVIDENCE_20261129_NEW`. It is independent of, and
does not replace, `PHASE_TTC_COLD_DATA_20261128` or its migration manifests. Incremental
manifests reuse the same content-addressed `objects/` tree; transfers publish only object
hashes absent from the preceding verified manifest.

From a clean checkout on the Mac, verify a selected manifest with Python 3.12:

```bash
~/.local/bin/uv run --python 3.12 scripts/archive_evidence_20261129.py verify \
  --archive ~/PHASE_TTC_EVIDENCE_20261129_NEW \
  --manifest ~/PHASE_TTC_EVIDENCE_20261129_NEW/manifests/EVIDENCE_MAC_FINAL_RECOVERY.json
```

Restore only into a path that does not exist:

```bash
~/.local/bin/uv run --python 3.12 scripts/archive_evidence_20261129.py restore \
  --archive ~/PHASE_TTC_EVIDENCE_20261129_NEW \
  --manifest ~/PHASE_TTC_EVIDENCE_20261129_NEW/manifests/EVIDENCE_MAC_FINAL_RECOVERY.json \
  --destination ~/PHASE_TTC_EVIDENCE_20261129_RESTORE_TEST
```

The restore command refuses to merge with or overwrite an existing destination.

## Pending local follow-up increment

`EVIDENCE_MAC_FINAL_RECOVERY.json` remains the verified recovery baseline; it must not be
rewritten. A later, separately named manifest may append the local follow-up trials only after
all three producers have closed:

- natural-distribution concordance: protocol/panel, five sealed blind predictions, five
  checkpoints, scored predictions, aggregate receipt and their final hashes;
- event-detector causal memory: both frozen checkpoint identities, both token calendars,
  target-blind prediction seals, scored results and the final receipt;
- paired timing: frozen checkpoint/config/input identities, raw repetitions, aggregate timing
  result, environment and final seal.

The archive selection already admits their derived-evidence roots. A root that has not yet been
produced is reported under `missing_optional_sources`; that is not sufficient for a terminal
follow-up snapshot. Before publication, require every expected root, verify source receipts
against the files they name, create a new append-only manifest, transfer only previously absent
objects to the Mac, and perform a full Mac-side size and SHA-256 read-back. No raw dataset,
parquet source, media, cache root, Test12 label or cloud workspace belongs in this increment.

If the external E: volume or Mac is temporarily unavailable, preserve the closed follow-up as a
self-contained repository-only archive on C: without modifying either prior store:

```powershell
uv run python scripts/archive_evidence_20261129.py repo-snapshot `
  --snapshot FOLLOWUP_LOCAL_FINAL `
  --archive C:\PHASE_TTC_EVIDENCE_FOLLOWUP_20261129

uv run python scripts/archive_evidence_20261129.py verify `
  --archive C:\PHASE_TTC_EVIDENCE_FOLLOWUP_20261129 `
  --manifest C:\PHASE_TTC_EVIDENCE_FOLLOWUP_20261129\manifests\EVIDENCE_FOLLOWUP_LOCAL_FINAL.json
```

The standalone selection contains only the five natural-concordance folds and aggregate, the two
authorized event-memory blind packages, their documentation/timing evidence, the central parallel
follow-up report and recovery tooling. It fails closed if any expected root is absent and excludes
the superseded `event_detector_memory/panel226` directory. Restore it only to a new directory.
When the Mac returns, copy this archive's content-addressed objects and manifest under a new name,
then run a complete Mac-side verification; never overwrite `EVIDENCE_MAC_FINAL_RECOVERY.json`.

## Follow-up Mac copy

The closed follow-up is copied through the `macmini-uni` ProxyJump route into the new archive
`/Users/alvaroschwiedopsouto/PHASE_TTC_EVIDENCE_FOLLOWUP_20261129_V2`. Its manifest SHA-256 is
`55d523d77219bdb0fd630b2d1818fe4c749b29b7423f3fe35a767043e966321d`: 78 logical files,
77 distinct content-addressed objects and 48,951,938 logical bytes. Every object passed size and
SHA-256 read-back. A real restore into the new
`PHASE_TTC_EVIDENCE_FOLLOWUP_RESTORE_CHECK_20261129_V2` directory reverified all 78 files.

The previous `EVIDENCE_MAC_FINAL_RECOVERY.json` still hashes to
`a5f201e2ad2030362378ed05898c6cf37b0320a3a7754a0a9aa510c5f289f910`. The first direct-copy
directory lacks 21 objects and is retained only as a rejected partial transfer; no restore was
created from it. See `EVIDENCE_20261129_FOLLOWUP_MAC.json` for the transfer and verification
receipt. Do not use or merge the rejected partial directory.
