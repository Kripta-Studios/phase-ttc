# Cold-data restore receipt (2026-11-28)

PHASE-TTC archived two verified cold-data roots through the SSH alias `macmini`.
No active training media, FCWD data, model weights, or other-project data were
included.

| Original local root | Mac archive root (relative to SSH home) |
|---|---|
| `E:\EJEPA_GARLTTC_TEST12_20261010\inputs` | `PHASE_TTC_COLD_DATA_20261128/data/garltcc_test12_inputs` |
| `E:\eAP_dataset\.cache` | `PHASE_TTC_COLD_DATA_20261128/data/eap_hf_download_cache` |

Archive receipt: 13,767 files and 35,360,011,183 logical bytes. Local and remote
manifests matched exactly by relative path, byte count, and SHA-256 before local
copies were released. A 335,425,595-byte object was also restored from the final
archive and independently rehashed successfully.

After release, E: reported 73,407,660,032 free bytes (68.37 GiB). The active
`E:\eAP_dataset\data\train` tree and `E:\FCWD_dataset` were checked and remained
present. The two archived original roots were absent, as intended.

The complete recovery guide, scripts, and manifests are stored outside the raw
data on both sides:

- Local, repository-relative and Git-ignored:
  `artifacts/migrations/phase_ttc_cold_20261128/README_RECOVERY.md`
- Mac, relative to the SSH account home:
  `PHASE_TTC_MIGRATION_MANIFESTS/phase_ttc_cold_20261128/README_RECOVERY.md`

Use the complete guide. It restores into a new staging directory, verifies all
13,767 entries, and refuses to merge with or overwrite either original path.
The expected verification output is:

```text
verified files=13767 bytes=35360011183
```

Quick archive check from Windows:

```powershell
ssh macmini 'python3 "$HOME/PHASE_TTC_MIGRATION_MANIFESTS/phase_ttc_cold_20261128/verify_manifests.py" "$HOME/PHASE_TTC_MIGRATION_MANIFESTS/phase_ttc_cold_20261128/local_manifest.tsv" "$HOME/PHASE_TTC_MIGRATION_MANIFESTS/phase_ttc_cold_20261128/remote_manifest.tsv"'
```
