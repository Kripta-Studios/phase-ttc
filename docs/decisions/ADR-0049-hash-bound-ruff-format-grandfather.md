# ADR-0049: Hash-bound Ruff formatter grandfather

## Status

Accepted for the 2026-11-29 CI repair.

## Context

The repository-wide formatter gate discovered pre-existing formatting debt in
operational research sources and two executed source snapshots. Some of those
bytes are referenced by published receipts or seals, so bulk formatting would
invalidate evidence. Reducing the formatter gate to `src/` would instead stop
checking new operational and test code.

## Decision

CI keeps repository-wide Ruff lint and format coverage. The exact pre-existing
exceptions are listed in `.github/ruff-format-grandfather.tsv` as individual
paths and Git blob IDs. `scripts/check_ruff_format_grandfather.py` verifies that:

1. every grandfather path still has the recorded blob ID;
2. every path still has the recorded pre-existing Ruff formatting failure;
3. Ruff formatting passes for the rest of the repository.

The list contains no directory globs. A changed grandfather file fails on its
blob ID, while any new file remains covered by the global formatter check. Files
without evidence bindings were formatted instead of grandfathered.

## Consequences

Existing evidence bytes remain unchanged. Future edits to a grandfather file
must format it and remove its manifest row, or explicitly establish a new
evidence lineage. The manifest is debt accounting, not a general exclusion.
