"""Metadata-only audit of a bounded real-media cache shard."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence, Set
from typing import Any

IDENTITY_FIELDS = (
    "sequence_id",
    "sample_token",
    "track_id",
    "public_track_id",
    "timestamp_us",
)


def audit_probe_records(
    records: Sequence[Mapping[str, Any]],
    *,
    outer_sequences: Set[str],
    expected_train_rows: int,
    expected_outer_rows: int,
) -> dict[str, Any]:
    """Prove disjoint fold membership and identity uniqueness without exposing targets."""

    identities = [tuple(str(record[field]) for field in IDENTITY_FIELDS) for record in records]
    outer_rows = sum(str(record["sequence_id"]) in outer_sequences for record in records)
    train_rows = len(records) - outer_rows
    train_sequences = {
        str(record["sequence_id"])
        for record in records
        if str(record["sequence_id"]) not in outer_sequences
    }
    identity_lines = "\n".join(
        json.dumps(identity, ensure_ascii=False, separators=(",", ":"))
        for identity in identities
    )
    unique_count = len(set(identities))
    passed = (
        train_rows == expected_train_rows
        and outer_rows == expected_outer_rows
        and unique_count == len(identities)
        and train_sequences.isdisjoint(outer_sequences)
    )
    return {
        "status": "PASS" if passed else "FAIL",
        "record_count": len(records),
        "train_rows": train_rows,
        "outer_rows": outer_rows,
        "identity_count": len(identities),
        "unique_identity_count": unique_count,
        "row_identity_sha256": hashlib.sha256(identity_lines.encode("utf-8")).hexdigest(),
        "train_sequences_disjoint_from_outer": train_sequences.isdisjoint(outer_sequences),
        "targets_inspected": False,
        "precision_evaluated": False,
    }
