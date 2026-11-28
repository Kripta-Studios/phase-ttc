from __future__ import annotations

import numpy as np

from operational.garl_cache_accel_probe.probe import digest_records, records_equal


def test_record_parity_hash_covers_tensor_content() -> None:
    record = {
        "rgb_f16": np.ones((2, 3, 2, 2), dtype=np.float16),
        "ttc_s": np.float32(1.0),
        "visible_height": np.asarray([2.0, 3.0], dtype=np.float32),
        "delta_t_s": np.float32(0.1),
        "sequence_id": "s",
        "sample_token": "t",
    }
    copied = {
        key: np.copy(value) if isinstance(value, np.ndarray) else value
        for key, value in record.items()
    }
    assert records_equal([record], [copied])
    assert digest_records([record]) == digest_records([copied])
    copied["rgb_f16"][0, 0, 0, 0] = 2
    assert not records_equal([record], [copied])
