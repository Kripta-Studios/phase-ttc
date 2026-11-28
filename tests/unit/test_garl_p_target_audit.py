from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from operational.outer_comparator_preflight.garl_p_target_audit import (
    ALLOWED_MEMBERS,
    FY,
    _read_allowed,
    _reconstruct,
)


def _npy_bytes(array: np.ndarray) -> bytes:
    stream = io.BytesIO()
    np.lib.format.write_array(stream, array, allow_pickle=False)
    return stream.getvalue()


def test_reconstructs_targets_without_materializer() -> None:
    corners = [
        [[0.0, 0.0, 10.0]] * 8,
        [[0.0, 0.0, 5.0]] * 8,
    ]
    row = pd.Series(
        {
            "timestamp_us": 100_000,
            "frame_timestamps_us": [0, 100_000],
            "frame_ttc": [2.0, 1.0],
            "boxes_xyxy": [[0, 0, 10, 20], [1, 0, 11, 20]],
            "box3d_h": 2.0,
            "box3d_Fcam": corners,
        }
    )
    ttc, visible, delta = _reconstruct(row)
    expected = np.asarray([FY * 2.0 / 10.0 * 128 / 20, FY * 2.0 / 5.0 * 128 / 20])
    assert ttc == np.float32(1.0)
    assert delta == np.float32(0.1)
    np.testing.assert_array_equal(visible, expected.astype(np.float32))


def test_selective_npz_reader_never_opens_rgb(tmp_path: Path) -> None:
    path = tmp_path / "shard.npz"
    arrays = {
        "sample_token.npy": np.asarray(["token"]),
        "sequence_id.npy": np.asarray(["sequence"]),
        "ttc_s.npy": np.asarray([1.0], dtype=np.float32),
        "visible_height.npy": np.asarray([[2.0, 3.0]], dtype=np.float32),
        "delta_t_s.npy": np.asarray([0.1], dtype=np.float32),
    }
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("rgb_f16.npy", b"not an NPY file: opening this must fail")
        for name, array in arrays.items():
            archive.writestr(name, _npy_bytes(array))
    observed = _read_allowed(path)
    assert set(observed) == {name.removesuffix(".npy") for name in ALLOWED_MEMBERS}
