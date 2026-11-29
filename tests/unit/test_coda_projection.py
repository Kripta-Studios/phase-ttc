"""Physical-axis checks for the box-only campus transfer."""

import numpy as np
import pytest

from operational.coda_transfer.run import _project


@pytest.fixture
def calibration() -> dict:
    return {
        "width": 1280,
        "height": 720,
        "transform": np.array([[0, -1, 0, 0], [0, 0, -1, 0], [1, 0, 0, 0], [0, 0, 0, 1]]),
        "camera": np.array([[100, 0, 640], [0, 100, 360], [0, 0, 1]]),
    }


def cuboid(forward: float, left: float = 0) -> dict:
    return dict(cX=forward, cY=left, cZ=0, l=2, w=2, h=2, r=0, p=0, y=0)


def test_projection_uses_forward_range_and_near_corners(calibration: dict) -> None:
    result = _project(cuboid(11), calibration)
    assert result is not None
    pixels, flags = result
    np.testing.assert_allclose(pixels, [630, 350, 650, 370])
    assert flags == {"trunc_x": False, "trunc_y": False, "center_depth_camera": 11.0}


def test_left_in_lidar_moves_left_in_camera(calibration: dict) -> None:
    result = _project(cuboid(11, 2), calibration)
    assert result is not None
    assert result[0][2] < 640


def test_cuboid_crossing_camera_plane_is_excluded(calibration: dict) -> None:
    assert _project(cuboid(0.8), calibration) is None
