"""Offline checks for the synchronized wrist and front TCP references."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from isaac.rua.camera_calib import annotate_d435_for_vlm, annotate_wrist_for_vlm, wrist_shadow_pixel
from isaac.tasks.rgb_stack_spec import CUBE_SIZE, WRIST_CAM_POS, WRIST_CAM_ROS_WXYZ
from isaac.workcell.geometry import PAD_X


def test_upright_wrist_reference_tracks_height():
    # At home, wrist +X is world +Y, wrist +Y is world +X, and wrist +Z points down.
    wrist = Rotation.from_matrix([[0, 1, 0], [1, 0, 0], [0, 0, -1]])
    lens = wrist * Rotation.from_quat(np.roll(WRIST_CAM_ROS_WXYZ, -1))
    for height, expected_v in ((0.250, 313.33), (0.145, 269.19), (0.033, 132.77)):
        tcp = np.array([0.45, 0.0, height])
        camera = tcp - wrist.apply([0, 0, PAD_X]) + wrist.apply(WRIST_CAM_POS)
        uv = wrist_shadow_pixel(tcp, camera, np.roll(lens.as_quat(), 1))
        assert uv == pytest.approx((320, expected_v), abs=0.01)


def test_rotated_wrist_uses_ros_optical_axes_and_fixed_plane():
    lens = Rotation.from_euler("xyz", [152, -13, 63], degrees=True)
    shadow = np.array([0.41, -0.09, CUBE_SIZE])
    camera = shadow - lens.apply([0.015, -0.030, 0.20])
    quaternion = np.roll(lens.as_quat(), 1)
    focal_px = 320 / np.tan(np.deg2rad(75 / 2))
    expected = (320 + focal_px * 0.015 / 0.20, 240 - focal_px * 0.030 / 0.20)
    assert wrist_shadow_pixel((0.41, -0.09, 0.145), camera, quaternion) == pytest.approx(expected)
    raised = camera + np.array([0, 0, CUBE_SIZE])
    uv = wrist_shadow_pixel((0.41, -0.09, 0.19), raised, quaternion, plane_z=2 * CUBE_SIZE)
    assert uv == pytest.approx(expected)


def test_invalid_or_invisible_reference_has_no_marker():
    tcp = (0.0, 0.0, 0.15)
    down = (0.0, 1.0, 0.0, 0.0)
    for camera in ((0, 0, 0), (0, 0, 0.05), (0, 0, 3.1), (1, 0, 0.2), (0, -1, 0.2), (np.nan, 0, 0.2)):
        assert wrist_shadow_pixel(tcp, camera, down) is None
    assert wrist_shadow_pixel(tcp, (0, 0, 0.2), (0, 0, 0, 0)) is None

    image = np.zeros((480, 640, 3), dtype=np.uint8)
    for annotate in (annotate_d435_for_vlm, annotate_wrist_for_vlm):
        hidden = annotate(image, tcp_shadow_uv=None)
        for uv in ((-0.1, 20), (640, 20), (90, 480), (90, np.nan)):
            np.testing.assert_array_equal(annotate(image, tcp_shadow_uv=uv), hidden)
    marked = annotate_wrist_for_vlm(image, tcp_shadow_uv=(142.4, 182.8))
    assert marked[183, 142].any() and not marked[240, 320].any()
    assert annotate_wrist_for_vlm(image)[240, 320].any()
    assert not image.any()
