"""Offline metric projection and export checks for the front RGB-D stream."""

import json
import struct

import numpy as np
import pytest

from isaac.rua.camera_calib import camera_intrinsics, pixel_to_world_xy
from isaac.rua.spatial import FrontCamera, cloud_ply, render_cloud, render_depth
from isaac.workcell.geometry import CAMERA_CLIP, CAMERA_POSITION, CAMERA_ROS_WXYZ


def camera() -> FrontCamera:
    return FrontCamera(np.eye(3), np.zeros(3), np.array([1, 0, 0, 0]), (0.1, 2.0))


@pytest.mark.parametrize("channel", [True, False])
def test_depth_clipping_and_frame_ownership(channel):
    raw = np.array([[0, -1, np.nan, np.inf, -np.inf], [0.09, 0.1, 0.75, 2.0, 2.01]], np.float32)
    sensor = raw[..., None] if channel else raw
    depth = camera().depth_m(sensor)
    assert depth.dtype == np.float32 and depth.shape == (2, 5)
    assert depth.flags.owndata and not np.shares_memory(depth, sensor)
    sensor[:] = 1
    assert np.isnan(depth[0]).all()
    np.testing.assert_allclose(depth[1], [np.nan, 0.1, 0.75, 2.0, np.nan], equal_nan=True)
    xyz = camera().pointcloud(depth)
    assert xyz.shape == (2, 5, 3) and xyz.dtype == np.float32
    assert np.isnan(xyz[~np.isfinite(depth)]).all()
    # Optical depth is Z. A ray far from the axis has Euclidean length greater than Z.
    np.testing.assert_allclose(xyz[1, 2], [1.5, 0.75, 0.75])


def test_ros_pose_and_full_intrinsics_are_detached_and_json_safe():
    # 90 degrees about Z transforms camera X to world Y and camera Y to world -X.
    k = np.array([[2, 0.5, 1], [0, 4, 1], [0, 0, 1]], dtype=np.float32)
    c = np.array([1, 2, 3], np.float32)
    q = np.array([1, 0, 0, 1], np.float32) / np.sqrt(2)
    lens = FrontCamera(k, c, q, (np.float32(0.125), np.float32(3)))
    k[:] = c[:] = q[:] = 0
    data = json.loads(json.dumps(lens.metadata(), allow_nan=False))
    assert data["K"] == [[2, 0.5, 1], [0, 4, 1], [0, 0, 1]]
    assert data["depth_type"] == "distance_to_image_plane"
    assert data["clip_m"] == [0.125, 3] and data["units"] == "m"
    np.testing.assert_allclose(
        data["T_world_from_camera"],
        [[0, -1, 0, 1], [1, 0, 0, 2], [0, 0, 1, 3], [0, 0, 0, 1]],
        atol=1e-7,
    )
    depth = np.full((3, 3), 2)
    xyz = lens.pointcloud(depth)
    np.testing.assert_allclose(xyz[1, 1], [1, 2, 5])
    np.testing.assert_allclose(xyz[2, 2], [0.5, 2.875, 5])
    xyz[:] = 0
    np.testing.assert_allclose(lens.pointcloud(depth)[2, 2], [0.5, 2.875, 5])


def test_reference_camera_agrees_with_front_pixel_geometry():
    fx, fy, cx, cy = camera_intrinsics()
    k = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    lens = FrontCamera(k, np.array(CAMERA_POSITION), np.array(CAMERA_ROS_WXYZ), CAMERA_CLIP)
    depth = np.full((480, 640), 0.65, dtype=np.float32)
    xyz = lens.pointcloud(depth)
    for u, v in ((100, 90), (320, 240), (510, 380)):
        x, y, z = xyz[v, u]
        assert (x, y) == pytest.approx(pixel_to_world_xy(u, v, plane_z=z), abs=2e-7)


def test_depth_colors_are_rgb_fixed_and_invalid_samples_are_black():
    z = np.array([[np.nan, np.inf, 0, -1, 0.01, 0.2, 1.2, 2.0]], np.float32)
    copy = z.copy()
    image = render_depth(z)
    assert image.shape == (1, 8, 3) and image.dtype == np.uint8
    assert not image[0, :4].any()
    assert image[0, 5, 2] > image[0, 5, 0]  # near blue
    assert image[0, 6, 0] > image[0, 6, 2]  # far red
    np.testing.assert_array_equal(image[0, 4], image[0, 5])
    np.testing.assert_array_equal(image[0, 6], image[0, 7])
    np.testing.assert_array_equal(z, copy)


def test_cloud_uses_metric_axes_and_highest_observed_surface_in_any_order():
    xyz = np.full((480, 640, 3), np.nan, dtype=np.float32)
    xyz[0, :7] = [
        [0.45, 0, 0.35],
        [0.45, 0, 0.05],
        [0.55, -0.25, 0],
        [0.35, 0.25, 0.20],
        [0.45, -0.25, np.inf],
        [0.45, 0.51, 0.20],
        [0.81, 0.25, 0.10],
    ]
    image = render_cloud(xyz)
    assert image.shape == xyz.shape and image.dtype == np.uint8
    assert image[240, 320, 0] > image[240, 320, 2]
    assert image[308, 160, 2] > image[308, 160, 0]
    assert image[171, 479].any()
    assert np.count_nonzero(image[60:-60, 60:-60].any(axis=-1)) == 3
    np.testing.assert_array_equal(image, render_cloud(xyz[::-1, ::-1]))
    assert not render_cloud(np.full((4, 5, 3), np.nan)).any()


def test_binary_ply_has_only_finite_world_points_with_original_rgb():
    xyz = np.array([[[1, 2, 3], [4, np.nan, 5]], [[np.inf, 7, 8], [-1, 0, 0.25]]], np.float32)
    rgb = np.array([[[10, 20, 30], [0, 1, 2]], [[9, 8, 7], [255, 129, 0]]], np.uint8)
    header, data = cloud_ply(xyz, rgb).split(b"end_header\n", 1)
    assert header.startswith(b"ply\nformat binary_little_endian 1.0\nelement vertex 2\n")
    assert list(struct.iter_unpack("<fffBBB", data)) == [(1, 2, 3, 10, 20, 30), (-1, 0, 0.25, 255, 129, 0)]
    xyz[:] = np.nan
    empty, payload = cloud_ply(xyz, rgb).split(b"end_header\n", 1)
    assert b"element vertex 0\n" in empty and payload == b""


def test_invalid_calibration_and_misaligned_inputs_fail_closed():
    for k, q, clip in (
        (np.zeros((3, 3)), [1, 0, 0, 0], (0.1, 1)),
        (np.eye(3), [0, 0, 0, 0], (0.1, 1)),
        (np.eye(3), [1, 0, 0, 0], (1, 0.1)),
        (np.eye(3), [1, 0, 0, 0], (0.1, np.inf)),
    ):
        with pytest.raises(ValueError):
            FrontCamera(k, np.zeros(3), np.array(q), clip)
    with pytest.raises(ValueError):
        camera().depth_m(np.zeros((2, 3, 2)))
    with pytest.raises(ValueError):
        cloud_ply(np.zeros((2, 3, 3)), np.zeros((3, 2, 3), np.uint8))
