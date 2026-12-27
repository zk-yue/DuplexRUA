"""Metric front-camera geometry and RGB previews, independent of the simulator."""

from __future__ import annotations

import math
from functools import lru_cache

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

_DEPTH_M = (0.20, 1.20)
_HEIGHT_M = (0.0, 0.35)
_WORLD_X = (0.10, 0.80)
_WORLD_Y = (-0.50, 0.50)


@lru_cache(maxsize=2)
def _rays(height: int, width: int, coefficients: tuple[float, ...]) -> np.ndarray:
    """World-space rays for unit *optical Z*. Never normalize to unit length."""
    matrix = np.asarray(coefficients, np.float32).reshape(3, 3)
    col = np.arange(width, dtype=np.float32)[:, None] * matrix[:, 0]
    row = np.arange(height, dtype=np.float32)[:, None] * matrix[:, 1]
    return col[None, :, :] + row[:, None, :] + matrix[:, 2]


class FrontCamera:
    """Rectified ROS optical camera. Distances and translation are in metres."""

    def __init__(
        self,
        intrinsics: np.ndarray,
        position: np.ndarray,
        quat_wxyz: np.ndarray,
        clip: tuple[float, float],
    ):
        self._k = np.array(intrinsics, dtype=np.float64, copy=True)
        xyz = np.asarray(position, dtype=np.float64)
        quat = np.asarray(quat_wxyz, dtype=np.float64)
        if (
            self._k.shape != (3, 3)
            or xyz.shape != (3,)
            or quat.shape != (4,)
            or not all(np.isfinite(a).all() for a in (self._k, xyz, quat))
            or min(self._k[0, 0], self._k[1, 1]) <= 0
            or not np.allclose(self._k[2], [0, 0, 1])
        ):
            raise ValueError("Expected finite rectified intrinsics, position and ROS camera quaternion")
        near, far = map(float, clip)
        if not 0 <= near < far or not math.isfinite(far):
            raise ValueError("Invalid camera clipping range")
        self.clip = (near, far)
        self._pose = np.eye(4)
        self._pose[:3, :3] = Rotation.from_quat(np.roll(quat, -1)).as_matrix()
        self._pose[:3, 3] = xyz
        try:
            self._coefficients = tuple((self._pose[:3, :3] @ np.linalg.inv(self._k)).ravel())
        except np.linalg.LinAlgError as exc:
            raise ValueError("Camera intrinsics must be invertible") from exc

    def depth_m(self, depth: np.ndarray) -> np.ndarray:
        """Detach a depth image from sensor storage and replace invalid samples by NaN."""
        depth = np.asarray(depth)
        if depth.ndim == 3 and depth.shape[-1] == 1:
            depth = depth[..., 0]
        if depth.ndim != 2:
            raise ValueError("Expected HxW or HxWx1 optical depth")
        out = np.array(depth, dtype=np.float32, order="C", copy=True)
        near, far = self.clip
        out[(out <= 0) | (out < near) | (out > far)] = np.nan
        return out

    def pointcloud(self, depth_m: np.ndarray) -> np.ndarray:
        """Back-project to organized world XYZ. Each RGB pixel retains its row and column."""
        depth = self.depth_m(depth_m)
        xyz = _rays(*depth.shape, self._coefficients) * depth[..., None]
        xyz += self._pose[:3, 3].astype(np.float32)
        return xyz

    def metadata(self) -> dict:
        return {
            "K": self._k.tolist(),
            "T_world_from_camera": self._pose.tolist(),
            "clip_m": list(self.clip),
            "depth_type": "distance_to_image_plane",
            "units": "m",
            "camera_axes": "ROS optical, +X right, +Y down, +Z forward",
            "pixels": "K in pixels, (u,v)=(column,row), origin top left",
            "world_axes": "XYZ, +Z up",
            "preview": {
                "depth_m": list(_DEPTH_M),
                "cloud_height_m": list(_HEIGHT_M),
                "cloud_x_down_m": list(_WORLD_X),
                "cloud_y_right_m": list(_WORLD_Y),
                "cloud_reduction": "maximum world Z per cell",
            },
        }


# Index zero is reserved for unknown space. OpenCV's built-in color maps are BGR.
_RGB = cv2.applyColorMap(np.arange(256, dtype=np.uint8), cv2.COLORMAP_TURBO)[:, :, ::-1].copy()
_RGB[0] = 0


def _colorize(values: np.ndarray, limits: tuple[float, float], label: str) -> np.ndarray:
    lo, hi = limits
    scaled = np.clip((values - lo) * (254 / (hi - lo)) + 1, 1, 255)
    scaled[~np.isfinite(values)] = 0
    rgb = cv2.applyColorMap(scaled.astype(np.uint8), _RGB)
    h, w = values.shape
    if w >= 320 and h >= 180:
        # A fixed, compact legend leaves the interior intact even during occlusion.
        center = w // 2
        rgb[:28, center - 152 : center + 152] = (13, 17, 23)
        rgb[9:19, center - 24 : center + 82] = _RGB[np.linspace(1, 255, 106, dtype=int), 0]
        for offset, text in ((-144, label), (-70, f"{lo:.2f}"), (88, f"{hi:.2f} m")):
            _text(rgb, text, center + offset, 19)
    return rgb


def _text(image: np.ndarray, text: str, x: int, y: int) -> None:
    for color, weight in (((0, 0, 0), 3), ((255, 255, 255), 1)):
        cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, weight, cv2.LINE_AA)


def render_depth(depth_m: np.ndarray) -> np.ndarray:
    """Front-aligned RGB depth preview. Hue increases with optical Z."""
    z = np.asarray(depth_m, dtype=np.float32)
    if z.ndim != 2:
        raise ValueError("Expected HxW depth in metres")
    return _colorize(np.where(z > 0, z, np.nan), _DEPTH_M, "Camera Z")


def render_cloud(xyz: np.ndarray) -> np.ndarray:
    """Orthographic RGB height map of observed surfaces. Unobserved cells stay black."""
    points = np.asarray(xyz, dtype=np.float32)
    if points.ndim != 3 or points.shape[2] != 3:
        raise ValueError("Expected HxWx3 world points")
    h, w, _ = points.shape
    x, y, z = points.reshape(-1, 3).T
    xmin, xmax = _WORLD_X
    ymin, ymax = _WORLD_Y
    valid = (x >= xmin) & (x <= xmax) & (y >= ymin) & (y <= ymax) & np.isfinite(z)
    u = np.rint((y[valid] - ymin) * ((w - 1) / (ymax - ymin))).astype(np.int32)
    v = np.rint((x[valid] - xmin) * ((h - 1) / (xmax - xmin))).astype(np.int32)
    top = np.full((h, w), -np.inf, np.float32)
    np.maximum.at(top.ravel(), v * w + u, z[valid])
    rgb = _colorize(top, _HEIGHT_M, "World Z")
    if w >= 320 and h >= 180:
        for i in range(1, 7):
            row = round(i * (h - 1) / 7)
            rgb[row, :6] = 255
            _text(rgb, f"{xmin + 0.1 * i:.1f}", 7, row + 4)
        for i in range(1, 10):
            col = round(i * (w - 1) / 10)
            rgb[-6:, col] = 255
            _text(rgb, f"{ymin + 0.1 * i:.1f}", col - 12, h - 10)
        _text(rgb, "+X down (m)", 6, 17)
        _text(rgb, "+Y right (m)", w - 97, h - 32)
    return rgb


def cloud_ply(xyz: np.ndarray, rgb: np.ndarray) -> bytes:
    """Pack valid XYZRGB samples in pixel order as binary little-endian PLY."""
    points, colors = np.asarray(xyz), np.asarray(rgb)
    if points.ndim != 3 or points.shape[2] != 3 or points.shape != colors.shape:
        raise ValueError("Expected aligned HxWx3 world points and RGB colors")
    if colors.dtype != np.uint8:
        raise ValueError("Expected uint8 RGB colors")
    valid = np.isfinite(points).all(axis=2)
    records = np.empty(np.count_nonzero(valid), dtype=[("xyz", "<f4", 3), ("rgb", "u1", 3)])
    records["xyz"] = points[valid]
    records["rgb"] = colors[valid]
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {len(records)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
    )
    return header.encode("ascii") + records.tobytes()
