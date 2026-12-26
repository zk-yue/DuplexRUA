"""Pinhole projection and visual references for the front and wrist cameras.

Uses camera calibration and robot proprioception only.
"""

from __future__ import annotations

import math
from typing import Literal

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from duplex_rua.commands import PLANE_Z_PRESETS as PLANE_Z_PRESETS
from duplex_rua.commands import resolve_plane_z as resolve_plane_z
from isaac.tasks.rgb_stack_spec import TASK_CAMERA_SIZE, WRIST_CAM_CLIP, WRIST_CAM_FOCAL_MM
from isaac.workcell.geometry import (
    CAMERA_APERTURE_MM,
    CAMERA_FOCAL_MM,
    CAMERA_POSITION,
    CAMERA_ROS_WXYZ,
)

_CAM_POS = np.asarray(CAMERA_POSITION, dtype=np.float64)
_Q = CAMERA_ROS_WXYZ
# Rotation matrix mapping ROS optical frame (+X right, +Y down, +Z forward) -> world frame.
_R_CAM_TO_WORLD = Rotation.from_quat([_Q[1], _Q[2], _Q[3], _Q[0]]).as_matrix()
_R_WORLD_TO_CAM = _R_CAM_TO_WORLD.T


def camera_intrinsics(
    width: int = TASK_CAMERA_SIZE[0], height: int = TASK_CAMERA_SIZE[1]
) -> tuple[float, float, float, float]:
    """Return ``(fx, fy, cx, cy)`` in pixels for the rectified Front D435 stream."""
    fx = float(width) * (CAMERA_FOCAL_MM / CAMERA_APERTURE_MM)
    fy = fx  # Square pixels (USD vertical aperture defaults to horizontal_aperture * H / W).
    cx = float(width) / 2.0
    cy = float(height) / 2.0
    return fx, fy, cx, cy


def pixel_to_world_xy(
    u: float,
    v: float,
    *,
    plane_z: float = PLANE_Z_PRESETS["top"],
    width: int = TASK_CAMERA_SIZE[0],
    height: int = TASK_CAMERA_SIZE[1],
) -> tuple[float, float]:
    """Back-project Front D435 pixel ``(u, v)`` onto horizontal plane ``z = plane_z``.

    ``u`` is horizontal pixel coordinate in ``[0, width]`` (left -> right),
    ``v`` is vertical pixel coordinate in ``[0, height]`` (top -> bottom).
    """
    u_clamped = min(max(float(u), 0.0), float(width))
    v_clamped = min(max(float(v), 0.0), float(height))
    fx, fy, cx, cy = camera_intrinsics(width, height)
    ray_cam = np.array([(u_clamped - cx) / fx, (v_clamped - cy) / fy, 1.0], dtype=np.float64)
    ray_world = _R_CAM_TO_WORLD @ ray_cam
    if ray_world[2] >= -1e-6:
        raise ValueError(f"Pixel ({u}, {v}) ray does not intersect horizontal plane z={plane_z}")
    t = (float(plane_z) - _CAM_POS[2]) / ray_world[2]
    if t <= 0.0 or not math.isfinite(t):
        raise ValueError(f"Invalid ray intersection distance t={t} for pixel ({u}, {v})")
    hit = _CAM_POS + t * ray_world
    return float(hit[0]), float(hit[1])


def world_to_pixel(
    xyz: tuple[float, float, float],
    *,
    width: int = TASK_CAMERA_SIZE[0],
    height: int = TASK_CAMERA_SIZE[1],
) -> tuple[float, float]:
    """Project a 3D world point ``(x, y, z)`` into Front D435 pixel coordinates ``(u, v)``."""
    p_world = np.asarray(xyz, dtype=np.float64)
    p_cam = _R_WORLD_TO_CAM @ (p_world - _CAM_POS)
    if p_cam[2] <= 1e-6:
        raise ValueError(f"World point {xyz} is behind the D435 camera")
    fx, fy, cx, cy = camera_intrinsics(width, height)
    u = fx * (p_cam[0] / p_cam[2]) + cx
    v = fy * (p_cam[1] / p_cam[2]) + cy
    return float(u), float(v)


def _in_frame(uv: tuple[float, float], width: int, height: int) -> bool:
    return 0.0 <= uv[0] < width and 0.0 <= uv[1] < height


def wrist_shadow_pixel(
    tcp_xyz: tuple[float, float, float] | np.ndarray,
    camera_xyz: tuple[float, float, float] | np.ndarray,
    camera_quat_wxyz: tuple[float, float, float, float] | np.ndarray,
    *,
    plane_z: float = PLANE_Z_PRESETS["top"],
) -> tuple[float, float] | None:
    """Project the TCP's vertical reference on the cube-top plane into the wrist image.

    The live camera pose maps ROS optical axes (+X right, +Y down, +Z forward)
    to the world frame. An uninitialized or out-of-view reference has no marker.
    """
    tcp = np.asarray(tcp_xyz, dtype=np.float64)
    camera = np.asarray(camera_xyz, dtype=np.float64)
    quat = np.asarray(camera_quat_wxyz, dtype=np.float64)
    if tcp.shape != (3,) or camera.shape != (3,) or quat.shape != (4,):
        return None
    if not all(np.isfinite(a).all() for a in (tcp, camera, quat)) or np.linalg.norm(quat) < 1e-8:
        return None
    shadow = np.array([tcp[0], tcp[1], plane_z])
    rotation = Rotation.from_quat(np.roll(quat, -1))
    x, y, z = rotation.apply(shadow - camera, inverse=True)
    if not WRIST_CAM_CLIP[0] <= z <= WRIST_CAM_CLIP[1]:
        return None
    width, height = TASK_CAMERA_SIZE
    focal_px = width * WRIST_CAM_FOCAL_MM / CAMERA_APERTURE_MM
    uv = (float(width / 2 + focal_px * x / z), float(height / 2 + focal_px * y / z))
    return uv if _in_frame(uv, width, height) else None


def annotate_d435_for_vlm(
    rgb_uint8: np.ndarray,
    *,
    last_target_uv: tuple[float, float] | None = None,
    tcp_shadow_uv: tuple[float, float] | None = None,
    step_px: int = 80,
) -> np.ndarray:
    """Overlay subtle calibrated pixel coordinate ruler ticks, optional robot TCP
    projection onto z=0.045m (pure proprioception + hand-eye calib), and optional
    last-target crosshair on a copy of the Front D435 RGB frame.
    """
    out = np.ascontiguousarray(rgb_uint8, dtype=np.uint8).copy()
    h, w = out.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX

    # Subtle translucent grid lines every `step_px` pixels so the VLM reads exact (u, v) effortlessly.
    overlay = out.copy()
    for x in range(step_px, w, step_px):
        cv2.line(overlay, (x, 0), (x, h), (220, 230, 240), 1)
    for y in range(step_px, h, step_px):
        cv2.line(overlay, (0, y), (w, y), (220, 230, 240), 1)
    cv2.addWeighted(overlay, 0.22, out, 0.78, 0.0, dst=out)

    # Crisp pixel coordinate ticks along top and left borders.
    for x in range(step_px, w, step_px):
        cv2.line(out, (x, 0), (x, 8), (255, 255, 255), 1)
        cv2.putText(out, str(x), (x - 12, 20), font, 0.38, (15, 23, 42), 2, cv2.LINE_AA)
        cv2.putText(out, str(x), (x - 12, 20), font, 0.38, (248, 250, 252), 1, cv2.LINE_AA)
    for y in range(step_px, h, step_px):
        cv2.line(out, (0, y), (8, y), (255, 255, 255), 1)
        cv2.putText(out, str(y), (10, y + 4), font, 0.38, (15, 23, 42), 2, cv2.LINE_AA)
        cv2.putText(out, str(y), (10, y + 4), font, 0.38, (248, 250, 252), 1, cv2.LINE_AA)

    if tcp_shadow_uv is not None and _in_frame(tcp_shadow_uv, w, h):
        tx = min(round(tcp_shadow_uv[0]), w - 1)
        ty = min(round(tcp_shadow_uv[1]), h - 1)
        cv2.circle(out, (tx, ty), 8, (15, 23, 42), 2, cv2.LINE_AA)
        cv2.circle(out, (tx, ty), 7, (34, 197, 94), 2, cv2.LINE_AA)
        cv2.line(out, (tx - 12, ty), (tx + 12, ty), (34, 197, 94), 1, cv2.LINE_AA)
        cv2.line(out, (tx, ty - 12), (tx, ty + 12), (34, 197, 94), 1, cv2.LINE_AA)

    if last_target_uv is not None:
        cx_i = int(round(min(max(last_target_uv[0], 0.0), float(w - 1))))
        cy_i = int(round(min(max(last_target_uv[1], 0.0), float(h - 1))))
        cv2.circle(out, (cx_i, cy_i), 11, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.circle(out, (cx_i, cy_i), 9, (240, 40, 40), 2, cv2.LINE_AA)
        cv2.line(out, (cx_i - 15, cy_i), (cx_i + 15, cy_i), (240, 40, 40), 1, cv2.LINE_AA)
        cv2.line(out, (cx_i, cy_i - 15), (cx_i, cy_i + 15), (240, 40, 40), 1, cv2.LINE_AA)
    return out


def annotate_wrist_for_vlm(
    rgb_uint8: np.ndarray, *, tcp_shadow_uv: tuple[float, float] | None | Literal["center"] = "center"
) -> np.ndarray:
    """Mark the projected TCP reference. Explicit None hides it, omission marks the optical center."""
    out = np.ascontiguousarray(rgb_uint8, dtype=np.uint8).copy()
    h, w = out.shape[:2]
    if tcp_shadow_uv == "center":
        cx, cy = w // 2, h // 2
    elif tcp_shadow_uv is None or not _in_frame(tcp_shadow_uv, w, h):
        return out
    else:
        cx = min(round(tcp_shadow_uv[0]), w - 1)
        cy = min(round(tcp_shadow_uv[1]), h - 1)
    overlay = out.copy()
    cv2.line(overlay, (cx, 0), (cx, h), (56, 189, 248), 1)
    cv2.line(overlay, (0, cy), (w, cy), (56, 189, 248), 1)
    cv2.circle(overlay, (cx, cy), 14, (56, 189, 248), 1, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.45, out, 0.55, 0.0, dst=out)
    return out
