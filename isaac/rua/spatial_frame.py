"""One immutable-in-time, front-aligned spatial observation for DuplexRUA."""

from __future__ import annotations

from functools import cached_property
from typing import Literal

import cv2
import numpy as np

from isaac.control.server import encode_rgb_jpeg

from .spatial import FrontCamera, cloud_ply, render_cloud, render_depth


class FrontSpatialFrame:
    """Own the RGB and metric depth before returning the DMA slot to the camera thread."""

    def __init__(
        self, mode: Literal["depth", "cloud"], camera: FrontCamera, raw_depth: np.ndarray, rgb: np.ndarray
    ):
        if mode not in ("depth", "cloud"):
            raise ValueError("Expected depth or cloud")
        self.mode = mode
        self.camera = camera
        self.depth_m = camera.depth_m(raw_depth)
        if rgb.shape != (*self.depth_m.shape, 3) or rgb.dtype != np.uint8:
            raise ValueError("Expected registered RGB and depth with identical resolution")
        self._rgb = rgb.copy()
        if mode == "depth":
            preview = render_depth(self.depth_m)
            description = "front-aligned depth, optical Z 0.20–1.20 m (near to far)"
        else:
            preview = render_cloud(self.xyz_m)
            description = (
                "top-down point cloud, highest world Z 0–0.35 m. Down = X 0.10 to 0.80 m, "
                "right = Y -0.50 to +0.50 m, ticks 0.10 m"
            )
        self.view_description = (
            f"Image 3: {description}. Blue through yellow to red = low to high, black = unknown. "
            "Visible surfaces only, including the arm. Use front RGB pixels for commands."
        )
        self.view_jpeg = encode_rgb_jpeg(preview, quality=90)

    @cached_property
    def xyz_m(self) -> np.ndarray:
        return self.camera.pointcloud(self.depth_m)

    def sample(self, u: int, v: int) -> dict:
        h, w = self.depth_m.shape
        if type(u) is not int or type(v) is not int or not (0 <= u < w and 0 <= v < h):
            raise ValueError("Expected a front RGB pixel inside the image")
        depth = float(self.depth_m[v, u])
        if not np.isfinite(depth):
            return {"depth_m": None, "xyz_m": None}
        return {"depth_m": depth, "xyz_m": self.xyz_m[v, u].tolist()}

    def metadata(self) -> dict:
        h, w = self.depth_m.shape
        return {
            **self.camera.metadata(),
            "height": h,
            "width": w,
            "depth_png": {"units": "mm", "invalid": 0, "dtype": "uint16"},
        }

    def depth_png(self) -> bytes:
        mm = np.rint(np.nan_to_num(self.depth_m) * 1000)
        if mm.max() > 65535:
            raise ValueError("Depth exceeds 16-bit millimetre range")
        ok, buf = cv2.imencode(".png", mm.astype(np.uint16))
        if not ok:
            raise RuntimeError("Failed to encode metric depth")
        return buf.tobytes()

    def cloud_ply(self) -> bytes:
        return cloud_ply(self.xyz_m, self._rgb)
