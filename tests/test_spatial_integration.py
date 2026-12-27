"""Offline RGB-D capture, export and history checks with synthetic camera buffers."""

import json
import struct
import sys
import threading
from pathlib import Path
from types import ModuleType, SimpleNamespace

import cv2
import numpy as np
import pytest

from duplex_rua import RuaFrameBundle, RuaHistoryStore
from isaac.rua.spatial import FrontCamera
from isaac.rua.spatial_frame import FrontSpatialFrame

H, W = 96, 128
K = np.array([[120, 0, 64], [0, 100, 48], [0, 0, 1]], np.float32)
POSITION = np.array([0.45, 0.03, 0.60], np.float32)
DOWN = np.array([0, 1, 0, 0], np.float32)
RGB = (25, 90, 170)


def _buffers():
    depth = np.full((H, W, 1), 0.5, np.float32)
    depth[1, 2, 0] = np.inf
    depth[1, 3, 0] = 0.6017
    return depth, np.full((H, W, 3), RGB, np.uint8)


def _camera():
    return FrontCamera(K, POSITION, DOWN, (0.05, 3.0))


def _decode(data):
    return cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_UNCHANGED)


@pytest.mark.parametrize("mode", ["depth", "cloud"])
def test_spatial_frame_owns_pixels_and_exports_registered_color(mode):
    depth, rgb = _buffers()
    spatial = FrontSpatialFrame(mode, _camera(), depth, rgb)
    # Reuse both source buffers before the first sample or PLY export.
    depth.fill(1)
    rgb.fill(255)
    sample = spatial.sample(76, 38)
    assert sample["depth_m"] == 0.5
    assert sample["xyz_m"] == pytest.approx([0.5, 0.08, 0.1], abs=1e-6)
    assert spatial.sample(2, 1) == {"depth_m": None, "xyz_m": None}
    assert np.isnan(spatial.xyz_m[1, 2]).all()
    for u, v in [(-1, 0), (W, 0), (0, -1), (0, H), (0.5, 2), (True, 1)]:
        with pytest.raises(ValueError):
            spatial.sample(u, v)
    image = _decode(spatial.view_jpeg)
    assert image.shape == (H, W, 3) and image.dtype == np.uint8
    assert image.any() and mode in spatial.view_description
    header, points = spatial.cloud_ply().split(b"end_header\n", 1)
    assert f"element vertex {H * W - 1}\n".encode() in header
    # This vertex follows the invalid sample, which must have been removed.
    x, y, z, r, g, b = struct.unpack_from("<fffBBB", points, (38 * W + 76 - 1) * 15)
    assert (x, y, z) == pytest.approx(sample["xyz_m"])
    assert (r, g, b) == RGB


@pytest.mark.parametrize("mode", ["depth", "cloud"])
def test_metric_archive_is_shared_but_only_previews_are_model_inputs(tmp_path, mode):
    spatial = FrontSpatialFrame(mode, _camera(), *_buffers())
    bundle = RuaFrameBundle(
        b"raw-front",
        b"raw-wrist",
        b"front-overlay",
        b"wrist-overlay",
        seq=17,
        wall_ts=111.25,
        sim_time_s=0.75,
        spatial=spatial,
    )
    history = RuaHistoryStore(tmp_path)
    fast = history.save_frame_bundle(bundle, label="fast")
    slow = history.save_frame_bundle(bundle, label="planner")
    assert not bundle.image_paths and fast.spatial_path != slow.spatial_path
    for frame in (fast, slow):
        assert [Path(p).read_bytes() for p in frame.image_paths] == [
            b"front-overlay",
            b"wrist-overlay",
            spatial.view_jpeg,
        ]
    [png] = history.frames_dir.glob("*.png")
    [sidecar] = history.frames_dir.glob("*.json")
    assert sidecar == png.with_suffix(".json")
    mm = _decode(png.read_bytes())
    assert mm.dtype == np.uint16 and mm.shape == (H, W)
    assert (mm[1, 2], mm[1, 3], mm[38, 76]) == (0, 602, 500)
    data = json.loads(sidecar.read_text())
    assert data == dict(spatial.metadata(), seq=17, wall_ts=111.25, sim_time_s=0.75)
    assert data["depth_png"] == {"units": "mm", "invalid": 0, "dtype": "uint16"}
    assert data["K"] == K.tolist()
    assert data["height"] == H and data["width"] == W


def test_spatial_frame_requires_registered_rgb():
    depth, rgb = _buffers()
    for wrong in (rgb[:, :-1], rgb[..., 0], rgb.astype(np.float32)):
        with pytest.raises(ValueError):
            FrontSpatialFrame("depth", _camera(), depth, wrong)


@pytest.fixture
def sim(monkeypatch, request):
    """Only tensor buffers and Isaac Lab math are needed by the capture thread."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("isaaclab")
    for name in ("omni", "omni.log"):
        if name not in sys.modules:
            monkeypatch.setitem(sys.modules, name, ModuleType(name))
    from isaac.rua.realtime_sim import RealtimeUr5Sim

    mode = request.param
    depth, rgb = _buffers()
    front = SimpleNamespace(output={"rgb": torch.from_numpy(rgb[None])})
    if mode != "rgb":
        front.intrinsic_matrices = torch.tensor(K[None])
        front.pos_w = torch.tensor(POSITION[None])
        front.quat_w_ros = torch.tensor(DOWN[None])
        front.output["distance_to_image_plane"] = torch.from_numpy(depth[None])
    wrist = SimpleNamespace(
        output={"rgb": torch.zeros((1, H, W, 3), dtype=torch.uint8)},
        pos_w=torch.tensor(POSITION[None]),
        quat_w_ros=torch.tensor(DOWN[None]),
    )
    env = SimpleNamespace(
        cfg=SimpleNamespace(realtime=True, cube_size=0.045),
        step_dt=1 / 30,
        tcp=torch.tensor([0.45, 0.0, 0.25]),
        wrist_q=torch.tensor([1.0, 0.0, 0.0, 0.0]),
        surfaces=torch.tensor([[0, 0, 0], [0, 0.085, 0]]),
        scene=SimpleNamespace(
            sensors={"table_cam": SimpleNamespace(data=front), "wrist_cam": SimpleNamespace(data=wrist)}
        ),
        reset=lambda **kwargs: None,
        get_cube_poses=dict,
    )
    driver = RealtimeUr5Sim(env) if mode == "rgb" else RealtimeUr5Sim(env, spatial_mode=mode)
    try:
        driver.initialize_on_main_thread()
        yield driver
    finally:
        driver.stop()


@pytest.mark.parametrize("sim", ["rgb"], indirect=True)
def test_rgb_default_needs_no_depth_stream_or_front_calibration(sim, tmp_path):
    frame = sim.get_latest_frames()
    assert frame.spatial is None and sim.spatial_mode == "rgb"
    history = RuaHistoryStore(tmp_path)
    saved = history.save_frame_bundle(frame)
    assert saved.spatial_path is None
    assert saved.image_paths == [saved.d435_path, saved.wrist_path]
    assert set(history.frames_dir.iterdir()) == {Path(s) for s in saved.image_paths}


@pytest.mark.parametrize("sim", ["depth", "cloud"], indirect=True)
def test_cpu_capture_freezes_depth_rgb_and_pose_before_deferred_encode(sim, monkeypatch, tmp_path):
    from isaac.rua import realtime_sim

    first = sim.get_latest_frames()
    assert first.spatial.mode == sim.spatial_mode
    front = sim.env.scene.sensors["table_cam"].data
    z = front.output["distance_to_image_plane"]
    z.fill_(0.4)
    encoding, release = threading.Event(), threading.Event()

    def deferred(*args, **kwargs):
        encoding.set()
        assert release.wait(timeout=2)
        return FrontSpatialFrame(*args, **kwargs)

    monkeypatch.setattr(realtime_sim, "FrontSpatialFrame", deferred)
    try:
        sim._schedule_camera_encode(force=True)
        assert encoding.wait(timeout=1)
        # A later control tick can overwrite sensor buffers before encoding finishes.
        z.fill_(1.5)
        front.output["rgb"].zero_()
        front.pos_w[0, 2] = 0.8
        sim.env.tcp[1] = 0.1
        sim._publish_proprio_and_cubes()
    finally:
        release.set()
    with sim._frame_cond:
        assert sim._frame_cond.wait_for(lambda: sim._cached_bundle.seq > first.seq, timeout=2)
    second = sim.get_latest_frames()
    assert second.proprio["eef_pose"]["position"][1] == 0.0
    assert first.spatial.sample(64, 48)["depth_m"] == 0.5
    assert second.spatial.sample(64, 48)["xyz_m"] == pytest.approx([0.45, 0.03, 0.2], abs=1e-6)
    _, data = second.spatial.cloud_ply().split(b"end_header\n", 1)
    assert struct.unpack_from("<fffBBB", data)[3:] == RGB
    np.testing.assert_allclose(_decode(second.d435_jpeg)[0, 0, ::-1], RGB, atol=3)
    saved = RuaHistoryStore(tmp_path).save_frame_bundle(second)
    assert len(saved.image_paths) == 3
    assert Path(saved.image_paths[2]).read_bytes() == second.spatial.view_jpeg

    # A scene reset must use the new optical pose without changing the old point cloud.
    sim.initialize_on_main_thread()
    latest = sim.get_latest_frames()
    assert latest.seq > second.seq
    assert latest.spatial.sample(64, 48)["xyz_m"] == pytest.approx([0.45, 0.03, -0.7], abs=1e-6)
    assert second.spatial.sample(64, 48)["depth_m"] == pytest.approx(0.4)


@pytest.mark.parametrize("sim", ["cloud"], indirect=True)
def test_mismatched_sensor_resolution_surfaces_worker_failure(sim):
    front = sim.env.scene.sensors["table_cam"].data
    front.output["distance_to_image_plane"] = front.output["distance_to_image_plane"][:, :-1]
    with pytest.raises(RuntimeError, match="encoding failed") as failure:
        sim.initialize_on_main_thread()
    assert isinstance(failure.value.__cause__, ValueError)
