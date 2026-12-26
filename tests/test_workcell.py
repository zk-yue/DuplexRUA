"""Fast checks without Isaac Sim or a GPU."""

import ast
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from isaac.preview import verify
from isaac.workcell import geometry as g
from isaac.workcell import t_stand as stand
from isaac.workcell.t_stand import GROUND_Z, LEFT_MOUNT_POS, LEFT_MOUNT_ROT, STAND_USD
from scripts.robot_assets import CHECKSUMS, VENDOR

ROOT = Path(__file__).resolve().parents[1]


def test_table_and_mount():
    center = np.array(g.TABLE_CENTER)
    half = np.array(g.TABLE_SIZE) / 2
    np.testing.assert_allclose(center + half, (0.75, 0.45, 0))
    np.testing.assert_allclose(center - half, (0.15, -0.45, -0.028))
    assert GROUND_Z < -g.TABLE_SIZE[2] and STAND_USD.is_file()
    np.testing.assert_allclose(LEFT_MOUNT_POS, (0, 0.214142136, 0.585857864), atol=1e-8)
    np.testing.assert_allclose(g.HOME_TCP, (0.45, 0.20, 0.25))
    np.testing.assert_allclose(np.linalg.norm(LEFT_MOUNT_ROT), 1)
    assert len(set(g.ARM_JOINT_NAMES)) == len(g.ARM_HOME_DEG) == 6
    assert 2 * g.PAD_Y == 0.085


def test_stand_and_table_height():
    surface = g.TABLE_CENTER[2] + g.TABLE_SIZE[2] / 2
    np.testing.assert_allclose(surface - GROUND_Z, 0.90)
    assert 0 < stand.TUBE_RADIUS < g.TABLE_CENTER[0] - g.TABLE_SIZE[0] / 2
    assert GROUND_Z < surface < stand.PILLAR_TOP


def test_four_white_corner_legs():
    assert min(g.LEG_WHITE) >= 0.8
    assert len(g.LEG_CENTERS) == 4
    offsets = set()
    for center in g.LEG_CENTERS.values():
        xy = np.array(center[:2]) - g.TABLE_CENTER[:2]
        offsets.add(tuple(np.sign(xy)))
        np.testing.assert_allclose(np.abs(xy) + g.LEG_INSET, np.array(g.TABLE_SIZE[:2]) / 2)
        assert max(g.LEG_SIZE[:2]) / 2 < g.LEG_INSET
        np.testing.assert_allclose(center[2] - g.LEG_SIZE[2] / 2, GROUND_Z)
        np.testing.assert_allclose(center[2] + g.LEG_SIZE[2] / 2, -g.TABLE_SIZE[2])
    assert len(offsets) == 4


def test_table_optical_axis():
    forward = Rotation.from_quat(np.roll(g.CAMERA_ROS_WXYZ, -1)).apply([0, 0, 1])
    origin = np.array(g.CAMERA_POSITION)
    np.testing.assert_allclose(origin[2], 0.52)
    np.testing.assert_allclose(forward, [-(2**-0.5), 0, -(2**-0.5)], atol=1e-7)
    np.testing.assert_allclose(g.HEAD_CENTER[:2], g.MAST_XY)
    center = origin - origin[2] / forward[2] * forward
    np.testing.assert_allclose(center, g.CAMERA_TARGET, atol=0.0001)
    assert g.CAMERA_SIZE == (1280, 720)
    assert g.MAST_XY[0] > origin[0] > g.FRONT_EDGE
    assert origin[1] == g.MAST_XY[1] == g.TABLE_CENTER[1] == 0


def test_rgb_framing():
    # The working area and Home fingertips matter here. The front edge is cropped.
    points = [(x, y, 0) for x in (0.30, 0.55) for y in (-0.25, 0.25)]
    x, y, z = g.HOME_TCP
    points += [(x, y + d, z) for d in (-g.PAD_Y, g.PAD_Y)]
    rot = Rotation.from_quat(np.roll(g.CAMERA_ROS_WXYZ, -1))
    local = rot.inv().apply(np.asarray(points) - g.CAMERA_POSITION)
    assert np.all((local[:, 2] > g.CAMERA_CLIP[0]) & (local[:, 2] < g.CAMERA_CLIP[1]))
    wh = np.array(g.CAMERA_SIZE)
    f = wh[0] * g.CAMERA_FOCAL_MM / g.CAMERA_APERTURE_MM
    pixels = wh / 2 + f * local[:, :2] / local[:, 2:]
    assert np.all((pixels > 32) & (pixels < wh - 32)), pixels
    np.testing.assert_allclose(pixels[:4:2, 0] + pixels[1:4:2, 0], wh[0])
    assert pixels[0, 1] < pixels[2, 1]
    assert pixels[0, 0] < pixels[1, 0]


def test_empty_workcell_observations():
    torch = pytest.importorskip("torch")
    objects = SimpleNamespace(GetAllChildren=lambda: [])
    stage = SimpleNamespace(GetPrimAtPath=lambda path: objects if path == "/env/Objects" else None)
    tcp = torch.tensor(g.HOME_TCP)
    env = SimpleNamespace(
        scene=SimpleNamespace(stage=stage, env_prim_paths=["/env"]),
        tcp=tcp,
        surfaces=tcp + torch.tensor([[0, g.PAD_Y, 0], [0, -g.PAD_Y, 0]]),
        physics_dt=1 / 120,
        step_dt=1 / 30,
    )
    policy = {"state": torch.zeros(1, 14), "table_rgb": torch.zeros(1, 720, 1280, 3)}
    report = verify(env, policy)
    assert report["policy_inputs"] == ["state", "table_rgb"]
    assert report["objects"] == 0
    with pytest.raises(RuntimeError, match="Unexpected policy inputs"):
        verify(env, {**policy, "extra": torch.zeros(1)})
    policy["table_rgb"][0, 0, 0, 0] = 255.0
    with pytest.raises(RuntimeError, match="RGB image"):
        verify(env, policy)


def test_portable_assets():
    for path in (ROOT / "assets").glob("*.usda"):
        for ref in re.findall(r"@([^@\n]+)@", path.read_text()):
            target = (path.parent / ref).resolve()
            assert target.is_relative_to(ROOT)
            if target.is_relative_to(VENDOR) and target.suffix == ".usd":
                assert target.relative_to(VENDOR).as_posix() in CHECKSUMS
            else:
                assert target.is_file()
    for subdir in ("isaac", "assets", "blender"):
        for file in (ROOT / subdir).rglob("*.py"):
            source = file.read_text()
            ast.parse(source)
            assert not re.search(r"/(?:home|Users)/[^/]+/", source), file
