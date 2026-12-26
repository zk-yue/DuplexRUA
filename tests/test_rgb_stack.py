"""Offline unit tests for the language-conditioned RGB cube stacking task."""

import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from isaac.tasks.rgb_stack_spec import (
    ALL_ORDERS,
    CUBE_COLORS,
    CUBE_SIZE,
    DEFAULT_ORDER,
    MIN_CUBE_SEPARATION,
    SPAWN_X_RANGE,
    SPAWN_Y_RANGE,
    TASK_CAMERA_SIZE,
    evaluate_stack,
    format_instruction,
    order_to_matrix,
    order_to_one_hot,
    parse_instruction,
    sample_cube_poses,
    validate_order,
)
from isaac.workcell import geometry as g


def test_format_and_parse_round_trip_all_orders():
    rng = np.random.default_rng(42)
    for order in ALL_ORDERS:
        for lang in ("zh", "en"):
            for _ in range(10):
                text = format_instruction(order, language=lang, rng=rng)
                assert parse_instruction(text) == order, (lang, order, text)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("从下到上依次为红、绿、蓝", ("red", "green", "blue")),
        ("请将三个RGB物块从下到上按蓝、红、绿堆叠起来", ("blue", "red", "green")),
        ("从上到下依次为蓝、绿、红", ("red", "green", "blue")),
        ("自上而下：红 蓝 绿", ("green", "blue", "red")),
        ("把绿色方块放到红色方块上面，再把蓝色方块放到绿色方块上面。", ("red", "green", "blue")),
        ("红在最下面，绿在中间，蓝在最上面", ("red", "green", "blue")),
        ("最上面是红色，中间是蓝色，最下面是绿色", ("green", "blue", "red")),
        ("蓝在绿上，绿在红上", ("red", "green", "blue")),
        ("红在绿下，绿在蓝下", ("red", "green", "blue")),
        ("Stack the cubes from bottom to top: green, blue, red.", ("green", "blue", "red")),
        ("Stack from top to bottom: red, green, blue.", ("blue", "green", "red")),
        ("Place blue on top of green, and green on top of red.", ("red", "green", "blue")),
        ("Put red under green and green under blue.", ("red", "green", "blue")),
        ("red at the bottom, blue in the middle, green on top", ("red", "blue", "green")),
        ("RGB", ("red", "green", "blue")),
        ("B-R-G", ("blue", "red", "green")),
    ],
)
def test_parse_instruction_variants(text, expected):
    assert parse_instruction(text) == expected


@pytest.mark.parametrize(
    "bad_text",
    [
        "",
        "   ",
        "把红色和绿色叠起来",
        "把红色放到红色上面",
        "红在绿上，绿在红上",
        "最下面是红色，最下面是蓝色",
        "从下到上又从上到下：红绿蓝",
        "put red on green",
    ],
)
def test_parse_instruction_rejects_invalid(bad_text):
    with pytest.raises(ValueError):
        parse_instruction(bad_text)


def test_order_encodings():
    seen = set()
    for order in ALL_ORDERS:
        oh = order_to_one_hot(order)
        assert oh.shape == (6,) and oh.sum() == 1.0
        seen.add(int(np.argmax(oh)))
        mat = order_to_matrix(order)
        assert mat.shape == (3, 3)
        np.testing.assert_allclose(mat.sum(axis=0), 1.0)
        np.testing.assert_allclose(mat.sum(axis=1), 1.0)
        for slot, color in enumerate(order):
            assert mat[slot, CUBE_COLORS.index(color)] == 1.0
    assert len(seen) == 6
    with pytest.raises(ValueError):
        validate_order(("red", "red", "blue"))


def test_sample_cube_poses_bounds_and_camera_visibility():
    rng = np.random.default_rng(123)
    rot = Rotation.from_quat(np.roll(g.CAMERA_ROS_WXYZ, -1))
    wh = np.array(TASK_CAMERA_SIZE)
    f = wh[0] * g.CAMERA_FOCAL_MM / g.CAMERA_APERTURE_MM

    def check_visible(points_xyz):
        local = rot.inv().apply(np.asarray(points_xyz) - g.CAMERA_POSITION)
        assert np.all((local[:, 2] > g.CAMERA_CLIP[0]) & (local[:, 2] < g.CAMERA_CLIP[1]))
        pixels = wh / 2 + f * local[:, :2] / local[:, 2:]
        assert np.all((pixels > 24) & (pixels < wh - 24)), pixels

    # Check deterministic default poses plus randomized draws and 3-cube stacked towers.
    for randomize in (False, True, True, True):
        poses = sample_cube_poses(rng, randomize=randomize)
        pts = []
        for color in CUBE_COLORS:
            pos, quat = poses[color]
            assert SPAWN_X_RANGE[0] <= pos[0] <= SPAWN_X_RANGE[1]
            assert SPAWN_Y_RANGE[0] <= pos[1] <= SPAWN_Y_RANGE[1]
            assert pos[2] > 0.001 + CUBE_SIZE / 2.0
            np.testing.assert_allclose(np.linalg.norm(quat), 1.0)
            pts.append(np.array(pos))
        for i in range(3):
            for j in range(i + 1, 3):
                assert np.linalg.norm(pts[i][:2] - pts[j][:2]) >= MIN_CUBE_SEPARATION - 1e-9
        # Both resting cubes and a 3-cube stack built on any spawn location must stay in D435 view.
        check_visible(pts)
        check_visible([[p[0], p[1], 3.0 * CUBE_SIZE] for p in pts])


def test_evaluate_stack_stages_order_and_symmetries():
    z0 = 0.0015 + CUBE_SIZE / 2.0
    id_q = (1.0, 0.0, 0.0, 0.0)
    # 90-degree pitch rotation: still flat on a cube face!
    rot_90x = (math.cos(math.pi / 4), math.sin(math.pi / 4), 0.0, 0.0)
    # 30-degree tilt: not flat.
    tilt_30x = (math.cos(math.radians(15)), math.sin(math.radians(15)), 0.0, 0.0)

    unstacked = {
        "red": ((0.45, -0.14, z0), id_q),
        "green": ((0.45, 0.00, z0), id_q),
        "blue": ((0.45, 0.14, z0), id_q),
    }
    res_init = evaluate_stack(unstacked, DEFAULT_ORDER, tcp_pos=(0.45, 0.20, 0.15), gripper_gap_m=0.085)
    assert res_init.base_on_table
    assert not res_init.stage1_stacked
    assert not res_init.all_stacked
    assert not res_init.success

    stage1 = {
        "red": ((0.45, -0.14, z0), id_q),
        "green": ((0.45, -0.14, z0 + CUBE_SIZE), rot_90x),
        "blue": ((0.45, 0.14, z0), id_q),
    }
    res_s1 = evaluate_stack(stage1, DEFAULT_ORDER, tcp_pos=(0.45, 0.20, 0.15), gripper_gap_m=0.085)
    assert res_s1.stage1_stacked
    assert not res_s1.stage2_stacked
    assert not res_s1.success
    assert res_s1.reward > res_init.reward

    stacked_rgb = {
        "red": ((0.45, -0.14, z0), id_q),
        "green": ((0.45, -0.14, z0 + CUBE_SIZE), rot_90x),
        "blue": ((0.45, -0.14, z0 + 2 * CUBE_SIZE), id_q),
    }
    # Still holding top block (TCP at top block center, closed gripper) -> stacked, not released.
    res_held = evaluate_stack(
        stacked_rgb, DEFAULT_ORDER, tcp_pos=(0.45, -0.14, z0 + 2 * CUBE_SIZE), gripper_gap_m=0.045
    )
    assert res_held.all_stacked
    assert not res_held.released
    assert not res_held.success
    assert res_held.reward > res_s1.reward

    # Released cleanly -> full success.
    res_ok = evaluate_stack(stacked_rgb, DEFAULT_ORDER, tcp_pos=(0.45, -0.14, 0.25), gripper_gap_m=0.085)
    assert res_ok.all_stacked
    assert res_ok.released
    assert res_ok.success
    assert res_ok.reward > res_held.reward

    # Wrong order requested -> must NOT succeed!
    res_wrong_order = evaluate_stack(
        stacked_rgb, ("red", "blue", "green"), tcp_pos=(0.45, -0.14, 0.25), gripper_gap_m=0.085
    )
    assert not res_wrong_order.stage1_stacked
    assert not res_wrong_order.success

    # Tilted top cube -> must NOT succeed!
    stacked_tilted = {
        "red": ((0.45, -0.14, z0), id_q),
        "green": ((0.45, -0.14, z0 + CUBE_SIZE), id_q),
        "blue": ((0.45, -0.14, z0 + 2 * CUBE_SIZE), tilt_30x),
    }
    res_tilt = evaluate_stack(stacked_tilted, DEFAULT_ORDER, tcp_pos=(0.45, -0.14, 0.25), gripper_gap_m=0.085)
    assert res_tilt.stage1_stacked
    assert not res_tilt.stage2_stacked
    assert not res_tilt.success
