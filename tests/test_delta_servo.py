"""Delta corrections use camera geometry and measured arm state, independent of the scene."""

from __future__ import annotations

import time
from dataclasses import replace

import pytest

from duplex_rua import RuaFrameBundle, RuaHistoryStore, RuaPlan, RuaRuntime, RuaRuntimeConfig
from duplex_rua.delta import DeltaServo, GripRecord, parse_delta_turn
from duplex_rua.parser import parse_rua_action_line
from duplex_rua.planning import PlanningMemory, PlanUpdate, ToolState
from isaac.rua.camera_calib import pixel_to_world_xy, world_to_pixel

START = (0.45, 0.0, 0.25)


def test_image_correction_is_a_single_bounded_translation_from_measured_pose():
    u, v = world_to_pixel((0.49, -0.17, 0.06))
    text = f"image_delta {u} {v} 0.06 -0.03"
    cmd = parse_delta_turn(text, START, pixel_to_world_xy)
    assert cmd.verb == "move_delta"
    xyz = [cmd.args[k] for k in ("dx", "dy", "dz")]
    assert xyz == pytest.approx([0.04, -0.17, -0.03])
    move = DeltaServo(0.12).resolve(START, (0.47, 0, 0.25), xyz)
    assert move.travel == pytest.approx((0.02, -0.12, -0.03))
    assert move.limited and "gripper" not in cmd.args
    assert parse_rua_action_line(text) is None
    assert parse_delta_turn(text, START, None) is None


def test_explicit_center_is_one_bounded_correction_toward_the_model_selected_height():
    u, v = world_to_pixel((0.46, 0.14, 0.025))
    text = f"image_delta {u} {v} 0.025 center"
    cmd = parse_delta_turn(text, START, pixel_to_world_xy)
    assert cmd.verb == "move_delta"
    xyz = [cmd.args[k] for k in ("dx", "dy", "dz")]
    assert xyz == pytest.approx((0.01, 0.14, -0.225))
    servo = DeltaServo(0.12)
    initial = servo.resolve(START, START, xyz)
    assert initial.target == pytest.approx((0.46, 0.12, 0.13))
    assert initial.limited and "gripper" not in cmd.args
    cmd = parse_delta_turn(text, initial.target, pixel_to_world_xy)
    xyz = [cmd.args[k] for k in ("dx", "dy", "dz")]
    final = servo.resolve(initial.target, (0.46, 0.14, 0.065), xyz)
    assert final.travel == pytest.approx((0, 0, -0.04))
    assert final.target == pytest.approx((0.46, 0.14, 0.025))
    assert parse_rua_action_line(text) is None
    # The reference plane under a carried object is not a safe pad height.
    assert parse_delta_turn(text, START, pixel_to_world_xy, gripper_closed=True) is None
    carry = parse_delta_turn(f"image_delta {u} {v} 0.025 0", START, pixel_to_world_xy, gripper_closed=True)
    assert carry.args["dz"] == 0


@pytest.mark.parametrize(
    "args",
    [
        "300 240 0.05",
        "640 220 0 0",
        "20 -1 0 0",
        "3 4 nan 0",
        "3 4 0 center",
        "3 4 0.01 center",
        "3 4 0.04 cen",
        "3 4 0.04 center\ngrip grasp",
        "3 4 0 inf",
        "2 3 -5 0",
        "2 3 0 0 grip=open",
        "2 3 0 0\ngrip grasp",
        "10 10 0\n0",
    ],
)
def test_invalid_image_corrections_are_rejected(args):
    assert parse_delta_turn("image_delta " + args, START, pixel_to_world_xy) is None


def test_grasp_evidence_is_relative_to_the_gripper_command_and_never_assumes_success():
    for height in (0.04, 0.12):
        grasp = GripRecord(5, True, height)
        first = grasp.feedback(height + 0.01)
        assert "+10 mm" in first and "Check both pads" in first
        lifted = grasp.feedback(height + 0.09)
        assert "+90 mm" in lifted and "If carrying clear" in lifted
        assert "stayed behind" in lifted and "grip open" in lifted
        assert "visibly empty" in lifted and "only when supported" in lifted
        assert not grasp.lowered(height + 0.08)
        lowered = grasp.feedback(height + 0.03)
        assert grasp.lowered(height + 0.03)
        assert "lowered 60 mm" in lowered and "intended support" in lowered
        assert "stayed behind" not in lowered
        assert not GripRecord(11, True, height).lowered(height - 0.03)
        release = GripRecord(12, False, height).feedback(height + 0.09)
        assert "opened at step 12" in release and "If complete" in release
        assert "Grasp commanded" not in release
        assert "re-align" in release


def test_reference_keeps_one_estimate_across_descent_without_using_it_as_a_release_height():
    servo = DeltaServo(0.12)
    assert not servo.reference_feedback(1, 0.25, closed=False)
    servo.note_reference(1, 280, 243, 0.03)
    text = servo.reference_feedback(2, 0.065, closed=False)
    assert "(280,243), H=0.030 m" in text and "-0.035 m" in text
    assert "+0.005 m" in servo.reference_feedback(7, 0.025, closed=False)
    assert not servo.reference_feedback(8, 0.085, closed=False)
    servo.note_reference(8, 420, 250, 0.1)
    placement = servo.reference_feedback(9, 0.085, closed=True)
    assert "(420,250)" in placement and "Vertical error" not in placement


def test_progress_is_subtracted_before_limiting_the_remaining_distance():
    servo = DeltaServo(0.12)
    live = (0.57, -0.04, 0.23)
    step = servo.resolve(START, live, (0.20, -0.20, -0.04))
    assert step.travel == pytest.approx((0.08, -0.12, -0.02))
    assert step.limited
    assert servo.resolve(START, live, (0.20, -0.12, 0)).target == pytest.approx((0.65, -0.12, 0.23))


def test_live_progress_does_not_reverse_or_enlarge_an_increment():
    servo = DeltaServo(0.12)
    # The arm has passed X, moved away from Y and continued descending.
    live = (0.49, 0.052, 0.19)
    correction = servo.resolve(START, live, (0.01, -0.10, -0.1))
    assert correction.travel == pytest.approx((0, -0.10, -0.04))
    assert correction.target == pytest.approx((0.49, -0.048, 0.15))
    assert correction.limited
    assert servo.resolve(START, live, (0, 0, 0)).target == live


def test_alternating_offsets_damp_independently_and_consistent_steps_recover():
    servo = DeltaServo(0.12)
    servo.resolve(START, START, (0, 0.10, -0.12))
    reverse = servo.resolve(START, START, (0.09, -0.10, 0.12))
    assert reverse.travel == pytest.approx((0.09, -0.05, 0.12))
    assert reverse.limited
    corrections = [
        servo.resolve(START, START, (0, dy, 0)).travel[1] for dy in (0.12, -0.12, -0.12, -0.12, -0.12, -0.12)
    ]
    assert corrections == pytest.approx((0.025, -0.0125, -0.025, -0.05, -0.10, -0.12))
    assert servo.resolve(START, START, (0, 0.002, 0)).travel[1] == 0.002
    # A different goal or a post-grip phase has no inherited damping.
    assert DeltaServo(0.12).resolve(START, START, (0, -0.12, 0)).travel[1] == -0.12


def test_small_custom_limit_is_never_raised_by_damping_floor():
    servo = DeltaServo(0.004)
    for sign in (1, -1, 1):
        move = servo.resolve(START, START, (sign * 0.2, -sign * 0.03, 0.05))
        assert move.travel == pytest.approx((sign * 0.004, -sign * 0.004, 0.004))
        assert move.limited
    with pytest.raises(ValueError):
        servo.resolve(START, START, (0, float("nan"), 0))
    for bad in (-1, 0, float("inf"), float("nan")):
        with pytest.raises(ValueError):
            RuaRuntimeConfig(delta_max_step_m=bad)


def test_no_stall_on_a_single_command_during_progress_or_after_reversal():
    servo = DeltaServo(0.12)
    step = servo.resolve(START, START, (0.03, 0, 0))
    servo.record(1.0, START, step)
    assert not servo.stalled(2.0, START)
    servo.record(1.1, START, step)
    assert not servo.stalled(1.2, START)
    assert not servo.stalled(1.5, (0.455, 0, 0.25))
    assert servo.stalled(1.5, START) == "+X"
    servo.record(1.6, START, servo.resolve(START, START, (-0.02, 0, 0)))
    assert not servo.stalled(2.0, START)


@pytest.mark.parametrize("cleared", [(0.445, 0, 0.25), (0.45, 0, 0.26)])
def test_stall_requires_measured_progress_away_or_sideways(cleared):
    servo = DeltaServo(0.12)
    for t in (1, 1.2):
        servo.record(t, START, servo.resolve(START, START, (0.03, 0, 0)))
    assert servo.check_progress(1.5, START) == "+X"
    servo.record(1.6, START, servo.resolve(START, START, (-0.03, 0, 0.04)))
    assert servo.check_progress(1.7, START) == "+X"
    assert servo.check_progress(1.8, (0.455, 0.0001, 0.25)) == "+X"
    assert not servo.check_progress(1.9, cleared)


def test_delta_advice_valid_for_one_matching_pose_only():
    memory = PlanningMemory(1, 8)
    source = ToolState(START, (0, 0, 179), -1)
    plan = RuaPlan("Check pad alignment")
    memory.latest = PlanUpdate(plan, time.monotonic(), 1, source)
    assert memory.delta_advice(replace(source, rpy=(0, 0, -179))) == plan.advice
    assert not memory.delta_advice(source)
    assert memory.advice == plan.advice  # primitive and dashboard remain unchanged
    for i, changed in enumerate(
        (replace(source, xyz=(0.45, 0.07, 0.25)), replace(source, grip=0.12), replace(source, rpy=(0, 0, 0))),
        start=2,
    ):
        memory.latest = PlanUpdate(plan, time.monotonic(), i, source)
        assert not memory.delta_advice(changed)
        assert not memory.delta_advice(source)
    memory.latest = PlanUpdate(plan, time.monotonic() - 3, 5, source)
    assert not memory.delta_advice(source)
    memory.latest = PlanUpdate(RuaPlan("", True, "hazard"), time.monotonic(), 6, source)
    assert not memory.delta_advice(source)
    assert memory.stop_reason == "hazard"


def test_projection_samples_only_the_tool_column(tmp_path):
    class Camera:
        project_front = staticmethod(world_to_pixel)

    pose = {"eef_pose": {"position": START}, "target_pos": "hidden"}
    frame = RuaFrameBundle(b"x", b"y", proprio=pose)
    tool = ToolState.from_pose(pose)
    rt = RuaRuntime(Camera(), object(), history=RuaHistoryStore(tmp_path))
    text = rt._delta_observation(frame, tool)
    assert "hidden" not in text
    for z in (0, 0.05, 0.10):
        u, v = world_to_pixel((*START[:2], z))
        assert f"({u:.0f},{v:.0f})" in text
    assert "current tool XY" not in rt._format_observation(frame)
    rt.sim = object()
    assert rt._delta_observation(frame, tool) == rt._format_observation(frame)
