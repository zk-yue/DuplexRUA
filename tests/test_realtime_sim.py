"""CPU checks of the real RUA servo state machine without launching Kit or PhysX."""

import math
import sys
import threading
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from isaac.tasks.conveyor_pick_spec import CONVEYOR_LENGTH_Y
from isaac.tasks.rgb_stack_spec import CUBE_SIZE, TASK_HOME_TCP
from isaac.workcell.geometry import POSITION_STEP_M, ROTATION_STEP_RAD

torch = pytest.importorskip("torch")
pytest.importorskip("isaaclab")


class _ServoEnv:
    """Ideal inner position loop, optionally blocked in rotation."""

    device = "cpu"
    cfg = SimpleNamespace(realtime=True, cube_size=CUBE_SIZE)
    step_dt = 1 / 30
    block_rotation = False

    def reset(self, **_kwargs):
        self.tcp = torch.tensor(TASK_HOME_TCP)
        self.wrist_q = torch.tensor([1.0, 0.0, 0.0, 0.0])
        self.surfaces = torch.tensor([[0, 0, 0], [0, 0.085, 0]])
        camera = SimpleNamespace(
            data=SimpleNamespace(
                output={"rgb": torch.zeros((1, 48, 64, 3), dtype=torch.uint8)},
                pos_w=torch.tensor([[0.45, 0.01, 0.45]]),
                quat_w_ros=torch.tensor([[0.0, 1.0, 0.0, 0.0]]),
            )
        )
        self.scene = SimpleNamespace(sensors={"table_cam": camera, "wrist_cam": camera})
        return {}, {}

    def step(self, action):
        from isaaclab.utils.math import apply_delta_pose

        self.action = action[0].clone()
        delta = torch.cat((action[:, :3] * POSITION_STEP_M, action[:, 3:6] * ROTATION_STEP_RAD), dim=1)
        pos, quat = apply_delta_pose(self.tcp[None], self.wrist_q[None], delta)
        self.tcp = pos[0]
        if not self.block_rotation:
            self.wrist_q = quat[0]
        return {}, None, None, None, {}

    def get_cube_poses(self):
        return {}


class _ConveyorEnv(_ServoEnv):
    """Auto-start belt with a mutable scene, freshly randomized each ordinary reset."""

    belt_speed = 0.03
    layouts = 0

    def __init__(self):
        self.physics_resets = 0
        self.sim = SimpleNamespace(reset=self._reset_physics)

    def _reset_physics(self, *, soft):
        assert not soft
        self.physics_resets += 1
        # Like Kit, discard the live poses. The adapter must restore the
        # opening layout after this call, before the first control tick.
        self.pos[:] = 0
        self.tcp.zero_()

    def reset(self, *, options, **kwargs):
        self.running = options.get("belt_running", True)
        self.belt_speed = options.get("belt_speed", self.belt_speed)
        if "cube_poses" in options:
            self.pos = options["cube_poses"]["green"][0].copy()
        else:
            self.layouts += 1
            self.pos = np.array([0.42, -0.2 + self.layouts / 100, 0.0585])
        self.travel = 0
        return super().reset(**kwargs)

    def get_cube_poses(self):
        return {"green": (self.pos, np.array([1, 0, 0, 0]))}

    def get_conveyor_state(self):
        return {"running": self.running, "speed_mps": self.belt_speed, "loop": True}

    def set_belt_running(self, running):
        self.running = running

    def set_belt_speed(self, speed):
        self.belt_speed = speed

    def step(self, action):
        if self.running:
            self.travel += self.belt_speed * self.step_dt
            self.pos[1] += self.belt_speed * self.step_dt
        return super().step(action)


@pytest.fixture
def driver_type(monkeypatch):
    # Isaac Lab math only needs the Kit logging module at import time.
    if "omni.log" not in sys.modules:
        if "omni" not in sys.modules:
            monkeypatch.setitem(sys.modules, "omni", ModuleType("omni"))
        monkeypatch.setitem(sys.modules, "omni.log", ModuleType("omni.log"))
    from isaac.rua.realtime_sim import RealtimeUr5Sim

    return RealtimeUr5Sim


@pytest.fixture
def sim(driver_type, request):
    driver = driver_type(getattr(request, "param", _ServoEnv)())
    try:
        driver.initialize_on_main_thread()
        yield driver
    finally:
        driver.stop()


@pytest.mark.parametrize("sim", [_ConveyorEnv], indirect=True)
def test_replay_availability_tracks_speed_even_while_armed_and_stopped(sim):
    for speed, available in [(0, False), (-0.01, True), (0.01, True), (0, False)]:
        change = sim.submit_conveyor_control(running=False, speed=speed)
        sim.step_once_on_main_thread()
        assert not change.result(timeout=0)["running"]
        assert sim.can_replay_observation() is available


def test_tabletop_never_advertises_a_repeatable_pass(sim):
    assert not sim.can_replay_observation()


@pytest.mark.parametrize("sim", [_ConveyorEnv], indirect=True)
@pytest.mark.parametrize("speed", [0.03, -0.17])
def test_conveyor_preview_stops_at_one_traversal_then_rewinds_the_same_layout(sim, speed):
    env = sim.env
    opening = env.pos.copy()
    sim.submit_conveyor_control(speed=speed)
    for _ in range(4):
        sim.step_once_on_main_thread()
    assert env.pos[1] != opening[1]
    preview = sim.submit_conveyor_pass("observe")
    sim.step_once_on_main_thread()
    res = preview.result(timeout=0)
    assert res["sim_time_s"] == pytest.approx(4 * env.step_dt)
    assert res["duration_s"] == pytest.approx(CONVEYOR_LENGTH_Y / abs(speed))
    first = env.pos.copy()
    assert first[1] == pytest.approx(opening[1] + speed * env.step_dt)
    motion = sim.submit_gripper("grasp")
    change = sim.submit_conveyor_control(speed=-speed)
    for _ in range(math.ceil(res["duration_s"] / env.step_dt) - 1):
        assert env.running
        sim.step_once_on_main_thread()
    assert not env.running
    assert CONVEYOR_LENGTH_Y <= abs(env.travel) + 1e-10 < CONVEYOR_LENGTH_Y + abs(speed) * env.step_dt
    assert motion.result(timeout=0)["error"] == "observation_in_progress"
    with pytest.raises(ValueError, match="locked"):
        change.result(timeout=0)
    paused = sim.submit_conveyor_pass("pause")
    for _ in range(5):
        sim.step_once_on_main_thread()
    assert paused.result(timeout=0)["ok"] and not env.running
    assert env.action[:6].abs().max() < 1e-5 and env.action[6].item() == -1
    assert env.physics_resets == 0
    replay = sim.submit_conveyor_pass("execute")
    sim.step_once_on_main_thread()
    assert replay.result(timeout=0)["sim_time_s"] > res["sim_time_s"] + res["duration_s"]
    assert env.running and env.belt_speed == speed and env.layouts == 1
    assert env.physics_resets == 1
    np.testing.assert_allclose(env.pos, first)
    assert sim.get_proprioception()["eef_pose"]["position"] == pytest.approx(TASK_HOME_TCP)


@pytest.mark.parametrize("sim", [_ConveyorEnv], indirect=True)
def test_conveyor_preview_stop_and_reset_invalidate_replay(sim):
    sim.submit_conveyor_pass("observe")
    sim.step_once_on_main_thread()
    sim.preempt_motion("stop")
    sim.step_once_on_main_thread()
    assert not sim.env.running
    replay = sim.submit_conveyor_pass("execute")
    sim.step_once_on_main_thread()
    with pytest.raises(ValueError, match="No completed"):
        replay.result(timeout=0)
    sim.submit_conveyor_pass("observe")
    sim.step_once_on_main_thread()
    reset = sim.submit_reset(belt_speed=-0.1, belt_running=False)
    sim.step_once_on_main_thread()
    assert reset.result(timeout=0)["ok"] and not sim.env.running
    new_y = sim.env.pos[1]
    sim.submit_conveyor_pass("observe")
    sim.step_once_on_main_thread()
    assert sim.env.pos[1] == pytest.approx(new_y - 0.1 * sim.env.step_dt)
    assert sim.env.layouts == 2


@pytest.mark.parametrize("sim", [_ConveyorEnv], indirect=True)
def test_conveyor_preview_rejects_zero_speed_and_does_not_release_a_grasp(sim):
    sim.submit_conveyor_control(speed=0)
    invalid = sim.submit_conveyor_pass("observe")
    sim.step_once_on_main_thread()
    with pytest.raises(ValueError, match="nonzero"):
        invalid.result(timeout=0)
    sim.submit_conveyor_control(speed=0.1)
    sim.submit_gripper("grasp", steps=4)
    for _ in range(10):
        sim.step_once_on_main_thread()
    refused = sim.submit_conveyor_pass("observe")
    sim.step_once_on_main_thread()
    with pytest.raises(ValueError, match="reset"):
        refused.result(timeout=0)
    assert sim.env.action[6].item() == pytest.approx(0.12)


@pytest.mark.parametrize("sim", [_ConveyorEnv], indirect=True)
@pytest.mark.parametrize("drift", ["tcp", "cube", "rotation", "transient"])
def test_conveyor_checks_reset_drift_before_starting_execution(sim, monkeypatch, drift):
    sim.submit_conveyor_control(speed=0.2)
    observe = sim.submit_conveyor_pass("observe")
    sim.step_once_on_main_thread()
    assert observe.result(timeout=0)["ok"]
    while sim.env.running:
        sim.step_once_on_main_thread()
    reset = sim.env.reset
    attempts = []
    start = sim._step_count

    def displaced(**kwargs):
        attempts.append(sim.env.travel)
        reset(**kwargs)
        if drift == "tcp":
            sim.env.tcp[0] += 0.008
        elif drift == "cube" or (drift == "transient" and len(attempts) == 1):
            sim.env.pos[0] += 0.019
        elif drift == "rotation":
            sim.env.wrist_q = torch.tensor([0.0, 1.0, 0.0, 0.0])

    monkeypatch.setattr(sim.env, "reset", displaced)
    replay = sim.submit_conveyor_pass("execute")
    sim.step_once_on_main_thread()
    assert len(attempts) == 2 and attempts[1] == 0
    assert sim.env.physics_resets == 2
    assert sim._step_count == start + 1
    if drift == "transient":
        assert replay.result(timeout=0)["sim_time_s"] == pytest.approx(start * sim.env.step_dt)
        assert sim.env.running and sim.env.travel == pytest.approx(0.2 * sim.env.step_dt)
    else:
        with pytest.raises(ValueError, match="could not be restored"):
            replay.result(timeout=0)
        assert not sim.env.running and sim.env.travel == 0.0


@pytest.mark.parametrize("sim", [_ConveyorEnv], indirect=True)
def test_preemption_during_physics_restart_restores_pose_without_restarting_belt(sim, monkeypatch):
    opening = sim.env.pos.copy()
    sim.submit_conveyor_control(speed=0.2)
    observe = sim.submit_conveyor_pass("observe")
    sim.step_once_on_main_thread()
    assert observe.result(timeout=0)["ok"]
    while sim.env.running:
        sim.step_once_on_main_thread()
    restart = sim.env.sim.reset

    def interrupt(*, soft):
        restart(soft=soft)
        sim.preempt_motion("stop")

    monkeypatch.setattr(sim.env.sim, "reset", interrupt)
    replay = sim.submit_conveyor_pass("execute")
    sim.step_once_on_main_thread()
    assert replay.result(timeout=0)["preempted"]
    assert not sim.env.running and sim.env.travel == 0
    np.testing.assert_allclose(sim.env.pos, opening)
    np.testing.assert_allclose(sim.env.tcp, TASK_HOME_TCP)


@pytest.mark.parametrize("sim", [_ConveyorEnv], indirect=True)
def test_conveyor_preview_discards_in_flight_jpeg_from_previous_scene(sim, monkeypatch):
    from isaac.rua import realtime_sim

    encoding = threading.Event()
    release = threading.Event()
    encode = realtime_sim.encode_rgb_jpeg

    def slow_encode(*args, **kwargs):
        encoding.set()
        assert release.wait(timeout=2)
        return encode(*args, **kwargs)

    monkeypatch.setattr(realtime_sim, "encode_rgb_jpeg", slow_encode)
    seq = sim.get_latest_frames().seq
    sim._schedule_camera_encode(force=True)
    assert encoding.wait(timeout=1)
    preview = sim.submit_conveyor_pass("observe")
    sim.step_once_on_main_thread()
    assert sim.get_latest_frames() is None
    release.set()
    with sim._frame_cond:
        assert sim._frame_cond.wait_for(lambda: sim._cached_bundle is not None, timeout=1)
    frame = sim.get_latest_frames()
    assert frame.seq == seq + 1
    assert frame.sim_time_s > preview.result(timeout=0)["sim_time_s"]


def test_servo_final_allowed_step_counts_and_idle_hold(sim):
    future = sim.submit_move_delta(0.010, 0, 0, dyaw_deg=3, max_steps=1)
    sim.step_once_on_main_thread()
    result = future.result(timeout=0)
    assert result["ok"] and result["reached"]
    assert result["steps_taken"] == 1
    assert result["pos_error_m"] == result["rot_error_rad"] == 0
    sim.step_once_on_main_thread()
    assert sim.env.action[:6].abs().max() < 1e-5


def test_servo_timeout_uses_post_step_pose_on_all_axes(sim):
    future = sim.submit_move_delta(0.1, 0, 0, dyaw_deg=30, max_steps=1, speed_scale=0.5)
    sim.step_once_on_main_thread()
    result = future.result(timeout=0)
    assert not result["ok"] and not result["reached"]
    assert result["error"] == "motion_timeout"
    assert result["pos_error_m"] == pytest.approx(0.1 - 0.5 * POSITION_STEP_M)
    assert result["rot_error_rad"] == pytest.approx(math.radians(30) - 0.5 * ROTATION_STEP_RAD, abs=1e-5)
    sim.step_once_on_main_thread()
    assert sim.env.action[:6].abs().max() < 1e-5


def test_servo_stream_updates_keep_rotation_but_explicit_stop_freezes_all_axes(sim):
    first = sim.submit_move_delta(0.1, 0, 0, dyaw_deg=45, gripper="grasp")
    sim.step_once_on_main_thread()
    next_move = sim.submit_move_delta(0, 0.1, 0)
    sim.step_once_on_main_thread()
    assert first.result(timeout=0)["reason"] == "superseded"
    assert sim.env.action[5] > 0.9
    sim.preempt_motion("stop")
    sim.step_once_on_main_thread()
    stopped = next_move.result(timeout=0)
    assert stopped["preempted"] and stopped["reason"] == "stop" and stopped["steps_taken"] == 1
    assert sim.env.action[:6].abs().max() < 1e-5
    assert sim.env.action[6].item() == pytest.approx(0.12)
    sim.submit_move_delta(0, 0, -0.05)
    sim.step_once_on_main_thread()
    assert sim.env.action[3:6].abs().max() < 1e-5


def test_goal_switch_and_first_new_move_can_share_a_tick(sim):
    old = sim.submit_move_delta(0, 0.1, 0, dpitch_deg=30)
    sim.step_once_on_main_thread()
    pending = sim.submit_gripper("grasp")
    sim.preempt_motion()
    sim.submit_move_delta(-0.05, 0, 0)
    sim.step_once_on_main_thread()
    assert old.result(timeout=0)["reason"] == "goal_switched"
    assert pending.result(timeout=0)["steps_taken"] == 0
    assert sim.env.action[0] < 0
    assert sim.env.action[3:6].abs().max() < 1e-5
    assert sim.env.action[6] == -1


def test_home_opens_in_place_and_requires_orientation_to_finish(sim):
    sim.submit_move_pose(*TASK_HOME_TCP, yaw_deg=20, gripper="grasp")
    for _ in range(6):
        sim.step_once_on_main_thread()
    sim.env.block_rotation = True
    future = sim.submit_go_home()
    for _ in range(12):
        sim.step_once_on_main_thread()
        assert sim.env.action[:6].abs().max() < 1e-5
    assert sim.env.action[6].item() == -1.0
    for _ in range(160):
        sim.step_once_on_main_thread()
    result = future.result(timeout=0)
    assert not result["ok"] and not result["reached"]
    assert result["steps_taken"] == 172
    assert result["pos_error_m"] == 0 and result["rot_error_rad"] > 0.3


def test_invalid_servo_arguments_do_not_replace_pending_command(sim):
    pending = sim.submit_move_pose(*TASK_HOME_TCP, quat_wxyz=[1e100, 0, 0, 0])
    for invalid in (
        {"quat_wxyz": [0, 0, 0, 0]},
        {"quat_wxyz": [1, 2, 3]},
        {"roll_deg": math.nan},
        {"dpitch_deg": math.inf},
        {"speed_scale": math.nan},
        {"pos_tol": -1},
        {"max_steps": math.inf},
    ):
        with pytest.raises(ValueError):
            sim.submit_move_pose(*TASK_HOME_TCP, **invalid)
    sim.step_once_on_main_thread()
    assert pending.result(timeout=0)["reached"]


def test_timing_counts_between_tick_work_and_frames_keep_their_pose(sim, monkeypatch):
    from isaac.rua import realtime_sim

    ticks = iter((10.0, 10.05))
    monkeypatch.setattr(
        realtime_sim, "time", SimpleNamespace(perf_counter=lambda: next(ticks), time=lambda: 0)
    )
    opening = sim.get_latest_frames()
    sim.submit_move_delta(0, -0.1, 0)
    sim.step_once_on_main_thread()
    sim.step_once_on_main_thread()
    current = sim.get_proprioception()
    assert current["timing"]["avg_step_ms"] == 50.0
    assert current["timing"]["realtime_factor"] == 0.67
    assert opening.proprio["timing"]["step_count"] == 0
    assert opening.proprio["eef_pose"]["position"][1] == 0
    assert current["eef_pose"]["position"][1] < 0


def test_both_camera_markers_use_world_xy_across_scenes_and_gripper_states(sim, monkeypatch):
    from isaac.rua import realtime_sim
    from isaac.rua.camera_calib import world_to_pixel, wrist_shadow_pixel

    front, wrist = [], []

    def capture_front(frame, *, last_target_uv, tcp_shadow_uv):
        front.append(tcp_shadow_uv)
        return frame

    def capture_wrist(frame, *, tcp_shadow_uv):
        wrist.append(tcp_shadow_uv)
        return frame

    monkeypatch.setattr(realtime_sim, "annotate_d435_for_vlm", capture_front)
    monkeypatch.setattr(realtime_sim, "annotate_wrist_for_vlm", capture_wrist)
    camera = sim.env.scene.sensors["wrist_cam"].data
    expected_front = world_to_pixel((*TASK_HOME_TCP[:2], 0.0))
    expected_wrist = wrist_shadow_pixel(TASK_HOME_TCP, camera.pos_w[0], camera.quat_w_ros[0], plane_z=0.0)
    assert expected_wrist is not None

    for conveyor, gap in ((False, 0.085), (True, 0.085), (True, 0.045)):
        if conveyor:
            sim.env.get_conveyor_state = lambda: {}
            sim.env.belt_cube_top_z = 0.081
        sim.env.surfaces[1, 1] = gap
        seq = sim.get_latest_frames().seq
        sim.submit_move_pose(*TASK_HOME_TCP)
        sim.step_once_on_main_thread()
        with sim._frame_cond:
            assert sim._frame_cond.wait_for(lambda seq=seq: sim._cached_bundle.seq > seq, timeout=1.0)
        assert front[-1] == pytest.approx(expected_front)
        assert wrist[-1] == pytest.approx(expected_wrist)


def test_conveyor_floor_still_limits_low_motion_targets(sim):
    from isaac.tasks.conveyor_pick_spec import CONVEYOR_CENTER_X, CONVEYOR_MIN_TCP_Z

    sim.env.get_conveyor_state = lambda: {}
    motion = sim.submit_move_pose(CONVEYOR_CENTER_X, 0, 0.02)
    for _ in range(100):
        sim.step_once_on_main_thread()
        if motion.done():
            break
    assert motion.result(timeout=0)["reached"]
    assert sim.env.tcp[2].item() == pytest.approx(CONVEYOR_MIN_TCP_Z, abs=0.004)


def test_wrist_annotation_uses_live_optical_pose(sim, monkeypatch):
    from isaac.rua import realtime_sim

    markers = []

    def capture_marker(frame, *, tcp_shadow_uv):
        markers.append(tcp_shadow_uv)
        return frame

    monkeypatch.setattr(realtime_sim, "annotate_wrist_for_vlm", capture_marker)
    sim.env.scene.sensors["wrist_cam"].data.pos_w[0, 0] += 0.02
    sim.submit_move_pose(*TASK_HOME_TCP)
    sim.step_once_on_main_thread()
    with sim._frame_cond:
        assert sim._frame_cond.wait_for(lambda: sim._cached_bundle.seq >= 2, timeout=1.0)
    u, v = markers[-1]
    assert u < 320 and v > 240


def test_eef_same_pose_grip_and_tilted_cartesian_jog(sim, monkeypatch):
    from isaac.control.eef_controller import EefPoseController

    controller = EefPoseController(sim.env)
    monkeypatch.setattr(controller, "get_state", lambda: {})
    controller.reset_scene()
    result = controller.move_eef_pose(*TASK_HOME_TCP, gripper="grasp")
    assert result["steps_taken"] > 0 and result["reached"]
    assert sim.env.action[6].item() == pytest.approx(0.12)
    sim.env.wrist_q = torch.tensor([math.cos(0.2), math.sin(0.2), 0.0, 0.0])
    tilted = sim.env.wrist_q.clone()
    result = controller.move_eef_delta(dx=0.012)
    assert result["reached"]
    torch.testing.assert_close(sim.env.wrist_q, tilted)
    for invalid in ({"yaw_deg": math.nan}, {"quat_wxyz": [1, 0, math.inf, 0]}, {"pos_tol": 0}):
        with pytest.raises(ValueError):
            controller.move_eef_pose(*TASK_HOME_TCP, **invalid)


def test_invalid_actions_cannot_overwrite_cartesian_targets(sim):
    from isaac.workcell.cartesian import CartesianControl

    env = sim.env
    CartesianControl._pre_physics_step(env, torch.zeros(1, 7))
    targets = (env.goal_pos, env.goal_q, env.grip_target)
    for action in (torch.zeros(1, 6), torch.full((1, 7), math.nan), torch.full((1, 7), math.inf)):
        with pytest.raises(ValueError, match="Cartesian action"):
            CartesianControl._pre_physics_step(env, action)
        assert env.goal_pos is targets[0] and env.goal_q is targets[1] and env.grip_target is targets[2]


def test_ik_clips_angle_targets_to_physical_limits(sim):
    from isaac.workcell.cartesian import CartesianControl

    env = sim.env
    env.arm = [0, 1, 2, 3, 4, 5]
    env.wrist = 1
    env.gripper = [6]
    env._ik_damping = 0.001 * torch.eye(6)
    body_state = torch.zeros(1, 2, 13)
    body_state[0, 1, :3] = env.tcp
    data = SimpleNamespace(
        joint_pos=torch.tensor([[0.999, -0.999, 0.0, 0.0, 0.0, 0.0, 0.0]]),
        joint_pos_limits=torch.tensor([[[-1.0, 1.0]] * 7]),
        body_state_w=body_state,
    )
    targets = {}
    env.robot = SimpleNamespace(
        data=data,
        root_physx_view=SimpleNamespace(get_jacobians=lambda: torch.eye(6, 7)[None, None]),
        set_joint_position_target=lambda values, joint_ids: targets.update({joint_ids[0]: values}),
    )
    CartesianControl._pre_physics_step(env, torch.tensor([[1.0, -1.0, 1.0, 0, 0, 0, 1]]))
    CartesianControl._apply_action(env)
    assert targets[0][0, :2].tolist() == [1.0, -1.0]
    assert targets[0][0, 2].item() == pytest.approx(POSITION_STEP_M / 1.001)
    assert targets[6].item() == pytest.approx(0.8)
