"""CPU checks of the real RUA servo state machine without launching Kit or PhysX."""

import math
import sys
from types import ModuleType, SimpleNamespace

import pytest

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


@pytest.fixture
def sim(monkeypatch):
    # Isaac Lab math only needs the Kit logging module at import time.
    if "omni.log" not in sys.modules:
        if "omni" not in sys.modules:
            monkeypatch.setitem(sys.modules, "omni", ModuleType("omni"))
        monkeypatch.setitem(sys.modules, "omni.log", ModuleType("omni.log"))
    from isaac.rua.realtime_sim import RealtimeUr5Sim

    driver = RealtimeUr5Sim(_ServoEnv())
    try:
        driver.initialize_on_main_thread()
        yield driver
    finally:
        driver.stop()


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
