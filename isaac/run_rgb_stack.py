"""Run, inspect, or demonstrate the language-conditioned RGB cube stacking task."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

from isaaclab.app import AppLauncher

ROOT = Path(__file__).resolve().parents[1]


def _verify_stack_reset(env):
    """Check the calibrated startup pose and timing before the first task action."""
    import numpy as np

    from isaac.check_layout import check_robot_dynamics
    from isaac.tasks.rgb_stack_spec import TASK_HOME_TCP
    from isaac.workcell.geometry import PAD_Y

    np.testing.assert_allclose(env.tcp.tolist(), TASK_HOME_TCP, atol=0.001)
    np.testing.assert_allclose((env.surfaces[0] - env.surfaces[1]).norm().item(), 2 * PAD_Y, atol=0.001)
    np.testing.assert_allclose([env.physics_dt, env.step_dt], [1 / 120, 1 / 30])
    if not env.sim.get_physics_context().is_ccd_enabled():
        raise RuntimeError("Continuous collision detection is disabled for the PhysX scene")
    for cube in env.cubes.values():
        prim = env.scene.stage.GetPrimAtPath(cube.cfg.prim_path)
        if not prim.GetAttribute("physxRigidBody:enableCCD").Get():
            raise RuntimeError(f"Continuous collision detection is disabled for {cube.cfg.prim_path}")
        if prim.GetAttribute("physxRigidBody:disableGravity").Get():
            raise RuntimeError(f"Gravity is disabled for {cube.cfg.prim_path}")
        np.testing.assert_allclose(
            cube.root_physx_view.get_masses().item(), env.cfg.cube_mass_density * env.cfg.cube_size**3
        )
    return check_robot_dynamics(env)


def _verify_task_obs(env, policy):
    import torch

    from isaac.tasks.rgb_stack_spec import CUBE_COLORS, TASK_CAMERA_SIZE

    objects = env.scene.stage.GetPrimAtPath(f"{env.scene.env_prim_paths[0]}/Objects")
    children = {p.GetName() for p in objects.GetAllChildren()} if objects else set()
    expected_children = {f"{c}_cube" for c in CUBE_COLORS}
    if children != expected_children:
        raise RuntimeError(f"Expected cube prims {expected_children}, found {children}")

    checks = {
        "state": (1, 14),
        "table_rgb": (1, TASK_CAMERA_SIZE[1], TASK_CAMERA_SIZE[0], 3),
        "wrist_rgb": (1, TASK_CAMERA_SIZE[1], TASK_CAMERA_SIZE[0], 3),
        "goal_order": (1, 3, 3),
    }
    if set(policy) != set(checks):
        raise RuntimeError(f"Unexpected policy keys: {sorted(policy)}, expected {sorted(checks)}")

    for name, value in policy.items():
        if tuple(value.shape) != checks[name] or not torch.isfinite(value).all().item():
            raise RuntimeError(
                f"Invalid {name} {tuple(value.shape)}, expected {checks[name]} and finite values"
            )

    return dict(
        instruction=env.instruction,
        target_order=list(env.target_order),
        realtime=env.cfg.realtime,
        tcp_m=env.tcp.tolist(),
        gap_m=float(torch.dist(*env.surfaces).item()),
        shapes={k: list(v) for k, v in checks.items()},
        physics_hz=1.0 / env.physics_dt,
        control_hz=1.0 / env.step_dt,
        objects=sorted(children),
        task=env.extras.get("task", {}),
    )


def _save_views(env, output: Path, prefix: str = ""):
    import cv2
    import numpy as np
    import torch

    from isaac.workcell.geometry import AIM, EYE, FULL_AIM, FULL_EYE

    output.mkdir(parents=True, exist_ok=True)
    views: list[tuple[str, object, object]] = [
        ("D435", env.scene.sensors["table_cam"], None),
        ("Wrist", env.scene.sensors["wrist_cam"], None),
    ]
    if "overview" in env.scene.sensors:
        cam = env.scene.sensors["overview"]
        views = [("Isaac-Full", cam, (FULL_EYE, FULL_AIM)), ("Isaac", cam, (EYE, AIM)), *views]
    for name, camera, pose in views:
        if pose is not None:
            camera.set_world_poses_from_view(*(torch.tensor([p], device=env.device) for p in pose))
            for _ in range(12):
                env.sim.render()
        camera.update(env.physics_dt, force_recompute=True)
        img = camera.data.output["rgb"][0, :, :, :3].cpu().numpy()
        if img.dtype != np.uint8 or np.ptp(img) < 10:
            raise RuntimeError(f"Invalid image from {name}")
        filename = f"{name}-{prefix}.png" if prefix else f"{name}.png"
        if not cv2.imwrite(str(output / filename), cv2.cvtColor(img, cv2.COLOR_RGB2BGR)):
            raise OSError(output)


def _cube_yaw_mod_90(quat_wxyz) -> float:
    from scipy.spatial.transform import Rotation

    q = quat_wxyz
    yaw = float(Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_euler("xyz")[2])
    # Wrap to [-pi/4, pi/4] because cubes are 90-degree symmetric around Z.
    return ((yaw + math.pi / 4.0) % (math.pi / 2.0)) - math.pi / 4.0


def _yaw_adjusted_quat(base_quat_wxyz, yaw_rad: float):
    from isaaclab.utils.math import quat_mul

    half = yaw_rad / 2.0
    q_yaw = base_quat_wxyz.new_tensor([math.cos(half), 0.0, 0.0, math.sin(half)])
    return quat_mul(q_yaw[None], base_quat_wxyz[None])[0]


def _run_scripted_stack_demo(env, app, recorder=None):
    """Execute a closed-loop relative Cartesian pick-and-stack rollout via env.step()."""
    import torch
    from isaaclab.utils.math import compute_pose_error

    from isaac.workcell.geometry import POSITION_STEP_M, ROTATION_STEP_RAD

    home_q = env.wrist_q.clone()
    cube_size = env.cfg.cube_size
    bottom, middle, top = env.target_order
    step_count = 0
    last_obs = None
    if recorder is not None:
        recorder.capture(env, 0)
    t_start = time.perf_counter()

    def move_to(
        target_pos_xyz,
        target_yaw: float,
        grip_cmd: float,
        max_steps: int = 160,
        pos_tol: float = 0.003,
    ):
        nonlocal step_count, last_obs
        target_pos = env.tcp.new_tensor(target_pos_xyz)[None]
        target_q = _yaw_adjusted_quat(home_q, target_yaw)[None]
        pos_err, rot_err = compute_pose_error(env.tcp[None], env.wrist_q[None], target_pos, target_q)
        in_tolerance = pos_err.norm().item() < pos_tol and rot_err.norm().item() < 0.04
        for _ in range(max_steps):
            if not app.is_running():
                raise RuntimeError("Simulation stopped during a stacking move")
            action = torch.zeros((1, 7), device=env.device)
            action[:, :3] = (pos_err / POSITION_STEP_M).clamp(-1.0, 1.0)
            action[:, 3:6] = (rot_err / ROTATION_STEP_RAD).clamp(-1.0, 1.0)
            action[:, 6] = grip_cmd
            last_obs, *_ = env.step(action)
            step_count += 1
            if recorder is not None:
                recorder.capture(env, step_count)
            # Require a full control tick in tolerance before changing the gripper.
            pos_err, rot_err = compute_pose_error(env.tcp[None], env.wrist_q[None], target_pos, target_q)
            was_in_tolerance = in_tolerance
            in_tolerance = pos_err.norm().item() < pos_tol and rot_err.norm().item() < 0.04
            if was_in_tolerance and in_tolerance:
                return
        raise RuntimeError(
            f"[RGB-STACK] move_to timeout at step={step_count}: target={target_pos_xyz} "
            f"tcp={env.tcp.tolist()} pos_err={pos_err.norm().item():.4f} "
            f"rot_err={rot_err.norm().item():.4f}"
        )

    def set_gripper(
        target_grip: float,
        steps: int = 16,
        start_grip: float | None = None,
        hold_pose: tuple[tuple[float, float, float], float] | None = None,
    ):
        nonlocal step_count, last_obs
        if hold_pose is not None:
            hold_pos = env.tcp.new_tensor(hold_pose[0])[None]
            hold_q = _yaw_adjusted_quat(home_q, hold_pose[1])[None]
        else:
            hold_pos = env.tcp.detach().clone()[None]
            hold_q = env.wrist_q.detach().clone()[None]
        for i in range(steps):
            if not app.is_running():
                raise RuntimeError("Simulation stopped during a gripper move")
            alpha = (i + 1) / steps
            g = target_grip if start_grip is None else start_grip + alpha * (target_grip - start_grip)
            pos_err, rot_err = compute_pose_error(env.tcp[None], env.wrist_q[None], hold_pos, hold_q)
            action = torch.zeros((1, 7), device=env.device)
            action[:, :3] = (pos_err / POSITION_STEP_M).clamp(-1.0, 1.0)
            action[:, 3:6] = (rot_err / ROTATION_STEP_RAD).clamp(-1.0, 1.0)
            action[:, 6] = g
            last_obs, *_ = env.step(action)
            step_count += 1
            if recorder is not None:
                recorder.capture(env, step_count)

    def pick_and_place(pick_color: str, base_color: str, lift_z: float):
        p_pos, p_quat = env.get_cube_poses()[pick_color]
        p_yaw = _cube_yaw_mod_90(p_quat)

        grasp_cmd = 0.12
        # Keep +10 mm above cube center so the 4-bar Robotiq fingertips never
        # touch the tabletop as they swing slightly downward during closing.
        grasp_z = float(p_pos[2]) + 0.010
        pre_grasp_z = max(lift_z, grasp_z + 0.08)
        grasp_xy = (float(p_pos[0]), float(p_pos[1]), grasp_z)

        move_to((float(p_pos[0]), float(p_pos[1]), pre_grasp_z), p_yaw, grip_cmd=-1.0, max_steps=160)
        move_to(grasp_xy, p_yaw, grip_cmd=-1.0, max_steps=100, pos_tol=0.0025)
        # Close smoothly onto the 45 mm cube while holding the target grasp pose.
        set_gripper(grasp_cmd, steps=16, start_grip=-1.0, hold_pose=(grasp_xy, p_yaw))
        set_gripper(grasp_cmd, steps=6, hold_pose=(grasp_xy, p_yaw))

        # Lift straight up while holding.
        move_to((float(p_pos[0]), float(p_pos[1]), lift_z), p_yaw, grip_cmd=grasp_cmd, max_steps=100)

        # Measure live vertical offset between TCP and held cube for gentle placement.
        held_pos = env.get_cube_poses()[pick_color][0]
        tcp_to_cube_z = float(env.tcp[2].item()) - float(held_pos[2])
        b_pos, b_quat = env.get_cube_poses()[base_color]
        b_yaw = _cube_yaw_mod_90(b_quat)
        place_z = float(b_pos[2]) + cube_size + tcp_to_cube_z + 0.002
        above_place_z = max(lift_z, place_z + 0.065)
        place_xyz = (float(b_pos[0]), float(b_pos[1]), place_z)

        move_to((float(b_pos[0]), float(b_pos[1]), above_place_z), b_yaw, grip_cmd=grasp_cmd, max_steps=160)
        move_to(place_xyz, b_yaw, grip_cmd=grasp_cmd, max_steps=100, pos_tol=0.0025)

        # Open smoothly while holding pose, then retreat straight up.
        set_gripper(-1.0, steps=14, start_grip=grasp_cmd, hold_pose=(place_xyz, b_yaw))
        move_to((float(b_pos[0]), float(b_pos[1]), above_place_z + 0.03), b_yaw, grip_cmd=-1.0, max_steps=80)
        print(
            f"[RGB-STACK] Placed {pick_color} on {base_color} (step={step_count}, "
            f"stage1={env.extras['task']['stage1_stacked']}, "
            f"stage2={env.extras['task']['stage2_stacked']})",
            flush=True,
        )

    pick_and_place(middle, bottom, lift_z=0.145)
    pick_and_place(top, middle, lift_z=0.195)

    # Retreat clearly away from the stacked tower and hold to verify stability.
    top_pos = env.get_cube_poses()[top][0]
    move_to((float(top_pos[0]), float(top_pos[1]), 0.25), 0.0, grip_cmd=-1.0, max_steps=40)
    set_gripper(-1.0, steps=env.cfg.success_hold_steps + 6)
    wall_s = time.perf_counter() - t_start
    return last_obs, step_count, wall_s


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--instruction", type=str, help="Natural language stacking instruction (zh or en)")
    parser.add_argument("--order", type=str, help="Comma-separated bottom-to-top order, e.g. red,green,blue")
    parser.add_argument(
        "--lang", choices=("zh", "en"), default="zh", help="Language for generated instructions"
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed for cube poses and order")
    parser.add_argument(
        "--no-randomize", action="store_true", help="Use deterministic initial cube positions"
    )
    parser.add_argument("--steps", type=int, help="Number of idle control steps to run")
    parser.add_argument(
        "--demo", action="store_true", help="Run a scripted pick-and-stack verification rollout"
    )
    parser.add_argument("--views", type=Path, help="New directory for saved RGB renders and check.json")
    parser.add_argument(
        "--video", type=Path, help="Output video path (.mp4 or .webm) for dual-camera demo recording"
    )
    parser.add_argument(
        "--overview",
        action="store_true",
        help="Also enable third-person overview camera (front D435 + wrist are always enabled)",
    )
    parser.add_argument(
        "--realtime",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Pace simulation to 1:1 wall-clock real time (30 Hz target)",
    )
    AppLauncher.add_app_launcher_args(parser)
    parser.set_defaults(rendering_mode="quality")
    args = parser.parse_args()

    if args.steps is not None and args.steps < 1:
        parser.error("--steps must be positive")
    if args.instruction and args.order:
        parser.error("Specify at most one of --instruction and --order")
    if args.views is not None:
        args.views = (ROOT / args.views).resolve()
        if args.views.exists():
            parser.error(f"Directory already exists: {args.views}")

    target_order = None
    if args.order is not None:
        from isaac.tasks.rgb_stack_spec import validate_order

        target_order = validate_order([c.strip() for c in args.order.split(",")])

    args.enable_cameras = True
    if not args.headless and "/app/captureFrame/path=" not in args.kit_args:
        shots = ROOT / "outputs/kit-screenshots"
        shots.mkdir(parents=True, exist_ok=True)
        sys.argv.extend(["--/app/settings/persistent=false", f"--/persistent/app/captureFrame/path={shots}/"])

    steps = args.steps or (2 if (args.headless or args.views) and not args.demo else None)
    # Exclude custom --video path from AppLauncher so headless mode does not spin up
    # an unused third default viewport (we record directly from table_cam + wrist_cam).
    launcher_cfg = {k: v for k, v in vars(args).items() if k != "video"}
    app = AppLauncher(launcher_cfg, renderer="RaytracedLighting").app
    try:
        from isaac.tasks.rgb_stack import RgbStackCfg, create_rgb_stack_env
        from isaac.tasks.video_recorder import AsyncDualViewRecorder

        cfg = RgbStackCfg(
            seed=args.seed,
            overview=args.overview or args.views is not None,
            realtime=args.realtime,
            randomize_cubes=not args.no_randomize,
            randomize_order=(args.instruction is None and target_order is None),
            target_order=target_order,
            instruction=args.instruction,
            language=args.lang,
        )
        cfg.sim.device = args.device
        cfg.sim.render.rendering_mode = args.rendering_mode
        env = create_rgb_stack_env(cfg)
        try:
            obs, _ = env.reset(seed=args.seed)
            dynamics = _verify_stack_reset(env) if args.demo or steps is not None else None
            print(f"[RGB-STACK] Instruction: {env.instruction}", flush=True)
            print(f"[RGB-STACK] Target order (bottom -> top): {env.target_order}", flush=True)

            if args.demo:
                if args.views:
                    _save_views(env, args.views, prefix="init")
                recorder = (
                    AsyncDualViewRecorder((ROOT / args.video).resolve(), fps=1.0 / env.step_dt)
                    if args.video
                    else None
                )
                video_drain_s = 0.0
                try:
                    obs, count, wall_s = _run_scripted_stack_demo(env, app, recorder=recorder)
                finally:
                    if recorder is not None:
                        t_drain = time.perf_counter()
                        recorder.close()
                        video_drain_s = time.perf_counter() - t_drain
                sim_s = count * env.step_dt
                report = _verify_task_obs(env, obs["policy"])
                report["dynamics"] = dynamics
                report["demo_steps"] = count
                report["sim_time_s"] = round(sim_s, 3)
                report["wall_time_s"] = round(wall_s, 3)
                report["ms_per_step"] = round(wall_s / max(1, count) * 1000.0, 2)
                report["realtime_factor"] = round(sim_s / max(1e-6, wall_s), 2)
                if recorder is not None:
                    report["video_path"] = str(recorder.path)
                    report["video_frames"] = recorder.written_frames
                    report["video_drain_s"] = round(video_drain_s, 3)
                if args.views:
                    _save_views(env, args.views)
                    (args.views / "check.json").write_text(
                        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
                    )
                if not report["task"].get("task_completed", False):
                    raise RuntimeError(f"Demo did not complete stacking task: {json.dumps(report['task'])}")
                print("RGB_STACK DEMO OK", json.dumps(report, ensure_ascii=False), flush=True)
            else:
                idle = obs["policy"]["state"].new_zeros((1, 7))
                idle[:, 6] = -1.0
                count = 0
                while app.is_running() and (steps is None or count < steps):
                    obs, *_ = env.step(idle)
                    count += 1
                if steps is not None:
                    if count != steps:
                        raise RuntimeError(f"Stopped after {count}/{steps} control steps")
                    report = _verify_task_obs(env, obs["policy"])
                    report["dynamics"] = dynamics
                    report["idle_steps"] = count
                    if args.views:
                        _save_views(env, args.views)
                        (args.views / "check.json").write_text(
                            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
                        )
                    print("RGB_STACK OK", json.dumps(report, ensure_ascii=False), flush=True)
        finally:
            env.close()
    except Exception:
        traceback.print_exc()
        os._exit(1)
    else:
        app.close()


if __name__ == "__main__":
    main()
