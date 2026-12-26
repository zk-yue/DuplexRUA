"""Open the UR5 workcell or check its Home pose and front RGB camera."""

import argparse
import json
import os
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def verify(env, policy):
    import torch

    from isaac.workcell.geometry import CAMERA_SIZE, HOME_TCP, PAD_Y

    objects = env.scene.stage.GetPrimAtPath(f"{env.scene.env_prim_paths[0]}/Objects")
    if not objects or objects.GetAllChildren():
        raise RuntimeError("Expected an empty Objects group")
    checks = {"state": (1, 14), "table_rgb": (1, CAMERA_SIZE[1], CAMERA_SIZE[0], 3)}
    if policy.keys() != checks.keys():
        raise RuntimeError(f"Unexpected policy inputs: {list(policy)}")
    for name, value in policy.items():
        if tuple(value.shape) != checks[name] or not torch.isfinite(value).all().item():
            raise RuntimeError(
                f"Invalid {name} {tuple(value.shape)}, expected {checks[name]} and finite values"
            )
    rgb = policy["table_rgb"]
    if not rgb.is_floating_point() or rgb.min().item() < 0 or rgb.max().item() > 1:
        raise RuntimeError("Expected a floating-point RGB image in [0, 1]")
    gap = torch.dist(*env.surfaces).item()
    tcp = env.tcp
    if abs(gap - 2 * PAD_Y) > 0.001 or torch.dist(tcp, tcp.new_tensor(HOME_TCP)).item() > 0.002:
        raise RuntimeError(f"Unexpected Home geometry {tcp}, {gap}")
    return dict(
        tcp_m=tcp.tolist(),
        gap_m=gap,
        shapes=checks,
        physics_hz=1 / env.physics_dt,
        control_hz=1 / env.step_dt,
        policy_inputs=list(policy),
        objects=len(objects.GetAllChildren()),
    )


def save_views(env, output, report):
    import cv2
    import numpy as np
    import torch

    from isaac.workcell.geometry import AIM, EYE, FULL_AIM, FULL_EYE

    output.mkdir(parents=True, exist_ok=False)
    cam = env.scene.sensors["overview"]
    # Reuse the inspection camera for the wider view, leaving the D435 fixed.
    for name, pose in (("Isaac-Full", (FULL_EYE, FULL_AIM)), ("Isaac", (EYE, AIM)), ("D435", None)):
        if pose is not None:
            cam.set_world_poses_from_view(*(torch.tensor([p], device=env.device) for p in pose))
            for _ in range(12):
                env.sim.render()
        camera = cam if pose else env.scene.sensors["table_cam"]
        camera.update(env.physics_dt, force_recompute=True)
        img = camera.data.output["rgb"][0, :, :, :3].cpu().numpy()
        if img.dtype != np.uint8 or np.ptp(img) < 10:
            raise RuntimeError(f"Invalid image from {name}")
        if not cv2.imwrite(str(output / f"{name}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR)):
            raise OSError(output)
    (output / "check.json").write_text(json.dumps(report, indent=2) + "\n")


def main():
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--steps", type=int)
    parser.add_argument(
        "--check-layout", action="store_true", help="Compare live Home with isaac/UR5-Empty.usdc"
    )
    parser.add_argument(
        "--layout",
        type=Path,
        metavar="PATH",
        help="Compare live Home with a rebuilt USD (implies --check-layout)",
    )
    parser.add_argument("--views", type=Path, help="New directory, relative to project root or absolute")
    AppLauncher.add_app_launcher_args(parser)
    parser.set_defaults(rendering_mode="quality")
    args = parser.parse_args()
    if args.steps is not None and args.steps < 1:
        parser.error("--steps must be positive")
    if args.check_layout or args.layout is not None:
        args.layout = (ROOT / (args.layout or "isaac/UR5-Empty.usdc")).resolve()
        if not args.layout.is_file():
            parser.error(
                f"Missing layout: {args.layout}. Run './run.sh build outputs/workcell', "
                "then pass --layout outputs/workcell/UR5-Empty.usdc"
            )
    if args.views is not None:
        args.views = (ROOT / args.views).resolve()
        if args.views.exists():
            parser.error(f"Directory already exists: {args.views}")
    args.enable_cameras = True
    if not args.headless and "/app/captureFrame/path=" not in args.kit_args:
        shots = ROOT / "outputs/kit-screenshots"
        shots.mkdir(parents=True, exist_ok=True)
        sys.argv.extend(["--/app/settings/persistent=false", f"--/persistent/app/captureFrame/path={shots}/"])
    steps = args.steps or (2 if args.headless or args.views or args.layout else None)
    app = AppLauncher(args, renderer="RaytracedLighting").app
    try:
        from isaac.workcell.env import WorkcellEnv, WorkcellEnvCfg

        cfg = WorkcellEnvCfg(seed=0, overview=args.views is not None)
        cfg.sim.device = args.device
        cfg.sim.render.rendering_mode = args.rendering_mode
        env = WorkcellEnv(cfg)
        try:
            obs, _ = env.reset(seed=0)
            idle = obs["policy"]["state"].new_zeros((1, 7))
            idle[:, 6] = -1
            count = 0
            while app.is_running() and (steps is None or count < steps):
                obs, *_ = env.step(idle)
                count += 1
            if steps is not None:
                if count != steps:
                    raise RuntimeError(f"Preview stopped after {count}/{steps} control steps")
                report = verify(env, obs["policy"])
                report["idle_steps"] = count
                if args.layout:
                    from isaac.check_layout import check_layout

                    report["layout"] = check_layout(env, args.layout)
                if args.views:
                    save_views(env, args.views, report)
                print("WORKCELL OK", json.dumps(report), flush=True)
        finally:
            env.close()
    except Exception:
        traceback.print_exc()
        os._exit(1)  # Kit's fast shutdown may otherwise swallow the exception.
    else:
        app.close()


if __name__ == "__main__":
    main()
