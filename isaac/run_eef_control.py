"""Launch the UR5 RGB stacking task with an EEF-pose HTTP API and interactive Web UI."""

from __future__ import annotations

import argparse
import os
import signal
import sys
import traceback
from pathlib import Path

from isaaclab.app import AppLauncher

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--host", default="127.0.0.1", help="HTTP server bind host (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="HTTP server bind port (default 8765)")
    parser.add_argument("--instruction", type=str, help="Natural language stacking instruction (zh or en)")
    parser.add_argument("--order", type=str, help="Comma-separated bottom-to-top order, e.g. red,green,blue")
    parser.add_argument(
        "--lang", choices=("zh", "en"), default="zh", help="Language for generated instructions"
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed for cube poses and order")
    parser.add_argument(
        "--no-randomize", action="store_true", help="Use deterministic initial cube positions"
    )
    parser.add_argument(
        "--overview",
        action="store_true",
        help="Also enable optional third-person overview camera (front D435 + wrist are always enabled)",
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

    if args.instruction and args.order:
        parser.error("Specify at most one of --instruction and --order")

    target_order = None
    if args.order is not None:
        from isaac.tasks.rgb_stack_spec import validate_order

        target_order = validate_order([c.strip() for c in args.order.split(",")])

    args.enable_cameras = True
    if not args.headless and "/app/captureFrame/path=" not in args.kit_args:
        shots = ROOT / "outputs/kit-screenshots"
        shots.mkdir(parents=True, exist_ok=True)
        sys.argv.extend(["--/app/settings/persistent=false", f"--/persistent/app/captureFrame/path={shots}/"])

    app = AppLauncher(args, renderer="RaytracedLighting").app
    stop_requested = False

    def _handle_sig(_signum, _frame):
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    try:
        from isaac.control.eef_controller import EefPoseController
        from isaac.control.server import EefControlServer
        from isaac.tasks.rgb_stack import RgbStackCfg, create_rgb_stack_env

        cfg = RgbStackCfg(
            seed=args.seed,
            episode_timeout_enabled=False,  # Keep the scene between commands until /api/reset.
            overview=args.overview,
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
        server_holder: list[EefControlServer] = []

        def _on_progress(_ctrl):
            if server_holder:
                server_holder[0].refresh_cache(blocking=False)

        controller = EefPoseController(env, on_progress=_on_progress, progress_interval=4)
        server = EefControlServer(controller, host=args.host, port=args.port)
        server_holder.append(server)

        try:
            controller.reset_scene(seed=args.seed)
            server.start()
            url = f"http://{args.host}:{server.bound_port}"
            mode_desc = f"PhysX (realtime={'on' if args.realtime else 'off'})"
            print(f"[EEF-CONTROL] READY {url} | mode={mode_desc}", flush=True)
            print(f"[EEF-CONTROL] Instruction: {env.instruction}", flush=True)
            print(f"[EEF-CONTROL] Target order: {env.target_order}", flush=True)
            print(
                f"[EEF-CONTROL] Endpoints: GET {url}/api/state | POST {url}/api/move_eef_pose | "
                f"POST {url}/api/set_gripper | POST {url}/api/go_home | POST {url}/api/reset",
                flush=True,
            )
            while app.is_running() and not stop_requested:
                handled = server.process_one_pending(timeout=0.03)
                if not handled and not args.headless:
                    # Keep the GUI responsive without stepping physics outside env.step().
                    env.sim.render()
        finally:
            server.stop()
            env.close()
    except Exception:
        traceback.print_exc()
        os._exit(1)
    else:
        app.close()


if __name__ == "__main__":
    main()
