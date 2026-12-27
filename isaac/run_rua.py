"""Launch DuplexRUA, a real-time full-duplex inference framework for Robot-Use Agents."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import signal
import sys
import threading
import traceback
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _positive_seconds(value: str) -> float:
    seconds = float(value)
    if not math.isfinite(seconds) or seconds <= 0:
        raise argparse.ArgumentTypeError("expected a finite positive number of seconds")
    return seconds


_planner_interval = _positive_seconds


def _add_understanding_args(parser: argparse.ArgumentParser) -> None:
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--task-understanding",
        action="store_true",
        help="Enable initial visual analysis. Auto selects the observation method for each goal.",
    )
    modes.add_argument(
        "--understanding-control-wait",
        type=_positive_seconds,
        default=0.0,
        metavar="SECONDS",
        help="Wait before execution without sending a summary request (experiment control)",
    )
    parser.add_argument(
        "--understanding-mode",
        choices=("auto", "replay", "brief"),
        help="Enable initial analysis. Auto uses replay when a full repeatable pass is available, "
        "otherwise a brief clip. A timeout selects brief in auto mode.",
    )
    parser.add_argument(
        "--understanding-provider",
        choices=("codex", "deepseek"),
        help="Independent analysis provider (default Codex, or action provider for bounded observations)",
    )
    parser.add_argument(
        "--understanding-model",
        default="",
        help="Analysis model (default gpt-6.3-astra, or action model for bounded observations)",
    )
    parser.add_argument(
        "--understanding-timeout",
        type=_positive_seconds,
        metavar="SECONDS",
        help="Opt into a bounded wait for a brief clip (default: wait for the summary)",
    )
    parser.add_argument(
        "--understanding-effort",
        default="",
        help="Analysis effort (default high, or DeepSeek none / Codex low for bounded observations)",
    )


def _resolve_understanding_args(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    """Validate explicit choices. Auto selects the capture method when each goal starts."""
    if args.understanding_mode and args.understanding_control_wait:
        parser.error("--understanding-mode cannot be used with --understanding-control-wait")
    if args.understanding_mode:
        args.task_understanding = True
    args.understanding_mode = args.understanding_mode or "auto"
    if args.understanding_mode == "replay":
        if args.scene != "conveyor":
            parser.error("--understanding-mode replay requires --scene conveyor")
        if args.understanding_timeout is not None:
            parser.error("--understanding-timeout applies only to brief mode")
    elif args.understanding_timeout is not None:
        args.understanding_mode = "brief"
    args.understanding_provider = args.understanding_provider or (
        "codex" if args.understanding_timeout is None else args.provider
    )


def _build_understanding(args: argparse.Namespace, llm):
    """Keep observation history and credentials separate from the action and planning sessions."""
    if not args.task_understanding:
        return None
    from duplex_rua.prompts import TASK_UNDERSTANDING_SYSTEM_PROMPT

    unbounded = args.understanding_timeout is None
    if args.understanding_provider == "codex":
        from duplex_rua.codex_client import CodexTerraClient, CodexTerraConfig

        cfg = llm.cfg if args.provider == "codex" else CodexTerraConfig()
        return CodexTerraClient(
            replace(
                cfg,
                model=args.understanding_model or ("gpt-6.3-astra" if unbounded else cfg.model),
                system_prompt=TASK_UNDERSTANDING_SYSTEM_PROMPT,
                reflect_effort=args.understanding_effort or ("high" if unbounded else "low"),
                isolated_planner=True,
            )
        )
    from duplex_rua.deepseek_client import DeepSeekRuaClient, DeepSeekRuaConfig

    cfg = llm.cfg if args.provider == "deepseek" else DeepSeekRuaConfig(base_url=args.base_url)
    return DeepSeekRuaClient(
        replace(
            cfg,
            model=args.understanding_model or cfg.model,
            system_prompt=TASK_UNDERSTANDING_SYSTEM_PROMPT,
            reflect_effort=args.understanding_effort or ("high" if unbounded else "none"),
            timeout_s=None if unbounded else cfg.timeout_s,
            reflect_max_tokens=4096 if unbounded else cfg.reflect_max_tokens,
            max_kept_image_turns=1,
            compact_history=False,
        )
    )


def _build_clients(args: argparse.Namespace, control_mode: str):
    """Use separate histories and transports so a planner turn cannot stall or cancel an action."""
    from duplex_rua.prompts import PLANNER_SYSTEM_PROMPT, system_prompt_for_mode

    system_prompt = system_prompt_for_mode(control_mode)
    planner = None
    if args.provider == "codex":
        from duplex_rua.codex_client import CodexTerraClient, CodexTerraConfig

        llm = CodexTerraClient(
            CodexTerraConfig(
                model=args.model or "gpt-6.1-terra",
                fast_effort=args.fast_effort,
                reflect_effort=args.reflect_effort,
                system_prompt=system_prompt,
            )
        )
        if args.parallel_planning:
            planner = CodexTerraClient(
                replace(
                    llm.cfg,
                    model=args.planner_model or llm.model,
                    system_prompt=PLANNER_SYSTEM_PROMPT,
                    reflect_effort=args.planner_effort or args.reflect_effort,
                    isolated_planner=True,
                )
            )
    else:
        from duplex_rua.deepseek_client import DeepSeekRuaClient, DeepSeekRuaConfig

        is_delta = control_mode == "delta"
        llm = DeepSeekRuaClient(
            DeepSeekRuaConfig(
                base_url=args.base_url,
                model=args.model,
                fast_max_tokens=96 if is_delta else 384,
                max_kept_image_turns=3 if is_delta else 5,
                compact_history=is_delta,
                reflect_effort=args.reflect_effort,
                system_prompt=system_prompt,
            )
        )
        if args.parallel_planning:
            planner = DeepSeekRuaClient(
                replace(
                    llm.cfg,
                    model=args.planner_model or llm.model,
                    system_prompt=PLANNER_SYSTEM_PROMPT,
                    reflect_effort=args.planner_effort or args.reflect_effort,
                    max_kept_image_turns=2,
                )
            )
    return llm, planner


def main() -> None:
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    _add_understanding_args(parser)
    parser.add_argument("--host", default="127.0.0.1", help="HTTP/SSE server host (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8770, help="HTTP/SSE server port (default 8770)")
    parser.add_argument(
        "--provider",
        choices=("deepseek", "codex"),
        default="deepseek",
        help="VLM backend: deepseek (fast no-CoT DeepSeek-V4.1-Flash, default) or codex (gpt-6.1-terra)",
    )
    parser.add_argument("--model", default="", help="Model slug (defaults: deepseek-flash or gpt-6.1-terra)")
    parser.add_argument(
        "--base-url", default="", help="Optional API base URL for deepseek/OpenAI-compatible backend"
    )
    parser.add_argument(
        "--fast-effort", default="low", help="Codex reasoning effort for FAST_ACTION (default low)"
    )
    parser.add_argument(
        "--reflect-effort", default="low", help="Reasoning effort for planning and verification (default low)"
    )
    parser.add_argument(
        "--no-parallel-planning",
        dest="parallel_planning",
        action="store_false",
        help="Disable the visual planner without affecting verification or optional task understanding",
    )
    parser.add_argument(
        "--planner-model", default="", help="Planner model on the same provider (defaults to --model)"
    )
    parser.add_argument(
        "--planner-effort",
        default="",
        help="Planner reasoning effort (defaults to --reflect-effort). Use none on DeepSeek to disable extra thinking.",
    )
    parser.add_argument(
        "--planner-interval",
        type=_planner_interval,
        default=3.0,
        help="Minimum seconds between planner request starts (default 3.0)",
    )
    parser.add_argument(
        "--scene",
        choices=("stack", "conveyor"),
        default="stack",
        help="Workcell scene: stack (tabletop RGB cube stacking) or conveyor (tabletop conveyor belt dynamic grasping)",
    )
    parser.add_argument(
        "--belt-speed",
        type=float,
        default=0.03,
        help="Conveyor belt speed in m/s when --scene conveyor (default 0.03, negative reverses direction)",
    )
    parser.add_argument(
        "--belt-auto-start",
        action="store_true",
        help="Start conveyor belt immediately on startup/reset instead of arming until first command",
    )
    parser.add_argument(
        "--belt-loop",
        action="store_true",
        help="Loop cubes back to belt entry instead of counting belt exit as missed (default off)",
    )
    parser.add_argument(
        "--target-color",
        choices=("red", "green", "blue"),
        default="green",
        help="Target cube color for --scene conveyor --auto-demo (default green)",
    )
    parser.add_argument("--seed", type=int, default=0, help="Initial cube layout seed")
    parser.add_argument(
        "--no-randomize", action="store_true", help="Use deterministic initial cube positions"
    )
    parser.add_argument("--video", type=Path, help="Optional 1:1 realtime dual-camera MP4 recording path")
    parser.add_argument(
        "--auto-demo",
        action="store_true",
        help="Run automated demo (stack: mid-task command switch; conveyor: real-time moving-cube grasp trial) and exit",
    )
    parser.add_argument(
        "--initial-goal",
        default="",
        help="Optional initial goal for --auto-demo (defaults by scene)",
    )
    parser.add_argument(
        "--switched-goal",
        default="把蓝色放到绿色物块上",
        help="Preempted goal for --scene stack --auto-demo",
    )
    parser.add_argument(
        "--spatial-mode",
        choices=("rgb", "depth", "cloud"),
        default="rgb",
        help="Keep both RGB views, optionally add front optical depth or a world point-cloud height map",
    )
    parser.add_argument(
        "--control-mode",
        choices=("primitive", "delta"),
        default=None,
        help="Control mode (default: primitive for stack, delta for conveyor)",
    )
    parser.add_argument(
        "--switch-trigger",
        choices=("on_approach", "on_grasp", "delay"),
        default="on_approach",
        help="When --auto-demo fires preemption (on_approach before grasp, on_grasp, or delay)",
    )
    parser.add_argument("--switch-delay-s", type=float, default=10.0, help="Delay seconds when trigger=delay")
    AppLauncher.add_app_launcher_args(parser)
    parser.set_defaults(rendering_mode="quality")
    args = parser.parse_args()
    _resolve_understanding_args(args, parser)

    if args.provider == "deepseek" or (args.task_understanding and args.understanding_provider == "deepseek"):
        from duplex_rua.deepseek_client import load_dotenv_file

        load_dotenv_file(ROOT / ".env.local")
        load_dotenv_file(ROOT / ".env")
        if not os.environ.get("DEEPSEEK_API_KEY", "").strip():
            parser.error("Set DEEPSEEK_API_KEY in your environment or .env.local before starting Kit.")

    args.enable_cameras = True
    if not args.headless and "/app/captureFrame/path=" not in args.kit_args:
        shots = ROOT / "outputs/kit-screenshots"
        shots.mkdir(parents=True, exist_ok=True)
        sys.argv.extend(["--/app/settings/persistent=false", f"--/persistent/app/captureFrame/path={shots}/"])

    # Exclude custom --video path from AppLauncher so headless mode does not spin up
    # an unused third default viewport (recording uses table_cam + wrist_cam directly).
    launcher_cfg = {k: v for k, v in vars(args).items() if k != "video"}
    app = AppLauncher(launcher_cfg, renderer="RaytracedLighting").app

    stop_requested = False

    def _handle_sig(_signum, _frame):
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    try:
        from duplex_rua.history import RuaHistoryStore
        from duplex_rua.runtime import RuaRuntime, RuaRuntimeConfig
        from duplex_rua.server import RuaHttpServer
        from isaac.rua.realtime_sim import RealtimeUr5Sim
        from isaac.tasks.conveyor_pick import ConveyorPickCfg, ConveyorPickEnv
        from isaac.tasks.rgb_stack import RgbStackCfg, RgbStackEnv
        from isaac.tasks.video_recorder import AsyncDualViewRecorder

        control_mode = args.control_mode or ("delta" if args.scene == "conveyor" else "primitive")

        # Run continuously until the user requests a reset.
        shared = dict(
            seed=args.seed,
            episode_timeout_enabled=False,
            overview=False,
            realtime=True,
            randomize_cubes=not args.no_randomize,
            randomize_order=False,
            instruction="从下到上依次为红、绿、蓝",
        )
        if args.scene == "conveyor":
            cfg = ConveyorPickCfg(
                **shared,
                belt_speed=args.belt_speed,
                belt_auto_start=args.belt_auto_start,
                belt_loop=args.belt_loop,
            )
            env_class = ConveyorPickEnv
        else:
            cfg = RgbStackCfg(**shared)
            env_class = RgbStackEnv
        cfg.sim.device = args.device
        cfg.sim.render.rendering_mode = args.rendering_mode
        if args.spatial_mode != "rgb":
            cfg.scene.table_cam.data_types = ["rgb", "distance_to_image_plane"]
        env = env_class(cfg)
        recorder = (
            AsyncDualViewRecorder(
                (ROOT / args.video).resolve(),
                fps=1.0 / env.step_dt,
                bar_h=48,
                footer_h=216,
            )
            if args.video
            else None
        )
        sim = RealtimeUr5Sim(env, recorder=recorder, ui_capture_every=2, spatial_mode=args.spatial_mode)
        sim.initialize_on_main_thread(seed=args.seed, randomize_cubes=not args.no_randomize)

        # Dedicated asyncio event loop thread for VLM streaming + RUA runtime.
        async_loop = asyncio.new_event_loop()
        loop_ready = threading.Event()

        is_delta = control_mode == "delta"
        history = RuaHistoryStore(runs_dir=ROOT / "outputs/rua_runs")
        llm, planner = _build_clients(args, control_mode)
        understanding = _build_understanding(args, llm)
        runtime = RuaRuntime(
            sim,
            llm,
            planner=planner,
            understanding=understanding,
            history=history,
            cfg=RuaRuntimeConfig(
                scene=args.scene,
                control_mode=control_mode,
                planner_interval_s=args.planner_interval,
                understanding_mode=args.understanding_mode,
                understanding_timeout_s=args.understanding_timeout,
                understanding_control_wait_s=args.understanding_control_wait,
                max_steps_per_goal=60 if is_delta else 16,
                delta_speed_scale=0.78 if args.scene == "conveyor" else 0.55,
                delta_min_period_s=0.12 if args.scene == "conveyor" else 0.25,
            ),
        )

        def _print_event(ev):
            d = ev.to_dict()
            k = d["kind"]
            if k.startswith(("planner.", "understanding.")) or k in (
                "goal.started",
                "goal.preempted",
                "action.emit",
                "action.invalid",
                "action.result",
                "reflect.done",
                "goal.finished",
                "scenario.switching",
                "error",
            ):
                print(f"[RUA {d['ts_str']}] {k}: {json.dumps(d, ensure_ascii=False)}", flush=True)

        runtime.on_event(_print_event)

        def _async_thread_main():
            asyncio.set_event_loop(async_loop)
            loop_ready.set()
            async_loop.run_forever()

        async_thread = threading.Thread(target=_async_thread_main, name="rua-asyncio", daemon=True)
        async_thread.start()
        loop_ready.wait()

        asyncio.run_coroutine_threadsafe(runtime.start(), async_loop).result(timeout=30.0)

        server = RuaHttpServer(runtime, async_loop, host=args.host, port=args.port)
        server.start()
        url = f"http://{args.host}:{server.bound_port}"
        scene_info = (
            f"scene=conveyor(speed={args.belt_speed:.3f}m/s,loop={args.belt_loop})"
            if args.scene == "conveyor"
            else "scene=stack"
        )
        print(
            f"[DuplexRUA] READY {url} | {scene_info} | provider={args.provider} | model={llm.model} | "
            f"planner={planner.model if planner else 'off'} | "
            f"understanding={understanding.model if understanding else 'off'} | "
            f"observation={args.understanding_mode if understanding else 'off'} | "
            f"control={control_mode} | mode=rgb+pose | spatial={args.spatial_mode} | session={history.session_id}",
            flush=True,
        )

        async def _run_auto_demo():
            if args.scene == "conveyor":
                report = await runtime.run_conveyor_demo(
                    target_color=args.target_color, goal=args.initial_goal or None
                )
            else:
                report = await runtime.run_switch_scenario(
                    initial_goal=args.initial_goal or "把红色放到绿色物块上",
                    switched_goal=args.switched_goal,
                    trigger=args.switch_trigger,
                    delay_s=args.switch_delay_s,
                )
            # The snapshot covers the last goal. Usage spans the whole demo.
            snapshot = runtime.status()
            report.update(understanding=snapshot["understanding"], usage=snapshot["usage"])
            # Let the recording show the final pose and outcome.
            await asyncio.sleep(1.2)
            return report

        demo = asyncio.run_coroutine_threadsafe(_run_auto_demo(), async_loop) if args.auto_demo else None
        try:
            while app.is_running() and not stop_requested:
                sim.step_once_on_main_thread()
                if demo is not None and demo.done():
                    report = demo.result()
                    print("RUA_DEMO_REPORT", json.dumps(report, ensure_ascii=False), flush=True)
                    if report["result"]["status"] == "error":
                        raise RuntimeError(report["result"]["error"])
                    break
        finally:
            if demo is not None and not demo.done():
                demo.cancel()
            server.stop()
            try:
                asyncio.run_coroutine_threadsafe(runtime.aclose(), async_loop).result(timeout=10.0)
            except Exception:
                pass
            async_loop.call_soon_threadsafe(async_loop.stop)
            async_thread.join(timeout=3.0)
            sim.stop()
            if recorder is not None:
                recorder.close()
            env.close()

    except Exception:
        traceback.print_exc()
        os._exit(1)
    else:
        app.close()


if __name__ == "__main__":
    main()
