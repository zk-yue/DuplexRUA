# Contributing to DuplexRUA

[English](README.md) · [简体中文](README.zh-CN.md) · [Runtime](docs/runtime.md) · [Simulation](docs/isaac.md)

## Choose a test environment

The fastest check is `./run.sh demo`. It needs Python 3.10+ and exercises an in-flight goal change with a scripted model and arm. Run `./run.sh demo --compare` to compare queued primitives with mid-motion delta updates. Use a separate Python 3.10 environment for the offline suite.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
bash -n run.sh
ruff format --check .
ruff check .
./run.sh test
```

The offline suite uses mock model transports and loopback HTTP servers. Tests for tensor observations, episode logic and servo math run when PyTorch and, for servo math, Isaac Lab are installed. The [simulation guide](docs/isaac.md) covers GPU checks. For each change, report which environments you tested and any skipped checks.

## Find the implementation

| Area | Entry points |
| --- | --- |
| Goal lifecycle, streaming and cancellation | [runtime.py](duplex_rua/runtime.py), [interfaces.py](duplex_rua/interfaces.py), [parser.py](duplex_rua/parser.py) |
| Action limits, commands and visual verification | [commands.py](duplex_rua/commands.py), [prompts.py](duplex_rua/prompts.py), [reflection.py](duplex_rua/reflection.py) |
| Delta motion, pixel targets and progress checks | [delta.py](duplex_rua/delta.py), [test_delta_servo.py](tests/test_delta_servo.py) |
| Parallel planning and System 0 | [planning.py](duplex_rua/planning.py), [understanding.py](duplex_rua/understanding.py), [launcher](isaac/run_rua.py) |
| Model adapters | [deepseek_client.py](duplex_rua/deepseek_client.py), [codex_client.py](duplex_rua/codex_client.py) |
| HTTP, SSE and event logs | [server.py](duplex_rua/server.py), [web_ui.py](duplex_rua/web_ui.py), [history.py](duplex_rua/history.py) |
| UR5 adapter and camera calibration | [realtime_sim.py](isaac/rua/realtime_sim.py), [camera_calib.py](isaac/rua/camera_calib.py) |
| Depth, point clouds and frame exports | [spatial.py](isaac/rua/spatial.py), [spatial_frame.py](isaac/rua/spatial_frame.py), [frame interfaces](duplex_rua/types.py) |
| Experiment scoring | [goals.py](isaac/rua/goals.py), [stacking](isaac/tasks/rgb_stack_spec.py), [conveyor](isaac/tasks/conveyor_pick_spec.py) |
| Robot geometry and drives | [geometry.py](isaac/workcell/geometry.py), [scene.py](isaac/workcell/scene.py), [assembly](assets/ur5_robotiq_2f_85.usda) |
| Bench, mounting and visual checks | [bench.py](blender/bench.py), [t_stand.py](isaac/workcell/t_stand.py), [check_layout.py](isaac/check_layout.py) |

Keep simulator imports out of `duplex_rua`. When changing the action protocol, test partial lines, invalid arguments, failed motion and interruptions before and after a grasp. Preserve the pairing of image and pose timestamps. Keep simulator evaluation data separate from model inputs.

When changing the planner or System 0, check that a late response cannot affect a replacement goal. For spatial changes, check that the RGB images, depth, pose and exported point cloud share the same frame. The [interactive guide](docs/index.html) includes illustrative timing and earlier simulation recordings. Keep those examples distinct from results measured with new prompts or settings.

## Build the optional static scene

The simulator can run directly from the downloaded robot layers and the included workbench. Blender is optional. The following workflow uses a USD-enabled Blender on `PATH` and was tested with Blender 5.2.5 LTS.

```bash
./run.sh assets
./run.sh build outputs/workcell
./run.sh verify outputs/workcell
./run.sh blender outputs/workcell
```

Build into a fresh directory. The verifier checks the scene hierarchy, factory finger pads, camera alignment, packed texture and USD link transforms. The editable Blender scene has an empty `05 • Objects` collection for new workpieces.

To compare the generated layout against live physics, activate the simulation environment and run the following command.

```bash
./run.sh isaac --headless --layout outputs/workcell/UR5-Empty.usdc --steps 2 --views outputs/compare
```

Use `outputs/compare/check.json` to inspect the maximum pose error. Home should have about 85 mm between pads and a tool centre 250 mm above the desk. Seven joints have active drives. The other gripper joints follow the mechanism.

If stand dimensions change, regenerate the stand with `blender --factory-startup -b --python-exit-code 1 --python assets/build_t_stand.py` before rebuilding. This replaces `assets/t_stand.usdc`. Keep the procedural workbench and its texture together when updating `isaac/Workbench.usdc` and `isaac/textures/oak.png`.

## Package and review

```bash
python -m pip wheel --no-deps . --wheel-dir dist
```

The wheel contains only the framework and its notices. Run the offline checks from a fresh checkout before sharing a release.

Review the file list, examples and screen recordings for private settings. Keep credentials, session logs, downloaded robot USD layers and generated full scenes local. Document the source, conversion and licence for any new asset in [THIRD_PARTY.md](THIRD_PARTY.md).
