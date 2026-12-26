# UR5 reference environment

[English](../README.md) · [简体中文](../README.zh-CN.md) · [Runtime & API](runtime.md)

## Setup

Run commands from the source root. The simulation was exercised on Linux with an NVIDIA RTX 4070 Ti SUPER, Python 3.10, Isaac Sim 4.5.0 and [Isaac Lab 2.1.1](https://github.com/isaac-sim/IsaacLab/tree/v2.1.1). Follow the [Isaac Lab installation guide](https://isaac-sim.github.io/IsaacLab/v2.1.1/source/setup/installation/index.html) and activate the environment containing Isaac Lab, PyTorch and Gymnasium.

The launcher uses `python3` on your path. Set `DUPLEX_PYTHON` to select a different interpreter. For a standalone Isaac Sim installation, set `ISAACSIM_PATH` to the installation directory containing `setup_conda_env.sh`. Leave it unset if your Python environment already supplies Isaac Sim.

In the simulation environment, install any missing application dependencies. Keep the pinned [offline test environment](../requirements-dev.txt) separate.

```bash
python -m pip install '.[deepseek]' requests Pillow scipy
python -c 'import cv2'  # Install opencv-python if the environment lacks cv2.
./run.sh assets
./run.sh check
```

Review [asset terms](../THIRD_PARTY.md) before downloading. `assets` retrieves the UR5 and gripper USD layers from NVIDIA and verifies each SHA-256 digest. `check` checks module locations and scene files without starting the simulator. The first launch can also require network access for Isaac Sim's default ground plane and extensions.

## Verify physics without a model

```bash
./run.sh isaac --headless --steps 2 --views outputs/home
./run.sh stack --headless --no-randomize --order red,green,blue --demo --realtime
```

Look for `WORKCELL OK` and `RGB_STACK DEMO OK`. The first command creates a new directory with camera renders and a layout report. The second runs a scripted two-step stack on a fixed arrangement of three 45 mm, 75 g cubes. This baseline has access to simulator state. To set a language goal, replace `--order` with `--instruction "从下到上依次为红、绿、蓝"`.

## Run the agent

The default model client uses DeepSeek's Chat Completions format. Set `DEEPSEEK_API_KEY` in the environment or copy [.env.example](../.env.example) to `.env.local` and fill it in locally. Existing environment values take priority. Set `DEEPSEEK_MODEL` and `DEEPSEEK_BASE_URL` or use `--model` and `--base-url` for a compatible deployment. Choose a model that accepts images, streaming chat, the provider's thinking controls and JSON responses.

```bash
./run.sh rua --headless --scene stack --control-mode primitive
```

Open [the dashboard](http://127.0.0.1:8770), send a goal and switch to a second goal during motion. The dashboard shows synchronized frames and state, a live event stream and an independent score. The optional `--provider codex` client requires a signed-in local Codex CLI with app-server support. Select an available vision model with `--model`.

The selected provider receives instructions, camera images, robot state and conversation history. The Codex client uses a local app-server process that may send content to a remote model. Account charges may apply. Only use trusted endpoints and keep API keys out of logs and command lines.

### Switch a stacking goal in either control mode

```bash
./run.sh rua --headless --scene stack --control-mode primitive --no-randomize --auto-demo \
  --switch-trigger on_approach --video outputs/primitive.mp4
./run.sh rua --headless --scene stack --control-mode delta --no-randomize --auto-demo \
  --switch-trigger on_approach --video outputs/delta.mp4
```

Run one command at a time. Watch [the reference runs](https://zk-yue.github.io/DuplexRUA/#experiments) or inspect `events.jsonl` after `goal.preempted`. Compare the `step` values on `action.emit` within the new epoch. In the recorded primitive run, the pick and place share a step. In the delta run, each motion or grip has its own step. The number of turns can change with observations and model latency.

The default scenario redirects a red-on-green request to blue-on-green. Try `on_grasp` to trigger the switch after lifting or `delay --switch-delay-s 1.5` to switch after motion begins. Set `--initial-goal` and `--switched-goal` to change the instructions.

### Pick from a moving conveyor

```bash
./run.sh rua --headless --scene conveyor --control-mode delta --belt-speed 0.03 \
  --auto-demo --target-color green --video outputs/conveyor.mp4
```

The belt normally waits for the first manipulation goal. Use `--belt-auto-start` to start at reset or `--belt-loop` to recycle cubes leaving the belt. Both experiments print `RUA_DEMO_REPORT`. Compare the model decision with the simulator score using the [metric definitions](runtime.md#read-a-run).

Video is optional. Install FFmpeg with H.264 support on your path or set `FFMPEG_BIN` for browser-friendly MP4 transcoding. Install Noto Sans CJK for Chinese video labels.

## Workcell details

The right-handed world uses metres and +Z up. The desktop is at z = 0, the floor at −0.90 m. The task starts with the tool centre point at (0.45, 0.00, 0.25) m. The empty workcell starts at (0.45, 0.20, 0.25) m with an 85 mm gap between the factory finger pads.

| Stacking policy input | Shape | Contents |
| --- | --- | --- |
| `state` | `(1, 14)` | Six arm joints, gripper angle, TCP position and wrist quaternion in wxyz order |
| `table_rgb`, `wrist_rgb` | `(1, 480, 640, 3)` each | RGB values in [0, 1] |
| `goal_order` | `(1, 3, 3)` | One-hot colour sequence from bottom to top |

The environment's seven normalized action components encode translation, a world-frame rotation vector and gripper command. Each tick allows up to 12 mm translation and 0.06 rad rotation per axis. These limits apply to the inner controller, which can take many ticks to reach one model target. The arm uses gravity compensation and disables self-collision.

## Other tools

The manual end-effector controller is separate from the real-time agent. Start it with `./run.sh control --headless --realtime`, then open [port 8765](http://127.0.0.1:8765). Use `GET /api/tools` for tool schemas, `GET /api/state` for object poses and robot state, and `GET /api/camera/d435.jpg` or `GET /api/camera/wrist.jpg` for images. Check `reached` after each motion.

With the controller running, `./run.sh llm --provider openai` or `./run.sh llm --provider gemini` launches the tool-calling baseline. Configure `OPENAI_API_KEY` or `GEMINI_API_KEY` in that shell. The optional `--vision` flag includes the front image. This baseline can read object coordinates through the tools.

For Blender scene generation and layout checks, see [Contributing](../CONTRIBUTING.md#build-the-optional-static-scene).
