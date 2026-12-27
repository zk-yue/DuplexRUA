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

### Front camera depth and point clouds

Use `--spatial-mode` with either control mode and either scene. Choose `rgb` (default), `depth` or `cloud`. Only the last two request a depth stream from the front D435. The wrist camera remains RGB. In `delta` mode the calibrated [`image_delta` command](runtime.md#delta-control) also works in RGB-only runs. It uses a front pixel and a height estimated by the model.

```bash
./run.sh rua --headless --scene stack --control-mode delta --no-randomize --spatial-mode depth
./run.sh rua --headless --scene conveyor --control-mode delta --belt-speed 0.01 --spatial-mode cloud
```

Run one command at a time. In the [dashboard](http://127.0.0.1:8770), click a point in the **front RGB** view to hold the images and read its optical depth and world XYZ in metres. The robot and simulator continue running. Click another point to measure it in the same frame, use the PNG and PLY links to save that observation, or choose **Resume live cameras**.

To compare representations, repeat the same command and goal with each mode, holding the seed, model settings and scene layout fixed. For each trial record actual lift, stable final placement, frame-to-action latency and token usage. An extra image can increase per-turn cost. Keep repeated trials separate from single-run examples. See [spatial observations](runtime.md#spatial-observations) for the projection and file formats.

### Configure parallel planning

The launcher creates two sessions on the selected provider by default. The second session uses the same model unless you supply `--planner-model`. Both sessions receive camera images and incur usage. To compare against the single-session baseline, run the commands below separately with the same goal and layout.

```bash
./run.sh rua --headless --scene stack --no-randomize --planner-interval 3
./run.sh rua --headless --scene stack --no-randomize --no-parallel-planning
```

`--planner-interval` is the minimum wall time in seconds between planning requests. Increase it to reduce usage. `--reflect-effort` controls verification. The planner inherits it unless you supply `--planner-effort`. On DeepSeek, `--planner-effort none` disables extra reasoning tokens while the independent planner still inspects the images and returns structured guidance. `--fast-effort` applies to Codex action generation. DeepSeek action streaming disables thinking. For both providers, inspect [planner events](runtime.md#parallel-visual-planning) alongside the simulator's score.

### Test initial task understanding

Add `--task-understanding` to enable [System 0](runtime.md#initial-task-understanding). Both the workbench and conveyor use the same observer, a separate tool-free Codex session running `gpt-6.3-astra` with high reasoning effort by default. Sign in to the local Codex CLI with access to that model. The action controller and parallel planner use the normal provider settings. A run can therefore send images and the goal to both Codex and DeepSeek and incur usage on both accounts.

Specifying `--understanding-mode` also enables System 0. The default mode, `auto`, checks the simulator's observation capabilities on each new goal. An ordinary tabletop or a zero-speed belt uses a short clip. A repeatable belt configured with nonzero speed can run a full pass even if it is waiting for the first command. The observer infers target motion from timed images in both cases. Check `understanding.mode` for the selected capture method and `understanding.context.motion_state` for its visual assessment.

For a tabletop trial, run the following command and send `把蓝色放到绿色物块上` from the dashboard.

```bash
./run.sh rua --headless --scene stack --no-randomize --provider deepseek --control-mode primitive --task-understanding
```

Stacking with `--auto-demo` tests a goal switch and starts a separate observation for each goal. The timer for the automatic switch starts after the observation wait ends.

#### Observe the conveyor, then execute

```bash
./run.sh rua --headless --provider deepseek --scene conveyor --control-mode primitive \
  --seed 0 --belt-speed 0.01 --planner-interval 3 --planner-effort none \
  --task-understanding --understanding-provider codex --understanding-model gpt-6.3-astra \
  --understanding-effort high \
  --auto-demo --target-color green
```

To require a complete pass, set `--understanding-mode replay`. The 0.72 m belt travels one full length, taking 72 simulation seconds at 0.01 m/s or 24 at 0.03 m/s. The arm holds its starting pose. The belt then pauses for a single 15-image analysis request. There is no thinking deadline. Only a valid summary permits a rewind and execution. Set `--understanding-provider deepseek` to use a vision-capable DeepSeek deployment for this step. Select its model explicitly when overriding the provider.

Start with the gripper open at home and a nonzero belt speed. The adapter reuses the initial arrangement from the most recent scene reset. For a manual experiment omit `--auto-demo`. The dashboard distinguishes observation, analysis, restoration and execution. Stop the observation before manually changing the speed. After manipulating an object, use Reset before another full pass. A home command bypasses observation.

#### Compare a bounded opening clip

Use `--understanding-mode brief` for a 0.8-second sample without rewinding the scene. For a bounded wait, use `--task-understanding --understanding-timeout 2`. The two seconds include sampling and analysis. The timeout alone does not enable System 0. A bounded run defaults to the action provider and model. For this comparison remove the observer provider, model and effort overrides from the command above. A moving target continues to travel during this wait. A time limit is incompatible with replay.

Use three conditions to distinguish the effect of extra observation from time spent waiting. Keep the goal, layout, speed, model, control mode and planner settings fixed. Run each condition in a fresh process. Record C before B within each repeat.

| Condition | Flags for the opening phase |
| --- | --- |
| A · Immediate | Omit all task understanding flags. |
| B · Equal wait | Set `--understanding-control-wait SECONDS` alone. Use the paired C run's `understanding.released.wait_ms` divided by 1000. For 1860 ms use `1.86`. |
| C · Observation | Use `--task-understanding --understanding-timeout 2` as above. |

The wait-only flag cannot be combined with `--task-understanding` or `--understanding-mode`. Check the measured waits, first action latency, first turn that received the summary, lift, release, stable task completion and token usage. The dashboard and `events.jsonl` distinguish late and expired observations. A brief gripper contact alone does not establish a successful lift. Repeat the comparison before drawing conclusions about a moving target.

### Switch a stacking goal in either control mode

```bash
./run.sh rua --headless --scene stack --control-mode primitive --no-randomize --auto-demo \
  --switch-trigger on_approach --video outputs/primitive.mp4
./run.sh rua --headless --scene stack --control-mode delta --no-randomize --auto-demo \
  --switch-trigger on_approach --video outputs/delta.mp4
```

Run one command at a time. Watch [the reference runs](https://zk-yue.github.io/DuplexRUA/#experiments) or inspect `events.jsonl` after `goal.preempted`. Compare the `step` values on `action.emit` within the new epoch. In the recorded primitive run, the pick and place share a step. In the delta run, each motion or grip has its own step. These earlier recordings used task-specific prompts. The number of turns can change with the prompt, observations and model latency.

The default scenario redirects a red-on-green request to blue-on-green. Try `--switch-trigger on_grasp` to switch after a grasp is detected or `--switch-trigger delay --switch-delay-s 1.5` to switch 1.5 seconds after the tool moves more than 25 mm from its starting position. Set `--initial-goal` and `--switched-goal` to change the instructions.

### Pick from a moving conveyor

```bash
./run.sh rua --headless --scene conveyor --control-mode delta --belt-speed 0.03 \
  --auto-demo --target-color green --video outputs/conveyor.mp4
```

For a slower interception experiment with calibrated pick and place actions, try the following command. A successful primitive can finish in one action turn. In that case the planner can still request a stop, and no later action turn reads its advice.

```bash
./run.sh rua --headless --provider deepseek --scene conveyor --control-mode primitive \
  --seed 0 --belt-speed 0.01 --planner-effort none --auto-demo --target-color green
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
