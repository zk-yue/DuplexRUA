# DuplexRUA

**A Real-Time Full-Duplex Inference Framework for Robot-Use Agents**

[简体中文](README.zh-CN.md) · [Runtime & API](docs/runtime.md) · [Isaac Lab setup](docs/isaac.md) · [Contributing](CONTRIBUTING.md) · [BSD-3-Clause](LICENSE)

DuplexRUA is a **Skydive-inspired** Python framework for changing a robot's goal while it is moving. The arm moves while the model plans the next action. A new observation can change the next motion, and a new instruction can interrupt the current goal.

[Primitive walkthrough](https://zk-yue.github.io/DuplexRUA/#demo) · [Delta walkthrough](https://zk-yue.github.io/DuplexRUA/?mode=delta#demo) · [Inference and vision guide](https://zk-yue.github.io/DuplexRUA/#inference) · [Simulation replays](https://zk-yue.github.io/DuplexRUA/#experiments) · [Offline guide (English / 中文)](docs/index.html)

## One task, two control modes

**“Stack red on green.” → “Actually, pick blue.”** In both Isaac Lab runs the goal changes before the gripper closes. Both finish with blue on green. Watch the commands below each view. On the left the agent plans a pick and a placement. On the right it revises the next pose as it moves.

![Primitive queues a pick and a placement on the left. Delta repeatedly updates the motion target on the right.](docs/previews/modes.webp)

These earlier runs used task-specific prompts. The recordings are aligned by elapsed simulation time and play at 2× speed. The counter tracks fast action turns for the current goal and resets at the switch. The left view holds its final frame. Switch times and inference latency differed between runs, so these counts describe only this example.

| | `primitive` · High-level actions | `delta` · Six-axis increments |
| --- | --- | --- |
| What the agent decides | Which object to pick and where to place it. The controller handles approach, descent, grasp and lift. | How far to translate or rotate the tool from a fresh observation and matching pose, or when to command the gripper. |
| What overlaps | The model can stream 1–4 commands per turn. Each complete line enters an ordered queue while generation continues. | Each turn selects one action. A new motion target can replace a move still in flight. |
| What waits | Placement waits for the pick to succeed. Motion failure discards the rest of the batch before the next observation. | `grip` and `done` wait for the latest move to reach its target. A missed target calls for a correction first. |
| When to choose it | A reliable skill already handles the motion and the agent needs to sequence skills. | The agent needs to refine alignment, track a moving object or adjust orientation directly. |

In `delta` mode the model can compare the target with the projected tool centre at several heights. With a calibrated camera, `image_delta U V H center` takes one step toward the point the model selects using a front pixel and estimated height. Replacing `center` with a number sets the vertical increment independently. The controller subtracts travel during inference before limiting the step and reduces lateral corrections on reversal. The model controls the gripper separately.

In `delta` mode the fast loop reads each planner update at most once and skips advice that no longer matches the observed pose. The Isaac launcher bounds DeepSeek history separately for both loops in this mode. See [delta control](docs/runtime.md#delta-control).

### Optional spatial observations

Both control modes keep the front and wrist RGB views. Add `--spatial-mode depth` for a front-aligned optical depth image or `--spatial-mode cloud` for a top-down height map of the reconstructed world point cloud. The default is `rgb`. With either spatial mode, click the front image in the local dashboard to read depth and world XYZ or export a registered 16-bit PNG and colored PLY. [Try it in Isaac Lab](docs/isaac.md#front-camera-depth-and-point-clouds) · [Calibration and API](docs/runtime.md#spatial-observations)

### Read the commands after the switch

**Primitive** switches at 1.17 s of simulation time. The first turn for the new goal supplies both lines below. The second reports `done`. These pixels refer to this particular scene.

```text
pick_pixel 423 281 plane=top
place_pixel 327 281 plane=top
```

**Delta** switches at 1.77 s. Each line below comes from a separate observation, on turns 5, 6 and 7 for the new goal. The Y correction shrinks from 11 cm to 6 cm, then the tool descends 6 cm. The six values are XYZ in metres followed by roll, pitch and yaw in degrees.

```text
move_delta 0 +0.110 0 0 0 0
move_delta 0 +0.060 0 0 0 0
move_delta 0 0 -0.060 0 0 0
```

This delta run took 29 turns after the switch, comprising 26 moves, two gripper commands and one `done`. Both modes support preemption and both runs included a separate visual check after `done`. Control mode determines action granularity. Both modes now also support parallel visual planning.

## Compare queuing and retargeting on CPU

Run from the checkout with Python 3.10+ and the standard library. No GPU, model key or Isaac Lab installation is needed.

```bash
./run.sh demo --compare
./run.sh demo
```

The [comparison](examples/interrupt.py) runs the real `RuaRuntime` with a scripted model and a single-axis arm. Both runs start at Y = 0, aim first for 8 cm and finish at 14 cm. Watch what happens at 4 cm.

- `primitive` has already received the second command. It waits for the arm to reach 8 cm before dispatching the 14 cm target.
- `delta` adds 10 cm to the observed 4 cm and immediately replaces the 8 cm target with 14 cm.

Run `./run.sh demo` alone to see a user goal change interrupt the model stream and motion. Both examples log events to `outputs/demo/<session>/events.jsonl` and omit cameras and visual verification.

## How full-duplex inference works

| Capability | What happens during a run |
| --- | --- |
| **Streaming Inference** | In primitive mode the parser dispatches each complete action line while the model continues generating the rest of the response. |
| **Asynchronous Execution** | The control loop keeps stepping during inference. In delta mode each new target can update a motion already in progress. |
| **Real-Time Preemption** | A new goal interrupts the model turn and replaces pending actions. The UR5 controller holds the measured pose on the next control tick and preserves the gripper command. |
| **Dual-Mode Reasoning** | The fast controller streams commands. An independent visual planner checks spatial relationships, estimates motion and diagnoses errors while the arm moves. |
| **Continuous Visual Feedback** | The reference adapter captures front and wrist RGB images with robot state from the same tick. The agent samples these observations as it runs. |

The [runtime](duplex_rua/runtime.py) owns the goal, the command stream and the event history. The [model and motion interfaces](duplex_rua/interfaces.py) let you replace either side. The UR5 examples share [one robot prompt](duplex_rua/prompts.py) across scenes. The control mode selects the action syntax. The model infers the task and motion from the user goal, camera views, robot state and action history. The controller retains calibrated motion limits and primitive defaults.

### How the two loops work together

The Isaac launcher starts both loops by default. While the arm approaches a target, the planner can estimate its direction of travel across observations. Each fast turn reads the latest valid advice without waiting and checks it against current images. A planner warning of imminent harm can interrupt motion and inference, preserving the gripper command until a new instruction arrives. Model latency still applies. Physical robots need independent safety controls.

The planner sends at most one request at a time, with at least 3 seconds between starts by default. These extra image requests increase usage. Set `--planner-interval 5` to reduce the frequency or `--no-parallel-planning` to disable the planner. The separate visual check after `done` still runs. The dashboard and [event log](docs/runtime.md#parallel-visual-planning) show when advice arrived, which fast turns read it and why a stop occurred.

### Optional task understanding before motion

Add `--task-understanding` to let **System 0** review each new goal and timestamped views with one shared prompt. The observer compares the target against fixed landmarks and distinguishes its motion from the background and destination. For example, after picking up a moving part, the arm can place it on a stationary base without carrying over the pickup prediction.

- **Stationary target** — Use its current geometry. Check orientation, clearance and support.
- **Steady motion** — Estimate displacement from the latest image to expected contact using observed velocity.
- **Changing or uncertain motion** — Keep clearance and check fresh views. Reassess after contact, occlusion or a change of target.

The default `auto` selects how to collect images for each goal. A tabletop task uses a brief clip. The repeatable conveyor simulation at nonzero speed runs a complete observation pass, pauses for analysis and restores the opening layout before execution. Both paths make one analysis request. Each controller reads the summary once and checks it against live views.

By default a separate Codex session (`gpt-6.3-astra`, high reasoning effort) analyzes the views without a thinking deadline. If both controllers use DeepSeek, enabling System 0 with these defaults sends images and goals to both providers. Switching goals cancels the observation. See [setup and examples](docs/isaac.md#test-initial-task-understanding) and [timing and safeguards](docs/runtime.md#initial-task-understanding).

## Use the Python package

```bash
python -m pip install .
```

The wheel contains the inference framework and HTTP dashboard. Use the source checkout for the examples, tests and simulation assets. In Python, `RuaRuntime(arm, model)` runs action generation and visual verification. Pass independent `RuaPlanner` and `RuaUnderstanding` sessions to enable parallel planning and System 0 respectively. Either feature can run on its own.

```python
from duplex_rua import RuaRuntime


async def redirect(arm, model, halfway, planner=None, understanding=None):
    runtime = RuaRuntime(arm, model, planner=planner, understanding=understanding)
    await runtime.start()
    try:
        await runtime.switch_command("Hover over red")
        await halfway.wait()  # An event from your arm or application
        return await runtime.switch_command("Hover over blue", wait=True)
    finally:
        await runtime.aclose()
```

See [Runtime & API](docs/runtime.md) for the stream format, adapter contracts, HTTP commands and timing definitions.

## UR5 reference experiments

The reference implementation uses Isaac Lab, PhysX, a UR5 and a Robotiq 2F-85. It targets a 30 Hz control loop with 120 Hz physics. Model updates run at their own cadence. Rendering and machine load affect the measured real-time factor.

| Experiment | Default control | What to observe |
| --- | --- | --- |
| Cube stacking | `primitive` | Switch tasks on approach, after grasp or after a configured delay. |
| Conveyor picking | `delta` | Use six-axis corrections to intercept a moving cube and release it in the drop zone. |

![The UR5 tracks a moving green cube, picks it from the belt and releases it in the marked zone.](docs/previews/conveyor.webp)

After [setting up Isaac Lab and a vision-capable model](docs/isaac.md), choose one of the three simulation commands. The first two run the same pre-grasp switch on a fixed layout. The last tracks a moving green cube. Both modes are available in both scenes.

```bash
./run.sh assets
./run.sh check
./run.sh rua --headless --scene stack --control-mode primitive --no-randomize --auto-demo --switch-trigger on_approach
./run.sh rua --headless --scene stack --control-mode delta --no-randomize --auto-demo --switch-trigger on_approach
./run.sh rua --headless --scene conveyor --control-mode delta --belt-speed 0.03 --auto-demo --target-color green
```

Omit `--auto-demo` and open [the local dashboard](http://127.0.0.1:8770) to send goals, interrupt motion and follow both cameras. For a scripted physics baseline without a model provider, use `./run.sh stack --headless --no-randomize --order red,green,blue --demo`.

The animations show earlier runs with task-specific prompts. Measure success with fresh trials of the current shared prompt and the options you select. Simulator object poses support scoring and experiment triggers. The RUA model receives camera images and robot state. The separate manual control API on port 8765 also exposes object poses.

## Scope and licensing

This is a research framework with a simulation reference implementation. Physical robot deployment requires a hardware adapter, calibration and independent safety controls. The local HTTP servers have no authentication. Keep them on loopback and review what data the selected model provider receives.

Original code is released under the [BSD 3-Clause License](LICENSE). [Third-party notices](THIRD_PARTY.md) cover the workcell code and assets. Robot model files are fetched separately from NVIDIA.
