# DuplexRUA

**A Real-Time Full-Duplex Inference Framework for Robot-Use Agents**

[简体中文](README.zh-CN.md) · [Runtime & API](docs/runtime.md) · [Isaac Lab setup](docs/isaac.md) · [Contributing](CONTRIBUTING.md) · [BSD-3-Clause](LICENSE)

DuplexRUA is a **Skydive-inspired** Python framework for changing a robot's goal while it is moving. The agent can start a motion as soon as a command arrives, observe the result, and accept another instruction while inference and execution are in progress.

[Explore the interactive guide in Chinese](https://zk-yue.github.io/DuplexRUA/) to scrub the timeline and redirect the arm mid-motion. For offline use, open [docs/index.html](docs/index.html) in a browser after cloning. No simulator is required.

![The UR5 approaches red, switches to blue and stacks blue on green. Front and wrist views.](docs/previews/switch.webp)

**“Stack red on green.” → “Actually, stack blue on green.”** The goal changes at 1.17 seconds of simulation time. The arm redirects before closing the gripper. The front view shows the change in trajectory and the wrist view shows the grasp.

## Try a mid-motion switch on CPU

From the source directory, run the example with Python 3.10 or newer. It uses only the standard library.

```bash
./run.sh demo
```

The [example](examples/interrupt.py) scripts a model stream and a single-axis arm. It uses the actual parser, action queue, cancellation logic and event log. The first stream is still open when the arm starts moving. Halfway to the red target, a new instruction changes its destination.

```text
goal.started      Hover over red
  arm             y = -0.060 m
goal.preempted    Hover over red -> Hover over blue
goal.started      Hover over blue
  arm             y = +0.140 m
goal.finished     Hover over blue completed
```

This excerpt omits intermediate positions. Inspect `outputs/demo/<session>/events.jsonl` to see how token fragments, commands and motion results interleave.

## How full-duplex inference works

| Capability | What happens during a run |
| --- | --- |
| **Streaming Inference** | In primitive mode the parser dispatches each complete action line while the model continues generating the rest of the response. |
| **Asynchronous Execution** | The control loop keeps stepping during inference. In delta mode each new target can update a motion already in progress. |
| **Real-Time Preemption** | A new goal interrupts the model turn and replaces pending actions. The UR5 controller holds the measured pose on the next control tick and preserves the gripper command. |
| **Dual-Mode Reasoning** | `FAST_ACTION` streams commands. `LOW_THINK_REFLECT` checks fresh observations and returns a structured completion decision or a revised plan. |
| **Continuous Visual Feedback** | The reference adapter captures front and wrist RGB images with robot state from the same tick. The agent samples these observations as it runs. |

The [runtime](duplex_rua/runtime.py) owns the goal, the command stream and the event history. The [model and motion interfaces](duplex_rua/interfaces.py) let you replace either side. The included prompts, motion limits and pixel reference planes are calibrated for the UR5 examples.

## Use the Python package

```bash
python -m pip install .
```

The wheel contains the inference framework and HTTP dashboard. Use the source checkout for the examples, tests and simulation assets. Inside an async application with a motion adapter and a model client, you can switch goals mid-motion.

```python
from duplex_rua import RuaRuntime

async def redirect(arm, model, halfway):
    runtime = RuaRuntime(arm, model)
    await runtime.start()
    try:
        await runtime.switch_command("Hover over red")
        await halfway.wait()  # An event from your arm or application
        return await runtime.switch_command("Hover over blue", wait=True)
    finally:
        await runtime.stop_current()
        await model.aclose()
```

See [Runtime & API](docs/runtime.md) for the stream format, adapter contracts, HTTP commands and timing definitions.

## UR5 reference experiments

The reference implementation uses Isaac Lab, PhysX, a UR5 and a Robotiq 2F-85. It targets a 30 Hz control loop with 120 Hz physics. Model updates run at their own cadence. Rendering and machine load affect the measured real-time factor.

| Experiment | Default control | What to observe |
| --- | --- | --- |
| Cube stacking | `primitive` | Switch tasks on approach, after grasp or after a configured delay. |
| Conveyor picking | `delta` | Use six-axis corrections to intercept a moving cube and release it in the drop zone. |

![The UR5 tracks a moving green cube, picks it from the belt and releases it in the marked zone.](docs/previews/conveyor.webp)

After [setting up Isaac Lab and a vision-capable model](docs/isaac.md), run one scene at a time.

```bash
./run.sh assets
./run.sh check
./run.sh rua --headless --scene stack
./run.sh rua --headless --scene conveyor --belt-speed 0.03
```

Open [the local dashboard](http://127.0.0.1:8770) to send goals, interrupt motion and follow both cameras. For a scripted physics baseline without a model provider, use `./run.sh stack --headless --no-randomize --order red,green,blue --demo`.

The animations are excerpts from recorded simulation runs. Simulator object poses support scoring and experiment triggers. The RUA model receives camera images and robot state. The separate manual control API on port 8765 also exposes object poses.

## Scope and licensing

This is a research framework with a simulation reference implementation. Physical robot deployment requires a hardware adapter, calibration and independent safety controls. The local HTTP servers have no authentication. Keep them on loopback and review what data the selected model provider receives.

Original code is released under the [BSD 3-Clause License](LICENSE). [Third-party notices](THIRD_PARTY.md) cover the workcell code and assets. Robot model files are fetched separately from NVIDIA.
