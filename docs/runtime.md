# DuplexRUA runtime

[English](../README.md) · [简体中文](../README.zh-CN.md) · [UR5 experiments](isaac.md)

A goal is an interruptible unit of work. The caller can send the next one while the model is streaming or while a movement is underway. The [CPU example](../examples/interrupt.py) demonstrates both conditions in one switch.

```mermaid
sequenceDiagram
    actor User
    participant R as RuaRuntime
    participant M as Model
    participant A as Motion backend
    User->>R: Hover over red
    R->>M: Goal, observation and pose
    M-->>R: First complete action line
    R->>A: Submit motion
    par Continue observing
        A-->>R: RGB frames and robot state
    and Continue streaming
        M-->>R: More action fragments
    end
    User->>R: Hover over blue
    R->>A: Preempt pending and active motion
    R->>M: Interrupt current turn
    A-->>R: Current pose and fresh observation
    R->>M: New goal and interruption context
    M-->>R: Revised action
    R->>A: Submit replacement motion
```

## Execution and reasoning

A call to `switch_command` creates an incrementing goal ID (`epoch`). It normally returns as soon as the new task starts. Pass `wait=True` to await the result. On replacement, the runtime signals the motion backend, interrupts the current model turn, cancels the previous task and starts a new one. The UR5 adapter processes a stop on its next control tick. It maintains the last gripper command and holds the measured pose until a new target arrives.

### Control modes

Use [the same stacking task](https://zk-yue.github.io/DuplexRUA/#experiments) to compare the two paths. Select one with `--control-mode` at launch. The Isaac launcher defaults to `primitive` for stacking and `delta` for the conveyor. When constructing `RuaRuntimeConfig` directly, the default is always `primitive`.

| Control mode | How commands reach the arm |
| --- | --- |
| `primitive` | The [line parser](../duplex_rua/parser.py) buffers partial tokens. A worker executes complete commands in order while the remaining response streams in. A failed motion discards later commands in that batch. |
| `delta` | Each update selects one action. A new six-axis target can supersede a movement that is still in progress. A `grip` or `done` command waits for the previous motion to reach its target. |

Run `./run.sh demo --compare` for a scripted comparison on CPU. In one primitive turn the arm receives absolute Y targets of 8 cm and 14 cm. It reaches 8 cm first. In delta mode the next turn sees the arm at 4 cm and requests +10 cm, replacing the 8 cm target in flight. This update keeps the same goal ID. A new user instruction would instead start a new goal.

The [delta loop](../duplex_rua/runtime.py#L1424) computes translation from the pose paired with the image. If the arm has already travelled beyond the requested position along that axis during inference, it holds the live position on that axis. A zero increment also holds the live position. Each update is a target for the controller, which can take multiple ticks to get there.

### Reasoning stages

Both control modes use fast action generation and slower visual verification. `FAST_ACTION` produces plain text. `LOW_THINK_REFLECT` returns a [JSON decision](../duplex_rua/reflection.py) containing `task_completed`, `should_continue`, `next_action_plan` and `reason`. A `done` action normally triggers a fresh check. Primitive mode also requests reflection after a failure, escalation or a burst of steps.

Examples of model output for a primitive turn and a separate delta turn follow. Pixel coordinates depend on the camera and object positions.

```text
pick_pixel 423 281 plane=top
place_pixel 327 281 plane=top
```

```text
move_delta 0.010 -0.020 -0.035 0 0 5
```

The delta components are XYZ in metres followed by roll, pitch and yaw in degrees. The reference controller limits each model update to ±0.12 m and ±20° per axis. Issue `grip grasp` or `grip open` separately.

## Connect a backend

The installable [duplex_rua](../duplex_rua/) package runs on Python 3.10+ without Isaac Lab. The base runtime uses the standard library. Install `python -m pip install '.[deepseek]'` for the HTTP model client.

- Implement [RuaLLM](../duplex_rua/interfaces.py) to stream text fragments, return a `RuaReflection`, cancel a live request, reset context and close the client. The supplied [HTTP](../duplex_rua/deepseek_client.py) and [Codex app-server](../duplex_rua/codex_client.py) clients show both transports.
- Implement [PreemptibleSim](../duplex_rua/interfaces.py) for motion. Submit commands without blocking the event loop. Return futures that resolve with `ok`, `reached`, `preempted` and `steps_taken`. Resolve superseded requests promptly so callers can stop waiting.
- Pair image bytes and pose at capture time in [RuaFrameBundle](../duplex_rua/types.py). Publish snapshots from the control thread. Keep object ground truth in `get_benchmark_eval` for scoring and experiment triggers.
- Adapt the [prompts](../duplex_rua/prompts.py), [command bounds](../duplex_rua/commands.py), task-specific actions and verification criteria in [runtime.py](../duplex_rua/runtime.py) for a new task. The supplied calibration, units and gripper presets assume the reference workcell.

The [Isaac launcher](../isaac/run_rua.py) runs a physics loop on the main thread and an asyncio loop for the runtime. A separate worker encodes JPEG images. This design keeps simulation time advancing while a model request is in flight.

## Local HTTP and event stream

The default address is `http://127.0.0.1:8770`. Start the [reference server](isaac.md) and run the following commands in another terminal. The first command streams until interrupted.

```bash
curl -N http://127.0.0.1:8770/api/events
```

```bash
url=http://127.0.0.1:8770/api/rua
curl -H 'Content-Type: application/json' -d '{"command":"Stack red on green"}' "$url/command"
curl -H 'Content-Type: application/json' -d '{"command":"Stack blue on green"}' "$url/command"
curl -H 'Content-Type: application/json' -d '{}' "$url/stop"
```

| Endpoint | Result or request |
| --- | --- |
| `GET /api/health` | Model, state and measured real-time factor |
| `GET /api/state` | Active goal, robot state, recent events, benchmark and timing |
| `GET /api/events` | Server-sent events starting with a status snapshot |
| `GET /api/camera/{d435,wrist}.jpg` | Latest front or wrist image. Append `_vlm` to the camera name for the annotated view. |
| `POST /api/rua/command` | A JSON object with a nonempty `command` string and optional `source` |
| `POST /api/rua/stop` | Interrupt the current goal and scheduled switch scenario |
| `POST /api/rua/reset` | Reset the experiment with optional `seed` and `randomize_cubes` |
| `POST /api/rua/scenario` | Set `initial_goal`, `switched_goal`, `trigger` and optional `delay_s` |
| `POST /api/rua/conveyor` | Set `running` and/or signed `speed` in metres per second |

## Read a run

Each session writes `history.txt`, `events.jsonl` and any captured frames under `outputs/rua_runs/`. Read the events in order and group actions by `epoch`. The dashboard and logs may contain prompts, frames and local paths. Review them before sharing.

| Metric | Interpretation |
| --- | --- |
| `preempt_ms` | Wall time spent in runtime cancellation, including the model interrupt. Measure physical stopping and the first action on a new goal separately. |
| `first_action_latency_ms` | Wall time from goal setup to dispatch of the first motion command |
| `avg_vlm_ttft_ms` | Mean time to the first generated token across sampled action turns |
| `realtime_factor` | Simulation step duration divided by measured wall-clock time per step. Values below 1 indicate slower-than-wall-clock simulation. |
| `time_to_grasp_s`, `time_to_complete_s` | Simulation time to the first observed grasp and task completion in sampled benchmark checks |

Model completion and simulation success are separate signals. Check the report's `benchmark.goal_eval.completed` when comparing trials.
