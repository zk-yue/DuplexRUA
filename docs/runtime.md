# DuplexRUA runtime

[English](../README.md) · [简体中文](../README.zh-CN.md) · [UR5 experiments](isaac.md)

A goal is an interruptible unit of work. The caller can send the next one while the model is streaming or while a movement is underway. The [CPU example](../examples/interrupt.py) demonstrates both conditions in one switch. The [interactive guide](https://zk-yue.github.io/DuplexRUA/#inference) shows how parallel planning, System 0 and spatial observations fit into the loop.

```mermaid
sequenceDiagram
    actor User
    participant R as RuaRuntime
    participant U as Task understanding
    participant M as Fast controller
    participant P as Visual planner
    participant A as Motion backend
    User->>R: Hover over red
    opt Initial task understanding
        opt Conveyor replay
            R->>A: Hold arm and run belt for one full traversal
            A-->>R: Time-ordered views, belt paused at end
        end
        R->>U: Goal and time-ordered camera samples
        Note over R,U: Wait for summary unless a brief timeout is set
        U-->>R: Visual hypotheses for this goal
        opt Conveyor replay
            R->>A: Restore and validate opening layout, then restart belt
        end
    end
    par Independent inference
        R->>M: Goal, fresh observation, pose and available strategy
    and
        R->>P: Goal, fresh observation, recent commands and available summary
    end
    M-->>R: First complete action line
    R->>A: Submit motion
    par Continue observing
        A-->>R: RGB frames and robot state
    and Continue streaming
        M-->>R: More action fragments
    end
    P-->>R: Publish visual advice
    R->>M: Next observation and available advice
    User->>R: Hover over blue
    R->>A: Preempt pending and active motion
    R->>M: Interrupt current turn
    R->>P: Cancel old plan and discard advice
    opt Initial task understanding
        R->>U: Discard old summary and sample again for blue
    end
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

### Delta control

The [delta loop](../duplex_rua/runtime.py) takes one six-axis increment or gripper decision per turn. The Isaac adapter exposes `project_front(xyz)` using its calibrated camera. For each fast observation the runtime projects the tool's measured XY at heights of 0, 5 and 10 cm. These are reference points for parallax. The model estimates object height, location and motion from the images. Other adapters can omit the projector.

With a synchronized front image and measured pose, an adapter that implements `unproject_front(u, v, plane_z=height)` also enables `image_delta`. The model supplies a point on the 640×480 front view and its estimated world height H in metres. The final argument determines the vertical movement. The [delta parser](../duplex_rua/delta.py) accepts `0 ≤ U < 640`, `0 ≤ V < 480` and `0 ≤ H ≤ 0.34` m. The `center` form requires H ≥ 0.02 m. An explicit vertical increment must be between −0.25 m and +0.25 m before step limiting. The command works without a depth stream.

| Example | Requested movement |
| --- | --- |
| `image_delta 300 250 0.05 center` | Move one step toward the estimated 3D point. The vertical increment is H minus the observed pad midpoint height. H must be within the vertical workspace. A closing command disables this form until the gripper reopens. |
| `image_delta 300 250 0.05 -0.01` | Align XY with the point at H and descend 1 cm, independently of H. A vertical increment of 0 keeps the current height. |

The runtime back-projects the pixel onto the plane at H, subtracts the observed tool XY and sends the resulting XYZ increment through the same step limiter as `move_delta`. The model must request the next motion and any grip separately. An inaccurate H can shift the projected XY. The user goal and image content never enter the projection function.

For up to six turns, the model sees its latest selected pixel and height alongside the new views. This keeps a reference available during a vertical approach even when earlier images leave the history window. With the gripper open it also sees the signed height difference between that estimate and the measured pad midpoint. A closed gripper may carry an object below the pads, so the prompt omits this difference during transport. The model decides whether to keep or update the point. The runtime never replays a movement from this reference.

The [step limiter](../duplex_rua/delta.py) subtracts travel since the image was captured **before** limiting the remaining distance. For example, if a point was 20 cm away and the tool advanced 12 cm during inference, the next step can cover the remaining 8 cm. A zero increment or a target already passed holds the live position on that axis. Opposite travel cannot increase the requested magnitude. Each X or Y reversal halves the preceding step magnitude to set a cap, with a 10 mm floor on the cap and the configured maximum as a hard ceiling. Smaller requests stay small. Each further same-direction update doubles the cap up to the maximum. Z and rotation retain their own limits. A gripper action, return home or new goal clears the reference and reversal history.

If the model requests a grip or completion while a shortened move is still settling, the loop waits for the move and requests another observation before acting. It stops if this fresh view is unavailable. Failed moves still require a successful correction. Compare `action.emit.image_target` (U, V, H when present) and `requested_xyz` with the travel submitted from the live pose in `args.dx`, `args.dy`, `args.dz` and the `limited` flag. Use measured poses to check actual travel.

Two successive submissions of at least 5 mm along the same signed axis trigger a progress check. After at least 0.3 simulation seconds from the first submission, less than 2 mm of progress in that direction signals a possible obstruction. On the next valid turn the controller stops the current movement, preserves the gripper command and emits `action.result` with `error=delta_stalled`. It rejects further pushes, grip and completion requests until a correction produces at least 2 mm of measured travel away from the obstruction or sideways. A zero step or rotation alone cannot clear the stop. This check uses measured tool positions and cannot certify contact or grasp success.

The Isaac launcher enables bounded DeepSeek history for Delta. Including the current turn, the fast session grows from three to five observations and the planner from two to four before discarding the oldest complete pairs. Earlier requests keep the timed pose, camera views and corresponding reply. The system instructions and current request stay intact. This bounds the number of turns. The exact token count varies. Codex manages its own context.

Within each goal, the runtime remembers when the gripper last switched between closing and opening. After closing, it reports the tool's measured rise. At 40 mm of rise the prompt asks the model to distinguish a carried object from one left behind. Once the tool has risen that far and descended at least 15 mm from its observed peak, the prompt asks the model to check alignment and support before release. These thresholds only change the question asked of the model. The model must confirm the grasp and support visually and issue the gripper command itself. After opening, the reminder asks it to check the result before another attempt.

### What the model sees

The [Isaac launcher](../isaac/run_rua.py) calls [`system_prompt_for_mode(control_mode)`](../duplex_rua/prompts.py) for both model providers. At a fixed control mode, stacking and conveyor picking use identical instructions. Each mode has its own action vocabulary and control guidance. The runtime supplies the current goal, front and wrist images, capture time, robot pose, gripper state and recent feedback. A goal switch tells the agent to discard its previous plan. The caller's `source`, benchmark results and simulator object poses stay outside these prompts.

Both camera markers project the point `(tcp_x, tcp_y, 0)` regardless of the scene or finger opening. Elevated surfaces have parallax. For pixel commands, `plane=H` is the estimated world height in metres of the point seen in the front image. The separate `z=Z` sets the tool height. The parser still accepts named planes such as `top` in older recordings.

The model must infer target motion, timing and completion from observations and the goal. The executor still applies workcell limits, including the conveyor height floor. Pixel primitives retain calibrated default heights and trajectories. Use `delta` to study direct pose decisions without these macros.

### Spatial observations

An adapter can attach a [`RuaSpatialFrame`](../duplex_rua/types.py) to `RuaFrameBundle.spatial` and expose its mode as `sim.spatial_mode`. The default RGB path requires neither. The [Isaac adapter](../isaac/rua/realtime_sim.py) copies front RGB, wrist RGB and optional front depth together. After the same transfer completes, the encoder publishes one sequence number, pose and timestamp for all views. It refreshes the fixed front camera calibration on scene reset.

| `--spatial-mode` | Inputs for execution, parallel planning and verification |
| --- | --- |
| `rgb` | Front RGB, wrist RGB |
| `depth` | Both RGB views, then optical depth aligned to front pixels. Blue to red spans 0.20–1.20 m. |
| `cloud` | Both RGB views, then an orthographic map of the highest visible world Z in each cell. Blue to red spans 0–0.35 m. X increases down from 0.10 to 0.80 m and Y increases right from −0.50 to +0.50 m. |

The spatial modes use the same measurement. The third JPEG changes its representation. Raw floating-point coordinates and metric PNGs stay local. Colors saturate outside the preview range. Black means unknown and includes holes from occlusion and reprojection. A visible point can belong to the gripper or to a surface above the intended grasp centre. Pixel commands still use the **front RGB** grid and the model's chosen height. System 0 retains its timed RGB sequence and image order.

The [projection](../isaac/rua/spatial.py) uses Isaac's `distance_to_image_plane` in metres. For pixel column `u`, row `v` and optical depth `d`, compute `p_camera = d * inv(K) @ [u, v, 1]` and `p_world = R @ p_camera + t`. The ray has unit optical Z. The camera-to-world transform comes from `pos_w` and `quat_w_ros` in WXYZ order. Camera axes point right, down and forward. World Z points up.

For either spatial mode, call `bundle.spatial.sample(u, v)` to get `depth_m` and `xyz_m`. An invalid reading gives two null values. The Isaac frame also exposes `depth_m[v, u]` and `xyz_m[v, u]` as float32 arrays with NaN for unknown points. The [history store](../duplex_rua/history.py) records the preview, a 16-bit millimetre PNG (zero for missing samples) and matching calibration JSON per observed sequence. Full-resolution XYZRGB PLY is generated on request.

### Initial task understanding

System 0 is an optional, one-shot observation step for both control modes. Pass an independent [`RuaUnderstanding`](../duplex_rua/interfaces.py) as `understanding=` to `RuaRuntime`. Its `understand(prompt_text, image_paths)` method returns a frozen [`TaskContext`](../duplex_rua/types.py). The [launcher](../isaac/run_rua.py) creates an isolated session with [observation instructions](../duplex_rua/prompts.py). You can enable it with or without the parallel planner.

#### Capture and motion are independent

With `understanding_mode="auto"` the runtime asks the adapter at the start of each manipulation goal whether a complete observation pass is available. A simulator opts in with `can_replay_observation()` and `submit_observation_pass(phase)`. Other adapters use a brief clip. A positive wait budget in auto mode also selects the clip. The Isaac adapter offers a full pass when its conveyor can traverse a full length. The observer receives images, timestamps, the goal and measured robot state. The adapter keeps scene metadata, object poses and scoring private.

The observer uses one system prompt for both capture methods. It identifies the next interaction target separately from its support, the surroundings and the eventual destination. For a clip it classifies the last observed phase. For a replay it classifies the opening phase because execution restarts there. In both modes the fast controller and planner check the hypothesis against new views. They reassess on contact, occlusion, a target switch or a change of support or motion.

| `TaskContext.motion_state` | Visual evidence | Response |
| --- | --- | --- |
| `stationary` | Position stays fixed against stable landmarks | Check geometry, clearance and support. Use zero lead while stationary. |
| `steady` | Consistent displacement over timed views | Estimate a contact position only while the same motion still fits. |
| `changing` | Speed, direction or support changes | Maintain clearance and observe the transition again. |
| `unknown` | Identity, position or timing is unclear | Get fresh views to resolve the ambiguity before committing. |

The summary has seven descriptive strings and the `motion_state` label. Older seven-field responses default to `unknown`. The runtime selects advice by this label and the age of the estimate. It never parses movement instructions or pixel offsets from the text. Each role receives the summary at most once per goal.

#### Complete observation and replay

To require a full pass, use `RuaRuntimeConfig(scene="conveyor", understanding_mode="replay")` with a repeatable simulator implementing `submit_observation_pass(phase)`. The older `submit_conveyor_pass(phase)` remains supported. The [Isaac adapter](../isaac/rua/realtime_sim.py) handles each phase on its physics thread. Only use replay with a repeatable simulation.

1. **Observe.** The adapter restores the opening layout, keeps the open gripper and arm at home and advances one belt length at the selected signed speed. This bounds the observation even when objects loop. The sampler requests 13 front views spaced in simulation time, including the beginning and end. Two wrist views from the first and middle captures follow them in the request. The model receives timestamped images, the user goal and measured robot state. The simulator handles timing and restoration privately.
2. **Analyze.** The belt pauses. The observer receives the entire sequence in a single request. There is no application deadline for thinking. A stop, replacement goal or scene reset cancels the pass. Missing samples, a rejected reset or a failed analysis stop the experiment before execution. Camera and connection failures are still errors.
3. **Execute.** The adapter restores the same opening arrangement and belt speed, discards old camera buffers and restarts the belt. Only now do the controllers receive fresh images. Each receives the summary once. The fast session gets strategy, motion trend, risks and uncertainties. The planner also gets the goal, scene and success criteria. The trend is labeled as evidence from a previous pass. Live observations take priority over prior predictions. No command or emergency stop comes directly from System 0.

Between passes the Isaac adapter rebuilds the PhysX scene before restoring the saved layout. Restoring poses alone can leave the tabletop unable to support released objects. This reset adds wall time outside the two passes. Before either pass the adapter checks the tool and each object's position and orientation against the saved starting poses. If settling moves a body by more than 0.1 mm or about 0.1°, the adapter rebuilds the scene and retries the reset once. A second mismatch aborts the trial. The model never receives these measurements.

#### How to use the strategy

The observer compares direct action with a fresh visual check before commitment. It reports geometry, motion, preferred strategy, failure signs, recovery, success checks and unresolved assumptions in one response.

For replay, distinguish two time intervals. Elapsed time since restart identifies the possible motion phase. Only the interval from the **latest frame to expected contact** determines how far ahead to aim. This includes inference, travel and closure. For instance, a target moving at −4 px per simulation second would shift left by 3 px in 0.75 simulation seconds. The observer's example delays illustrate the calculation. They do not measure controller latency. If the target is stationary or motion is ambiguous, the observer should omit offsets. Contact, a direction change or a change of support invalidates the previous estimate.

The [summary handoff](../duplex_rua/prompts.py) ends with advice for the current motion state and role.

- **Primitive** receives a rough two-simulation-second reference for a full initial reach from rest only when motion is steady and the forecast remains usable. This is a prompt assumption for the reference arm. It adds no sleep or automatic pixel offset. For a direct moving grasp the model combines the predicted displacement with the current front view, projects the object centre using its estimated height and leaves the optional grasp height to the calibrated primitive. If uncertain, it can approach with clearance and get a new observation.
- **Delta** updates the approach from each new view and checks finger alignment before closure. It receives no fixed reach duration.
- **Planner** checks for the earliest visible mismatch and describes a correction using front pixels or named world axes. In the reference setup a horizontal move to the right corresponds to positive Y.

The observer and the two controllers each retain a separate session. The handoff guides the models without enforcing an action sequence. Check measured image-to-contact times before using the same timing reference with a different arm or model.

#### Brief observation

1. On a new goal the [sampler](../duplex_rua/understanding.py) requests fresh front images at offsets of 0, 0.4 and 0.8 seconds, followed in the request by the wrist image from the last capture. The offsets span `RuaRuntimeConfig.understanding_window_s`. Actual capture times, measured arm pose and gripper state accompany the views. The conveyor starts before sampling for manipulation goals. The arm receives no new action during the wait.
2. By default `understanding_timeout_s=None` waits for the response. Setting a positive budget such as 2 seconds limits the wait including sampling and analysis. An unfinished clip is discarded at the deadline. In bounded mode a request already running can publish until 8 seconds after its last frame. Invalid frames, malformed JSON and analysis failures allow brief mode to proceed without a summary. Each controller requests fresh views. These limits use wall time.
3. Both roles receive `motion_state`, `strategy`, `risks`, `uncertainty` and, when fresh, `motion`. The planner also gets `goal`, `scene` and `success`. At a frame age of 2 seconds or more the runtime omits `motion` and withholds forecasting advice. The motion label describes the earlier observation. The controllers must verify static alignment or re-estimate any movement from new views. Session history can retain the text. It cannot dispatch actions, declare success, request an emergency stop or modify an existing queue.
4. Stop, reset, replacement and goal completion invalidate pending replies. Each new goal starts with a clean summary and, when enabled, clean model sessions. If the action session itself cannot be reset within the budget, the runtime stops with `controller_reset_failed` to prevent commands based on the old goal.

#### Observation telemetry

The dashboard and `GET /api/state` expose `understanding` and cumulative `usage` by session. The action total includes verification. DeepSeek counts reported tokens including reported retries. Codex accumulates usage across ephemeral threads when the app-server supplies it. Missing counters are `null`. For a single goal compare snapshots or start a fresh process.

| Event | Evidence in `events.jsonl` |
| --- | --- |
| `understanding.started` | Goal ID and whether this is a wait-only control |
| `understanding.pass_started` | Pass number, simulator start time and nominal duration in replay mode |
| `understanding.sampled` | Ordered replay image paths and capture times before the analysis request |
| `understanding.released` | Actual `wait_ms` before the loops can begin and the release reason |
| `understanding.updated` | Validated summary, capture times in `samples`, model round trip `request_ms`, total `elapsed_ms` including sampling, and whether it arrived after release |
| `understanding.used` | Which `consumer` received the text on which `turn`, with `previous_pass` for replay or `motion_fresh` for recent motion |
| `understanding.error`, `understanding.expired` | Unusable input or response, or a missed deadline |

A late reply can reach only one loop if the other finishes in a single turn. A read confirms prompt delivery. Compare [physical outcomes and wait-only controls](isaac.md#test-initial-task-understanding) to measure any benefit.

### Parallel visual planning

Pass `planner=...` to `RuaRuntime` to run a [RuaPlanner](../duplex_rua/interfaces.py) alongside the action client. The [Isaac launcher](../isaac/run_rua.py) creates independent sessions and transports for DeepSeek or Codex. The sessions can use the same model. Use `await runtime.aclose()` to stop motion and close all transports.

- The planner takes an RGB pair, the optional [spatial view](#spatial-observations), measured pose and timing, the active goal and up to six recent commands or failures. Its own image history lets it compare views. The same planner prompt works across tasks and control modes.
- At most one planning request is in flight. Starts are at least `planner_interval_s` apart (3 seconds by default). Each fast turn reads the latest completed advice from [per-goal memory](../duplex_rua/planning.py) without waiting. Advice is optional text. It never enters the action parser. A primitive already queued can finish before the next fast turn.
- Freshness is measured from image capture. The default `planner_max_age_s` is 8 seconds, including inference. Overdue replies and superseded goals cannot publish advice or trigger a stop. A failed request leaves the fast controller running. Expired suggestions are no longer added to new prompts. Earlier turns may remain in the provider’s conversation history. Switching goals clears the memory and starts a fresh planning context.
- Primitive turns can reuse the latest advice until it expires or a new update arrives. Delta checks each update at most once against the current observation. It withholds advice aged 2 seconds or more, or when the tool has moved over 35 mm, rotated over 12° on an axis, or changed gripper command since the planner image. These extra checks leave the independent emergency stop path unchanged.
- A valid `emergency_stop: true` for the active goal preempts the motion backend, invalidates queued commands and cancels fast inference. The goal ends with `planner_stopped`. A scripted switch cannot automatically restart the arm. A new user command may start another goal. This is a software stop subject to camera, model and control-loop latency. Use independent hardware safeguards.

Inspect `GET /api/state` under `planner` or group events by `epoch` and `request_id`. `planner.started` marks a request, `planner.updated` publishes its assessment and `planner.used` identifies a fast step that received it. A read does not imply the model followed the advice. `planner.expired`, `planner.error` and `planner.stopped` identify stale observations, request failures and emergency stops respectively. The fast token timing metrics exclude planner calls.

### Action generation and verification

Both control modes use fast action generation and slower visual verification. `FAST_ACTION` produces plain text. `LOW_THINK_REFLECT` returns a [JSON decision](../duplex_rua/reflection.py) containing `task_completed`, `should_continue`, `next_action_plan` and `reason`. A `done` action normally triggers a fresh check. Primitive mode also requests reflection after a failure, escalation or a burst of steps.

If DeepSeek returns an empty verification or exhausts its output budget while reasoning, the client retries verification once on the same evidence with extra thinking disabled. No motion is replayed. Incomplete planner responses are discarded.

The action client receives the verification schema only during review. The planner uses its own JSON schema for `advice`, `emergency_stop` and `reason`. During action generation the runtime stops parsing at the first malformed line. In `primitive` mode earlier complete commands may already have run. The next observation includes their results. In `delta` mode the runtime validates the entire response before dispatching one command.

An empty or invalid action response emits `action.invalid` with `attempts` and `limit`. The next fast turn gets fresh observations and a format reminder. A valid turn resets the count. After three consecutive invalid responses by default, the runtime stops motion and finishes the goal with status `invalid_action`. Set `RuaRuntimeConfig.max_consecutive_invalid_actions` to change this limit. Retries count toward the overall step budget.

The following examples show a primitive turn and a separate delta turn. Pixel coordinates and surface heights depend on the observation.

```text
pick_pixel 423 281 plane=0.045
place_pixel 327 281 plane=0.045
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
- For a new task on the same workcell, supply a user goal and observations. Keep any task-specific scoring in the adapter. When changing hardware, update camera calibration, [command bounds](../duplex_rua/commands.py), gripper presets and the corresponding robot instructions.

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
| `GET /api/spatial?u=320&v=240` | Frame sequence, time, calibration, depth and world XYZ. Omit both pixel coordinates for metadata only. |
| `GET /api/spatial/view.jpg` | Third model image, depth or point-cloud height map |
| `GET /api/spatial/depth.png` | Front depth at millimetre precision |
| `GET /api/spatial/cloud.ply` | Binary little-endian XYZ in metres with RGB from the original front image, valid points only |
| `POST /api/rua/command` | A JSON object with a nonempty `command` string and optional `source` |
| `POST /api/rua/stop` | Interrupt the current goal and scheduled switch scenario |
| `POST /api/rua/reset` | Reset the experiment with optional `seed` and `randomize_cubes` |
| `POST /api/rua/scenario` | Set `initial_goal`, `switched_goal`, `trigger` and optional `delay_s` |
| `POST /api/rua/conveyor` | Set `running` and/or signed `speed` in metres per second |

Call `GET /api/spatial` first and pass its `seq` as a query parameter on the camera and spatial endpoints to read the same frame. The server keeps up to three requested snapshots across viewers. An expired sequence returns HTTP 409. Fetch a new sequence and retry the entire set. Spatial endpoints return HTTP 404 for RGB-only frames.

For example, with `depth` or `cloud` enabled, read the centre pixel and download its matching point cloud. The pixel query itself pins the snapshot.

```python
import json
from pathlib import Path
from urllib.request import urlopen

url = "http://127.0.0.1:8770/api/spatial"
with urlopen(f"{url}?u=320&v=240", timeout=5) as response:
    point = json.load(response)
seq = point["seq"]
print(seq, point["depth_m"], point["xyz_m"])
with urlopen(f"{url}/cloud.ply?seq={seq}", timeout=5) as response:
    Path(f"front-{seq}.ply").write_bytes(response.read())
```

## Read a run

Each session writes `history.txt`, `events.jsonl` and any captured frames under `outputs/rua_runs/`. Read the events in order and group actions by `epoch`. The dashboard and logs may contain prompts, frames and local paths. Review them before sharing.

| Metric | Interpretation |
| --- | --- |
| `preempt_ms` | Wall time spent in runtime cancellation, including the model interrupt. Measure physical stopping and the first action on a new goal separately. |
| `first_action_latency_ms` | Wall time from goal setup to dispatch of the first motion command, including observation and analysis |
| `execution_first_action_ms` | In replay, wall time from the second pass start to first motion dispatch. Grasp and completion times also start at pass two. |
| `avg_vlm_ttft_ms` | Mean time to the first generated token across sampled action turns |
| `realtime_factor` | Simulation step duration divided by measured wall-clock time per step. Values below 1 indicate slower-than-wall-clock simulation. |
| `time_to_grasp_s`, `time_to_complete_s` | Simulation time to the first observed grasp and task completion in sampled benchmark checks |

Model completion and simulation success are separate signals. Check the report's `benchmark.goal_eval.completed` when comparing trials.
