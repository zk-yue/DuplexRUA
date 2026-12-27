"""End-to-end runtime tests for short-lived, per-goal visual understanding."""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import time
from dataclasses import replace
from pathlib import Path

import pytest

from duplex_rua import (
    RuaFrameBundle,
    RuaHistoryStore,
    RuaPlan,
    RuaReflection,
    RuaRuntime,
    RuaRuntimeConfig,
    TaskContext,
)
from duplex_rua.understanding import CONTEXT_MAX_AGE_S, MOTION_MAX_AGE_S, UnderstandingState

BRIEF = TaskContext(
    goal="Identify the correct part",
    scene="Tall part on the right",
    motion="Motion to the left",
    strategy="Check the approach path",
    risks="Possible occlusion",
    success="Part fully visible",
    uncertainty="Check depth",
    motion_state="steady",
)


class Camera:
    """Frames and measured poses are distinguishable without image-processing dependencies."""

    def __init__(self):
        self.seq = 0
        self.belt_started = False
        self.preemptions = []
        self.captures = []

    def set_hud(self, *args, **kwargs):
        pass

    def preempt_motion(self, reason):
        self.preemptions.append(reason)

    def submit_conveyor_control(self, running):
        self.belt_started = running
        fut = concurrent.futures.Future()
        fut.set_result({"running": running})
        return fut

    def get_proprioception(self):
        return {"eef_pose": {"position": [0.45, 0, 0.25]}, "timing": {"sim_time_s": self.seq / 30}}

    def get_benchmark_eval(self, goal):
        return {"held_cube": "oracle", "goal_eval": {"metrics": {"target_pos": [1, 2, 3]}}}

    def get_latest_frames(self):
        self.seq += 1
        self.captures.append(self.belt_started)
        return RuaFrameBundle(
            d435_jpeg=f"front-{self.seq}".encode(),
            wrist_jpeg=f"wrist-{self.seq}".encode(),
            seq=self.seq,
            sim_time_s=self.seq / 30,
            proprio={
                "eef_pose": {"position": [0.45, self.seq / 100, 0.25]},
                "timing": {"sim_time_s": self.seq / 30},
                "hidden": "oracle",
            },
        )

    def request_fresh_frames(self, timeout_s):
        return self.get_latest_frames()

    def submit_reset(self, **kwargs):
        fut = concurrent.futures.Future()
        fut.set_result(None)
        return fut


class Client:
    model = "scripted"
    last_ttft_ms = 1.0

    def __init__(self):
        self.prompts = []
        self.resets = 0
        self.closed = False

    async def start(self):
        pass

    async def reset_thread(self):
        self.resets += 1

    async def interrupt_active_turn(self):
        return True

    async def aclose(self):
        self.closed = True

    def record(self, prompt, paths):
        self.prompts.append((prompt, [Path(p).read_bytes() for p in paths]))

    async def understand(self, prompt_text, image_paths):
        self.record(prompt_text, image_paths)
        return BRIEF

    async def plan(self, prompt_text, image_paths):
        self.record(prompt_text, image_paths)
        return RuaPlan("Inspect both views.")

    async def stream_fast_action(self, prompt_text, image_paths):
        self.record(prompt_text, image_paths)
        yield "done"


def make_runtime(tmp_path, *, fast=None, planner=None, analyzer=None, camera=None, **options):
    cfg = {
        "reflect_on_done": False,
        "post_action_settle_s": 0,
        "understanding_window_s": 0.015,
        "understanding_timeout_s": 0.4,
        "planner_interval_s": 0.02,
    }
    return RuaRuntime(
        camera or Camera(),
        fast or Client(),
        planner=planner,
        understanding=analyzer,
        cfg=RuaRuntimeConfig(**(cfg | options)),
        history=RuaHistoryStore(runs_dir=tmp_path),
    )


@pytest.mark.parametrize("mode", ["primitive", "delta"])
@pytest.mark.parametrize("spatial_mode", ["depth", "cloud"])
def test_optional_spatial_view_only_reaches_execution_clients(tmp_path, mode, spatial_mode):
    class Spatial:
        mode = spatial_mode
        view_description = f"Image 3: {spatial_mode}"

        def __init__(self, seq):
            self.view_jpeg = f"preview-{seq}".encode()

        def depth_png(self):
            return b"private-depth"

        def metadata(self):
            return {"test": "private-calibration"}

    class Aligned(Camera):
        def get_latest_frames(self):
            bundle = super().get_latest_frames()
            return replace(bundle, spatial=Spatial(bundle.seq))

    async def run():
        planned = asyncio.Event()

        class Fast(Client):
            async def stream_fast_action(self, prompt_text, image_paths):
                self.record(prompt_text, image_paths)
                await planned.wait()
                yield "done"

            async def reflect_low_thinking(self, prompt_text, image_paths):
                self.record(prompt_text, image_paths)
                return RuaReflection(True, False, "", "Verified")

        camera = Aligned()
        camera.spatial_mode = spatial_mode
        fast, planner, observer = Fast(), Client(), Client()
        rt = make_runtime(
            tmp_path,
            fast=fast,
            planner=planner,
            analyzer=observer,
            camera=camera,
            control_mode=mode,
            reflect_on_done=True,
        )
        rt.on_event(lambda e: planned.set() if e.kind == "planner.updated" else None)
        await rt.start()
        try:
            result = await rt.switch_command("Inspect the work area", wait=True)
            assert result["status"] == "completed" and rt.status()["spatial_mode"] == spatial_mode
            [(opening, images)] = observer.prompts
            assert images == [b"front-1", b"front-2", b"front-3", b"wrist-3"]
            assert Spatial.view_description not in opening
            assert len(fast.prompts) == 2 and planner.prompts
            for prompt, views in fast.prompts + planner.prompts:
                assert Spatial.view_description in prompt
                assert all(word not in prompt for word in ("oracle", "private-calibration", "target_pos"))
                seq = views[0].split(b"-")[-1]
                assert views == [camera + seq for camera in (b"front-", b"wrist-", b"preview-")]
        finally:
            await rt.aclose()

    asyncio.run(asyncio.wait_for(run(), timeout=2))


@pytest.mark.parametrize("mode", ["primitive", "delta"])
@pytest.mark.parametrize("scene", ["stack", "conveyor"])
def test_one_clip_before_either_controller_with_independent_fresh_views(tmp_path, mode, scene):
    async def run():
        planned = asyncio.Event()

        class Fast(Client):
            async def stream_fast_action(self, prompt_text, image_paths):
                self.record(prompt_text, image_paths)
                await planned.wait()
                yield "done"

        fast, slow, analyzer = Fast(), Client(), Client()
        rt = make_runtime(
            tmp_path, fast=fast, planner=slow, analyzer=analyzer, control_mode=mode, scene=scene
        )
        events = []

        def record(event):
            events.append(event.kind)
            if event.kind == "planner.updated":
                planned.set()

        rt.on_event(record)
        await rt.start()
        result = await rt.switch_command("Inspect the work area", source="private_origin", wait=True)
        assert result["status"] == "completed"
        [(prompt, frames)] = analyzer.prompts
        assert frames == [b"front-1", b"front-2", b"front-3", b"wrist-3"]
        assert all(f"0.0{i}00" in prompt for i in range(1, 4))
        assert "Inspect the work area" in prompt
        assert all(
            k not in prompt for k in ["private_origin", "oracle", "held_cube", "target_pos", "belt_speed"]
        )
        assert rt.sim.captures[:3] == [scene == "conveyor"] * 3
        for client in [fast, slow]:
            message, images = client.prompts[0]
            assert BRIEF.strategy in message and BRIEF.motion in message
            assert len(images) == 2 and not set(images).intersection(frames)
        assert BRIEF.scene not in fast.prompts[0][0]
        assert all(value in slow.prompts[0][0] for value in BRIEF.to_dict().values())
        assert (
            events.index("understanding.updated")
            < events.index("understanding.released")
            < events.index("understanding.used")
        )
        snapshot = rt.status()["understanding"]
        assert snapshot["state"] == "ready" and snapshot["fast_reads"] == snapshot["planner_reads"] == 1
        assert snapshot["context"] == BRIEF.to_dict()
        records = [json.loads(row) for row in rt.history.events_path.read_text().splitlines()]
        [update] = [event for event in records if event["kind"] == "understanding.updated"]
        assert [s["seq"] for s in update["samples"]] == [1, 2, 3]
        assert [s["sim_time_s"] for s in update["samples"]] == [i / 30 for i in (1, 2, 3)]
        assert update["samples"][0]["wall_ts"] < update["samples"][2]["wall_ts"]
        assert 0 <= update["request_ms"] < update["elapsed_ms"]
        await rt.aclose()
        assert fast.closed and slow.closed and analyzer.closed

    asyncio.run(asyncio.wait_for(run(), timeout=2))


@pytest.mark.parametrize("mode", ["primitive", "delta"])
def test_late_advice_only_enters_next_request_without_blocking_either_controller(tmp_path, mode):
    async def run():
        fast_started, planner_started, published, consumed = (asyncio.Event() for _ in range(4))

        class Late(Client):
            async def understand(self, prompt_text, image_paths):
                await fast_started.wait()
                await planner_started.wait()
                return BRIEF

        class Slow(Client):
            async def plan(self, prompt_text, image_paths):
                self.record(prompt_text, image_paths)
                planner_started.set()
                if BRIEF.strategy in prompt_text:
                    consumed.set()
                return RuaPlan("")

        class Fast(Client):
            async def stream_fast_action(self, prompt_text, image_paths):
                self.record(prompt_text, image_paths)
                fast_started.set()
                await published.wait()
                await consumed.wait()
                yield "wait 1" if len(self.prompts) < 3 else "done"

        fast, slow = Fast(), Slow()
        rt = make_runtime(
            tmp_path, fast=fast, planner=slow, analyzer=Late(), control_mode=mode, understanding_timeout_s=0.1
        )
        rt.on_event(lambda e: published.set() if e.kind == "understanding.updated" else None)
        await rt.start()
        res = await rt.switch_command("inspect", wait=True)
        assert res["status"] == "completed"
        assert [BRIEF.strategy in msg for msg, _ in fast.prompts] == [False, True, False]
        assert BRIEF.strategy not in slow.prompts[0][0] and consumed.is_set()
        assert rt.status()["understanding"]["state"] == "late"
        await rt.aclose()

    asyncio.run(asyncio.wait_for(run(), timeout=2))


@pytest.mark.parametrize("failure", ["stale", "missing", "duplicate", "invalid", "wrong_type", "timeout"])
def test_unusable_observations_and_analysis_fail_open_without_retries(tmp_path, failure):
    async def run():
        class BrokenCamera(Camera):
            def request_fresh_frames(self, timeout_s):
                frame = super().request_fresh_frames(timeout_s)
                if failure == "missing" and frame.seq == 1:
                    return None
                if failure == "duplicate" and frame.seq == 2:
                    frame.seq = 1
                if failure == "stale" and frame.seq == 1:
                    frame.wall_ts -= 10
                return frame

        class Bad(Client):
            async def understand(self, prompt_text, image_paths):
                self.record(prompt_text, image_paths)
                if failure == "timeout":
                    raise asyncio.TimeoutError()
                if failure == "wrong_type":
                    return {"strategy": "unvalidated response"}
                raise ValueError("private provider details")

        fast, model = Client(), Bad()
        rt = make_runtime(tmp_path, fast=fast, analyzer=model, camera=BrokenCamera())
        await rt.start()
        assert (await rt.switch_command("inspect", wait=True))["status"] == "completed"
        assert len(model.prompts) == int(failure in ("invalid", "wrong_type", "timeout"))
        assert rt.status()["understanding"]["state"] == ("expired" if failure == "timeout" else "error")
        assert BRIEF.strategy not in fast.prompts[0][0]
        assert "private provider" not in rt.history.events_path.read_text()
        await rt.aclose()

    asyncio.run(asyncio.wait_for(run(), timeout=2))


def test_control_wait_is_measured_without_an_analysis_request(tmp_path):
    async def run():
        runtime = make_runtime(tmp_path, understanding_control_wait_s=0.02)
        await runtime.start()
        await runtime.switch_command("inspect", wait=True)
        state = runtime.status()["understanding"]
        assert state["state"] == "control" and state["wait_ms"] >= 18
        assert state["context"] is None and runtime.sim.seq == 1
        await runtime.aclose()

    asyncio.run(asyncio.wait_for(run(), timeout=2))


@pytest.mark.parametrize("action", ["stop", "switch", "reset"])
def test_interruption_invalidates_a_late_provider_reply_before_any_motion(tmp_path, action):
    async def run():
        started = asyncio.Event()

        class SlowReply(Client):
            async def understand(self, prompt_text, image_paths):
                if "old instruction" in prompt_text:
                    started.set()
                    try:
                        await asyncio.Future()
                    except asyncio.CancelledError:
                        return BRIEF
                return TaskContext("new", "new", "new", "new", "new", "new", "new")

        fast, analyzer = Client(), SlowReply()
        rt = make_runtime(tmp_path, fast=fast, analyzer=analyzer)
        await rt.start()
        old = asyncio.create_task(rt.switch_command("old instruction", wait=True))
        await started.wait()
        if action == "switch":
            result = await rt.switch_command("new instruction", wait=True)
            assert result["status"] == "completed" and analyzer.resets == 1
            assert len(fast.prompts) == 1 and BRIEF.strategy not in fast.prompts[0][0]
        elif action == "stop":
            await rt.stop_current()
        else:
            await rt.reset_scene()
            assert analyzer.resets == 1
        assert (await old)["status"] == "preempted"
        if action != "switch":
            assert not fast.prompts and not rt.status()["understanding"]["context"]
        events = [json.loads(row) for row in rt.history.events_path.read_text().splitlines()]
        assert not [
            ev
            for ev in events
            if ev.get("epoch") == 1 and ev["kind"] in ("understanding.updated", "action.emit")
        ]
        await rt.aclose()

    asyncio.run(asyncio.wait_for(run(), timeout=2))


def test_history_reset_after_a_completed_goal_and_timed_out_sampling(tmp_path):
    async def run():
        fast, planner, analyzer = Client(), Client(), Client()
        runtime = make_runtime(tmp_path, fast=fast, planner=planner, analyzer=analyzer)
        await runtime.start()
        await runtime.switch_command("first", wait=True)
        runtime.cfg.understanding_timeout_s = 0.02
        runtime.cfg.understanding_window_s = 1
        await runtime.switch_command("second", wait=True)
        assert fast.resets == 1 and len(analyzer.prompts) == 1
        assert BRIEF.strategy not in fast.prompts[-1][0]
        assert runtime.status()["understanding"]["state"] == "expired"
        await runtime.aclose()

    asyncio.run(asyncio.wait_for(run(), timeout=2))


@pytest.mark.parametrize("failure", ["hang", "raise"])
def test_controller_reset_cannot_block_or_reuse_a_previous_goal(tmp_path, failure):
    async def run():
        release = asyncio.Event()

        class Fast(Client):
            async def reset_thread(self):
                await super().reset_thread()
                if self.resets == 1:
                    if failure == "hang":
                        await release.wait()
                    else:
                        raise RuntimeError("private reset details")

        fast = Fast()
        rt = make_runtime(tmp_path, fast=fast, analyzer=Client(), understanding_timeout_s=0.08)
        await rt.start()
        assert (await rt.switch_command("first", wait=True))["status"] == "completed"
        failed = await asyncio.wait_for(rt.switch_command("second", wait=True), 0.5)
        assert failed["status"] == "error" and failed["error"] == "controller_reset_failed"
        assert rt.status()["state"] == "idle" and len(fast.prompts) == 1
        assert rt.sim.preemptions[-1] == "controller_reset_failed"
        assert "private reset details" not in rt.history.events_path.read_text()
        if failure == "hang":
            await asyncio.wait_for(rt.reset_scene(), 0.4)
            assert fast.resets == 1
            asyncio.get_running_loop().call_later(0.01, release.set)
        assert (await rt.switch_command("third", wait=True))["status"] == "completed"
        assert fast.resets == (1 if failure == "hang" else 2)
        await rt.aclose()

    asyncio.run(asyncio.wait_for(run(), timeout=2))


def test_scene_reset_does_not_wait_for_cancelled_analysis_transport(tmp_path):
    async def run():
        started, release = asyncio.Event(), asyncio.Event()

        class SlowCleanup(Client):
            async def understand(self, prompt_text, image_paths):
                started.set()
                try:
                    await asyncio.Future()
                except asyncio.CancelledError:
                    await release.wait()
                return BRIEF

        analyzer = SlowCleanup()
        rt = make_runtime(tmp_path, analyzer=analyzer)
        await rt.start()
        await rt.switch_command("old")
        await started.wait()
        await asyncio.wait_for(rt.reset_scene(), 0.5)
        assert analyzer.resets == 0
        await rt.stop_current()
        release.set()
        await rt.aclose()
        assert "understanding.updated" not in rt.history.events_path.read_text()

    asyncio.run(asyncio.wait_for(run(), timeout=2))


def test_switch_during_capture_restarts_the_clip_for_only_the_new_goal(tmp_path):
    async def run():
        fast, analyzer = Client(), Client()
        rt = make_runtime(tmp_path, fast=fast, analyzer=analyzer, understanding_window_s=0.15)
        await rt.start()
        await rt.switch_command("first task")
        while not rt.sim.captures:
            await asyncio.sleep(0.001)
        assert (await rt.switch_command("new task", wait=True))["status"] == "completed"
        [(prompt, frames)] = analyzer.prompts
        assert "new task" in prompt and "first task" not in prompt
        assert b"front-1" not in frames and len(fast.prompts) == 1
        await rt.aclose()

    asyncio.run(asyncio.wait_for(run(), timeout=2))


def test_planner_stop_invalidates_pending_opening_advice(tmp_path):
    async def run():
        cancelled = asyncio.Event()

        class Pending(Client):
            async def understand(self, prompt_text, image_paths):
                try:
                    await asyncio.Future()
                except asyncio.CancelledError:
                    cancelled.set()
                    return BRIEF

        class Fast(Client):
            async def stream_fast_action(self, prompt_text, image_paths):
                await asyncio.Future()
                yield "done"

        class Stop(Client):
            async def plan(self, prompt_text, image_paths):
                return RuaPlan("", emergency_stop=True, reason="approach hazard")

        rt = make_runtime(
            tmp_path, fast=Fast(), planner=Stop(), analyzer=Pending(), understanding_timeout_s=0.1
        )
        await rt.start()
        result = await rt.switch_command("inspect", wait=True)
        assert result["status"] == "planner_stopped" and cancelled.is_set()
        assert rt.sim.preemptions == ["planner_stopped"]
        assert not rt.status()["understanding"]["context"]
        assert "understanding.updated" not in rt.history.events_path.read_text()
        await rt.aclose()

    asyncio.run(asyncio.wait_for(run(), timeout=2))


def test_motion_expires_separately_and_each_session_reads_once():
    state = UnderstandingState(1, True, context=BRIEF, captured_at=time.monotonic() - MOTION_MAX_AGE_S - 0.5)
    assert MOTION_MAX_AGE_S < CONTEXT_MAX_AGE_S
    for consumer in ("fast", "planner"):
        text = state.consume(consumer)
        assert BRIEF.motion not in text and BRIEF.strategy in text
        assert "Do not project" in text and "timing reference" not in text
        assert not state.consume(consumer)


@pytest.mark.parametrize("mode", ["primitive", "delta"])
@pytest.mark.parametrize("replay", [True, False])
def test_steady_motion_advice_depends_on_evidence_and_role_in_either_capture_mode(mode, replay):
    context = TaskContext(
        goal="Transfer the part",
        scene="A raised surface",
        motion="du=-4 px/s, dv=+2 px/s for the first interval. In 0.5 s: (-2,+1) px.",
        strategy="Approach if clear, then check the side faces.",
        risks="If a pad hides the centre, move clear and look again.",
        success="The part moves with the tool.",
        uncertainty="Any contact invalidates the estimate.",
        motion_state="steady",
    )
    # A completed pass remains a prior even if analysis took minutes.
    captured = time.monotonic() - (180 if replay else 0)
    initial = UnderstandingState(1, True, replay=replay, context=context, captured_at=captured)
    fast = initial.consume("fast", control_mode=mode)
    planner = initial.consume("planner", control_mode=mode)
    for message in (fast, planner):
        assert context.motion in message and context.strategy in message and context.risks in message
        assert context.uncertainty in message
        assert "Target motion: moving at steady velocity." in message
        assert "zero lead" not in message
        assert "same steady phase" in message and "fresh view" in message
    assert context.scene not in fast and context.success not in fast
    assert context.scene in planner and context.success in planner and "mismatch" in planner
    assert "+U = +Y" in planner and "timing reference" not in planner
    if mode == "primitive":
        assert fast.index(context.motion) < fast.index("timing reference")
        assert "LIVE front centre" in fast
    else:
        assert "capture to contact" in fast and "between the pads" in fast
        assert "plane" not in fast
    assert not initial.consume("fast", control_mode=mode)
    assert not initial.consume("planner", control_mode=mode)


@pytest.mark.parametrize("replay", [False, True])
@pytest.mark.parametrize("mode", ["primitive", "delta"])
@pytest.mark.parametrize("motion_state", ["stationary", "changing", "unknown"])
def test_nonsteady_target_never_gets_a_forecast_even_with_moving_background(replay, mode, motion_state):
    context = replace(BRIEF, motion="Other items move right", motion_state=motion_state)
    state = UnderstandingState(1, True, replay=replay, context=context, captured_at=time.monotonic())
    for consumer in ("fast", "planner"):
        advice = state.consume(consumer, control_mode=mode)
        assert f"Target motion: {motion_state}" in advice
        assert "timing reference" not in advice and "px/s" not in advice
        assert "Add the shift" not in advice and "Single command" not in advice
        if motion_state == "stationary":
            assert "zero lead" in advice and "support" in advice
        else:
            assert "Do not project" in advice and "fresh views" in advice


def test_late_static_hypothesis_still_requires_confirmation_and_omits_timing():
    context = replace(BRIEF, motion_state="stationary", motion="No visible displacement")
    state = UnderstandingState(1, True, context=context, captured_at=time.monotonic() - 10)
    for consumer in ("fast", "planner"):
        advice = state.consume(consumer)
        assert context.motion not in advice and "If still stationary" in advice
        assert "timing reference" not in advice


def test_valid_summary_arriving_during_fresh_capture_can_reach_first_turn(tmp_path):
    async def run():
        released, published = asyncio.Event(), asyncio.Event()

        class AfterRelease(Client):
            async def understand(self, prompt_text, image_paths):
                await released.wait()
                return BRIEF

        async def observe(event):
            if event.kind == "understanding.released":
                released.set()
                await published.wait()
            if event.kind == "understanding.updated":
                published.set()

        fast = Client()
        rt = make_runtime(tmp_path, fast=fast, analyzer=AfterRelease(), understanding_timeout_s=0.1)
        rt.on_event(observe)
        await rt.start()
        assert (await rt.switch_command("inspect", wait=True))["status"] == "completed"
        assert rt.status()["understanding"]["state"] == "late"
        assert BRIEF.strategy in fast.prompts[0][0]
        await rt.aclose()

    asyncio.run(asyncio.wait_for(run(), timeout=2))


def test_overdue_provider_cannot_publish_even_if_it_ignores_request_timeout(tmp_path, monkeypatch):
    monkeypatch.setattr("duplex_rua.runtime.CONTEXT_MAX_AGE_S", 0.04)

    async def run():
        class Overdue(Client):
            async def understand(self, prompt_text, image_paths):
                try:
                    await asyncio.Future()
                except asyncio.CancelledError:
                    return BRIEF

        fast = Client()
        rt = make_runtime(tmp_path, fast=fast, analyzer=Overdue())
        await rt.start()
        assert (await rt.switch_command("inspect", wait=True))["status"] == "completed"
        status = rt.status()["understanding"]
        assert status["state"] == "expired" and status["context"] is None
        assert BRIEF.strategy not in fast.prompts[0][0]
        assert "understanding.updated" not in rt.history.events_path.read_text()
        await rt.aclose()

    asyncio.run(asyncio.wait_for(run(), timeout=2))


def test_initial_analysis_requires_isolated_session_and_valid_optional_timeout(tmp_path):
    client = Client()
    with pytest.raises(ValueError, match="independent"):
        make_runtime(tmp_path, fast=client, analyzer=client)
    with pytest.raises(ValueError, match="independent"):
        make_runtime(tmp_path, planner=client, analyzer=client)
    with pytest.raises(ValueError, match="mutually exclusive"):
        make_runtime(tmp_path, analyzer=client, understanding_control_wait_s=1)
    for bad in (0, -1, float("inf"), float("nan")):
        with pytest.raises(ValueError):
            RuaRuntimeConfig(understanding_timeout_s=bad)
        with pytest.raises(ValueError):
            RuaRuntimeConfig(understanding_window_s=bad)


class ReplayCamera(Camera):
    """Advance a scripted simulation by one interval after each captured view."""

    def __init__(self, fail_at=None):
        super().__init__()
        self.phases = []
        self.t = 10.0
        self.fail_at = fail_at

    def get_proprioception(self):
        return {"timing": {"sim_time_s": self.t}, "object_poses": "oracle"}

    def submit_conveyor_pass(self, phase):
        self.phases.append(phase)
        fut = concurrent.futures.Future()
        if self.fail_at == phase:
            fut.set_exception(ValueError("private failure message"))
        else:
            fut.set_result({"ok": True, "sim_time_s": self.t, "duration_s": 12.0})
        self.belt_started = phase != "pause"
        return fut

    def request_fresh_frames(self, timeout_s):
        frame = self.get_latest_frames()
        frame.sim_time_s = self.t + 0.02
        frame.proprio["timing"]["sim_time_s"] = frame.sim_time_s
        if self.phases and self.phases[-1] == "observe":
            self.t += 1.001
            if self.fail_at == "capture" and self.seq == 5:
                return None
        if self.fail_at == "old" and self.phases[-1] == "execute":
            frame.sim_time_s = 22
        return frame


def replay_runtime(tmp_path, **options):
    return make_runtime(
        tmp_path,
        scene="conveyor",
        understanding_mode="replay",
        understanding_timeout_s=0.001,
        **options,
    )


def test_auto_selects_capture_per_goal_independently_of_scene_or_instruction(tmp_path):
    class RepeatableCamera(ReplayCamera):
        submit_observation_pass = ReplayCamera.submit_conveyor_pass
        submit_conveyor_pass = None
        available = False

        def can_replay_observation(self):
            return self.available

    async def run():
        camera, observer = RepeatableCamera(), Client()
        rt = make_runtime(
            tmp_path, camera=camera, analyzer=observer, scene="custom", understanding_timeout_s=None
        )
        await rt.start()
        for available, mode in [(False, "brief"), (True, "replay"), (False, "brief")]:
            camera.available = available
            result = await rt.switch_command("inspect the same part", wait=True)
            assert result["status"] == "completed"
            status = rt.status()["understanding"]
            assert status["requested_mode"] == "auto" and status["mode"] == mode
        assert camera.phases == ["observe", "pause", "execute"]
        assert [len(images) for _, images in observer.prompts] == [4, 15, 4]
        assert all("oracle" not in text and "custom" not in text for text, _ in observer.prompts)
        await rt.aclose()

    asyncio.run(asyncio.wait_for(run(), timeout=2))


@pytest.mark.parametrize("mode, timeout", [("brief", None), ("auto", 0.4)])
def test_explicit_clip_or_deadline_never_rewinds_even_on_repeatable_backend(tmp_path, mode, timeout):
    async def run():
        camera, observer = ReplayCamera(), Client()
        camera.can_replay_observation = lambda: True
        rt = make_runtime(
            tmp_path,
            camera=camera,
            analyzer=observer,
            understanding_mode=mode,
            understanding_timeout_s=timeout,
        )
        await rt.start()
        assert (await rt.switch_command("inspect", wait=True))["status"] == "completed"
        assert not camera.phases and len(observer.prompts[0][1]) == 4
        await rt.aclose()

    asyncio.run(asyncio.wait_for(run(), timeout=2))


@pytest.mark.parametrize("mode", ["primitive", "delta"])
def test_full_observation_then_independent_summary_then_rewind_and_execute(tmp_path, mode, monkeypatch):
    monkeypatch.setattr("duplex_rua.runtime.CONTEXT_MAX_AGE_S", 0.001)

    async def run():
        analyzing, release, planned = (asyncio.Event() for _ in range(3))
        camera = ReplayCamera()

        class Observer(Client):
            async def understand(self, prompt_text, image_paths):
                self.record(prompt_text, image_paths)
                analyzing.set()
                await release.wait()
                return BRIEF

        class Fast(Client):
            async def stream_fast_action(self, prompt_text, image_paths):
                self.record(prompt_text, image_paths)
                await planned.wait()
                yield "done"

        fast, slow, analyzer = Fast(), Client(), Observer()
        rt = replay_runtime(
            tmp_path, fast=fast, planner=slow, analyzer=analyzer, camera=camera, control_mode=mode
        )
        rt.on_event(lambda ev: planned.set() if ev.kind == "planner.updated" else None)
        await rt.start()
        running = asyncio.create_task(rt.switch_command("inspect the part", wait=True))
        await analyzing.wait()
        await asyncio.sleep(0.025)
        assert camera.phases == ["observe", "pause"] and not camera.belt_started
        assert not fast.prompts and not slow.prompts
        assert rt.status()["understanding"]["state"] == "analyzing"
        with pytest.raises(ValueError):
            await rt.control_conveyor(speed=0.03)
        [(text, frames)] = analyzer.prompts
        assert frames == [f"front-{i}".encode() for i in range(1, 14)] + [b"wrist-1", b"wrist-7"]
        assert "inspect the part" in text and "#13 at +12." in text
        assert not any(t in text for t in ("oracle", "target_pos", "belt_speed", "held_cube", "score"))
        release.set()
        assert (await running)["status"] == "completed"
        assert camera.phases == ["observe", "pause", "execute"]
        for client in (fast, slow):
            msg, images = client.prompts[0]
            assert BRIEF.motion in msg and BRIEF.strategy in msg and "Previous pass" in msg
            assert "elapsed since pass two" in msg and not set(images).intersection(frames)
            assert ("timing reference" in msg) == (client is fast and mode == "primitive")
        status = rt.status()["understanding"]
        assert status["state"] == "ready" and status["wait_ms"] >= 25
        assert status["samples_collected"] == status["sample_count"] == 13
        assert status["fast_reads"] == status["planner_reads"] == 1
        events = [json.loads(x) for x in rt.history.events_path.read_text().splitlines()]
        kinds = [ev["kind"] for ev in events]
        assert (
            kinds.index("understanding.sampled")
            < kinds.index("understanding.updated")
            < kinds.index("understanding.released")
        )
        assert [ev["pass_number"] for ev in events if ev["kind"] == "understanding.pass_started"] == [1, 2]
        assert kinds.index("understanding.released") < kinds.index("understanding.used")
        await rt.aclose()

    asyncio.run(asyncio.wait_for(run(), timeout=3))


@pytest.mark.parametrize("mode", ["primitive", "delta"])
@pytest.mark.parametrize("failure", ["observe", "pause", "capture", "analysis", "execute", "old"])
def test_replay_refuses_to_act_on_failed_or_stale_inputs(tmp_path, mode, failure):
    async def run():
        class Observer(Client):
            async def understand(self, prompt_text, image_paths):
                if failure == "analysis":
                    raise ValueError("private failure message")
                return BRIEF

        camera, fast, planner = ReplayCamera(failure), Client(), Client()
        rt = replay_runtime(
            tmp_path, analyzer=Observer(), camera=camera, fast=fast, planner=planner, control_mode=mode
        )
        await rt.start()
        result = await rt.switch_command("inspect", wait=True)
        assert result["status"] == "error"
        assert not fast.prompts and not planner.prompts
        assert rt.status()["state"] == "idle"
        if failure not in ("execute", "old"):
            assert "execute" not in camera.phases
        assert "private failure message" not in rt.history.events_path.read_text()
        await rt.aclose()

    asyncio.run(asyncio.wait_for(run(), timeout=3))


@pytest.mark.parametrize("interruption", ["stop", "switch", "reset"])
def test_replay_stop_during_unbounded_analysis_never_restarts_old_pass(tmp_path, interruption):
    async def run():
        started = asyncio.Event()

        class Observer(Client):
            async def understand(self, prompt_text, image_paths):
                if "first task" in prompt_text:
                    started.set()
                    try:
                        await asyncio.Future()
                    except asyncio.CancelledError:
                        return BRIEF
                return TaskContext(*(["replacement only"] * 7))

        fast, camera = Client(), ReplayCamera()
        rt = replay_runtime(tmp_path, analyzer=Observer(), camera=camera, fast=fast)
        await rt.start()
        job = asyncio.create_task(rt.switch_command("first task", wait=True))
        await started.wait()
        if interruption == "reset":
            await rt.reset_scene()
        elif interruption == "switch":
            assert (await rt.switch_command("new task", wait=True))["status"] == "completed"
        else:
            await rt.stop_current()
        assert (await job)["status"] == "preempted"
        if interruption == "switch":
            assert camera.phases == ["observe", "pause", "observe", "pause", "execute"]
            assert "replacement only" in fast.prompts[0][0] and BRIEF.strategy not in fast.prompts[0][0]
        else:
            assert camera.phases == ["observe", "pause"] and not fast.prompts
        await rt.aclose()

    asyncio.run(asyncio.wait_for(run(), timeout=2))


def test_no_default_thinking_deadline_for_a_brief_static_observation(tmp_path, monkeypatch):
    monkeypatch.setattr("duplex_rua.runtime.CONTEXT_MAX_AGE_S", 0.001)

    async def run():
        class Observer(Client):
            async def understand(self, prompt_text, image_paths):
                await asyncio.sleep(0.03)
                return BRIEF

        fast = Client()
        rt = make_runtime(tmp_path, analyzer=Observer(), fast=fast, understanding_timeout_s=None)
        await rt.start()
        assert (await rt.switch_command("inspect", wait=True))["status"] == "completed"
        assert rt.status()["understanding"]["state"] == "ready"
        assert BRIEF.strategy in fast.prompts[0][0]
        await rt.aclose()

    asyncio.run(asyncio.wait_for(run(), timeout=2))


def test_automatic_switch_deadline_cannot_interrupt_initial_reasoning(tmp_path):
    async def run():
        thinking, release = asyncio.Event(), asyncio.Event()

        class Observer(Client):
            async def understand(self, prompt_text, image_paths):
                thinking.set()
                await release.wait()
                return BRIEF

        fast = Client()
        rt = make_runtime(tmp_path, analyzer=Observer(), fast=fast, understanding_timeout_s=None)
        await rt.start()
        demo = asyncio.create_task(rt.run_switch_scenario(max_wait_s=0.01))
        await thinking.wait()
        await asyncio.sleep(0.12)
        assert rt.status()["goals_started"] == 1 and not fast.prompts
        release.set()
        assert (await demo)["result"]["status"] == "completed"
        assert len(fast.prompts) == 2
        await rt.aclose()

    asyncio.run(asyncio.wait_for(run(), timeout=2))


def test_automatic_switch_stops_after_replay_failure(tmp_path):
    async def run():
        fast = Client()
        rt = replay_runtime(tmp_path, analyzer=Client(), fast=fast, camera=ReplayCamera("execute"))
        await rt.start()
        result = await rt.run_switch_scenario(max_wait_s=0.01)
        assert result["switch_trigger"] == "observation_failed"
        assert result["result"]["status"] == "error"
        assert rt.status()["goals_started"] == 1 and not fast.prompts
        await rt.aclose()

    asyncio.run(asyncio.wait_for(run(), timeout=2))


def test_return_home_bypasses_observation_after_a_completed_replay(tmp_path):
    async def run():
        camera, fast, observer = ReplayCamera(), Client(), Client()
        rt = replay_runtime(tmp_path, analyzer=observer, fast=fast, camera=camera)
        await rt.start()
        await rt.switch_command("inspect", wait=True)
        await rt.switch_command("return home", wait=True)
        assert camera.phases == ["observe", "pause", "execute"]
        assert fast.resets == 1 and len(observer.prompts) == 1
        assert BRIEF.strategy not in fast.prompts[-1][0]
        await rt.aclose()

    asyncio.run(asyncio.wait_for(run(), timeout=2))


def test_cancelling_a_waiting_caller_stops_the_observation_pass(tmp_path):
    async def run():
        class Still(Camera):
            def submit_conveyor_pass(self, phase):
                assert phase == "observe"
                fut = concurrent.futures.Future()
                fut.set_result({"ok": True, "sim_time_s": 0.0, "duration_s": 72.0})
                return fut

        camera, fast, observer = Still(), Client(), Client()
        rt = replay_runtime(tmp_path, camera=camera, fast=fast, analyzer=observer)
        await rt.start()
        job = asyncio.create_task(rt.switch_command("inspect", wait=True))
        while not camera.captures:
            await asyncio.sleep(0.001)
        job.cancel()
        await asyncio.gather(job, return_exceptions=True)
        assert camera.preemptions == ["replay_cancelled"] and not fast.prompts and not observer.prompts
        assert rt.status()["state"] == "idle"
        await rt.aclose()

    asyncio.run(asyncio.wait_for(run(), timeout=2))


@pytest.mark.parametrize("mode", ["primitive", "delta"])
def test_cancelling_a_waiting_caller_stops_an_active_move(tmp_path, mode):
    async def run():
        moving = asyncio.Event()

        class Arm(Camera):
            def submit_move_pose(self, *args, **kwargs):
                self.motion = concurrent.futures.Future()
                self.motion.set_running_or_notify_cancel()
                moving.set()
                return self.motion

            def preempt_motion(self, reason):
                super().preempt_motion(reason)
                if not self.motion.done():
                    self.motion.set_result({"preempted": True})

        class Fast(Client):
            async def stream_fast_action(self, prompt_text, image_paths):
                if self.prompts:
                    yield "done"
                    return
                self.record(prompt_text, image_paths)
                yield "move 0.46 0 0.25\n" if mode == "primitive" else "move_delta 0.01 0 0\n"

        camera = Arm()
        rt = make_runtime(tmp_path, camera=camera, fast=Fast(), control_mode=mode)
        await rt.start()
        caller = asyncio.create_task(rt.switch_command("move", wait=True))
        await moving.wait()
        caller.cancel()
        await asyncio.gather(caller, return_exceptions=True)
        assert rt.status()["state"] == "idle"
        assert camera.preemptions == ["task_cancelled"] and camera.motion.result(timeout=0)["preempted"]
        assert (await rt.switch_command("inspect", wait=True))["status"] == "completed"
        assert camera.preemptions == ["task_cancelled"]
        await rt.aclose()

    asyncio.run(asyncio.wait_for(run(), timeout=2))
