"""One initial, time-ordered RGB observation per goal. No dependency on Isaac or scoring."""

from __future__ import annotations

import asyncio
import math
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Literal

from .history import RuaHistoryStore
from .interfaces import PreemptibleSim
from .prompts import initial_guidance
from .types import RuaFrameBundle, TaskContext

# A delayed assessment may still help identify the goal or its success criteria.
# A motion estimate from the opening clip has a much shorter useful life.
MOTION_MAX_AGE_S = 2.0
CONTEXT_MAX_AGE_S = 8.0
PASS_FRONT_VIEWS = 13


@dataclass
class UnderstandingState:
    """One epoch's advisory context. Never exposed to the robot command parser."""

    epoch: int
    enabled: bool
    state: str = "off"
    wait_ms: float | None = None
    elapsed_ms: float | None = None
    context: TaskContext | None = None
    captured_at: float | None = None
    fast_reads: int = 0
    planner_reads: int = 0
    replay: bool = False
    pass_started_s: float | None = None
    duration_s: float | None = None
    samples_collected: int = 0
    execution_sim_t: float | None = None
    failure: str | None = None

    @property
    def motion_fresh(self) -> bool:
        return (
            not self.replay
            and self.captured_at is not None
            and time.monotonic() - self.captured_at < MOTION_MAX_AGE_S
        )

    def consume(self, consumer: Literal["fast", "planner"], *, control_mode: str = "primitive") -> str:
        """Both model sessions retain their history. Send the summary once to each."""
        if self.context is None or self.captured_at is None:
            return ""
        if consumer == "fast":
            if self.fast_reads:
                return ""
            self.fast_reads += 1
            keys = ("strategy", "motion", "risks", "uncertainty")
        else:
            if self.planner_reads:
                return ""
            self.planner_reads += 1
            keys = ("goal", "scene", "motion", "strategy", "risks", "success", "uncertainty")
        age = time.monotonic() - self.captured_at
        expired = not self.replay and age >= MOTION_MAX_AGE_S
        source = "Previous pass" if self.replay else f"Opening clip ({age:.1f}s old)"
        summary = " | ".join(
            f"{key}: {getattr(self.context, key)}" for key in keys if key != "motion" or not expired
        )
        guidance = initial_guidance(
            motion_state=self.context.motion_state,
            consumer=consumer,
            control_mode=control_mode,
            expired=expired,
        )
        target_motion = (
            "moving at steady velocity"
            if self.context.motion_state == "steady"
            else self.context.motion_state
        )
        return (
            f"{source}, advisory only. Target motion: {target_motion}. "
            f"Recheck in live views. {summary}\n{guidance}"
        )

    def status(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "mode": "replay" if self.replay else "brief",
            "pass_started_s": self.pass_started_s,
            "duration_s": self.duration_s,
            "samples_collected": self.samples_collected,
            "sample_count": PASS_FRONT_VIEWS if self.replay else 3,
            "execution_sim_t": self.execution_sim_t,
            "failure": self.failure,
            "state": self.state,
            "wait_ms": self.wait_ms,
            "elapsed_ms": self.elapsed_ms,
            "context": self.context.to_dict() if self.context else None,
            "fast_reads": self.fast_reads,
            "planner_reads": self.planner_reads,
            "motion_fresh": self.context is not None and self.motion_fresh,
        }


@dataclass(frozen=True)
class OpeningClip:
    """Model input and the capture times needed to align the archive with a replay."""

    prompt: str
    paths: list[str]
    captured_at: float
    samples: list[dict[str, float | int]]


async def sample_pass(
    sim: PreemptibleSim,
    history: RuaHistoryStore,
    format_observation: Callable[[RuaFrameBundle], str],
    *,
    goal: str,
    initial: UnderstandingState,
    sim_time: Callable[[], float],
    pause: Callable[[], Awaitable[None]],
) -> OpeningClip:
    """Observe a full repeatable episode on the simulation clock with a fixed image budget."""
    start, duration = initial.pass_started_s, initial.duration_s
    assert start is not None and duration is not None
    samples = []
    front, wrist = [], []
    timing = []
    previous = None
    first_pose = ""
    last = PASS_FRONT_VIEWS - 1
    period = duration / last
    for i in range(PASS_FRONT_VIEWS):
        target = start + i * period
        # The public simulation clock is rounded to centiseconds. Cross the
        # final tick before asking the adapter to confirm a completed pass.
        threshold = target + 0.005 if i == last else target
        while (remaining := threshold - sim_time()) > 0:
            await asyncio.sleep(min(0.1, remaining))
        if i == last:
            await pause()
        frame = await asyncio.to_thread(sim.request_fresh_frames, 1.5)
        if (
            frame is None
            or not frame.d435_jpeg
            or not frame.wrist_jpeg
            or not math.isfinite(frame.wall_ts)
            or not math.isfinite(frame.sim_time_s)
            or frame.sim_time_s <= start
            or frame.sim_time_s < target - 0.01
            or frame.sim_time_s > target + period
            or (
                previous
                and (
                    frame.seq <= previous.seq
                    or frame.wall_ts <= previous.wall_ts
                    or frame.sim_time_s <= previous.sim_time_s
                )
            )
        ):
            raise ValueError("Incomplete or stale observation pass")
        previous = frame
        saved = history.save_frame_bundle(frame, label=f"e{initial.epoch}_pass1_{i + 1:02d}")
        assert saved.d435_path and saved.wrist_path
        front.append(saved.d435_path)
        if i in (0, last // 2):
            wrist.append(saved.wrist_path)
        if i == 0:
            first_pose = format_observation(frame)
        offset = frame.sim_time_s - start
        timing.append(f"#{i + 1} at +{offset:.2f}s")
        samples.append({"seq": frame.seq, "wall_ts": frame.wall_ts, "sim_time_s": frame.sim_time_s})
        initial.samples_collected = len(samples)
    assert previous is not None
    prompt = (
        f"ACTIVE USER GOAL: {goal}\n"
        "One complete observation pass with the arm held still. The task will restart from the "
        "same initial layout. Summarize only after comparing the whole sequence.\n"
        f"Front images 1–{len(front)} in order, elapsed simulation seconds: "
        + ", ".join(timing)
        + f". The final two images are wrist views paired with front #1 and #{last // 2 + 1}.\n"
        f"Initial robot state: {first_pose}\n"
        "Classify the intended target in the opening phase. Describe later changes separately."
    )
    captured_at = time.monotonic() - max(0.0, time.time() - previous.wall_ts)
    return OpeningClip(prompt, front + wrist, captured_at, samples)


async def sample_clip(
    sim: PreemptibleSim,
    history: RuaHistoryStore,
    format_observation: Callable[[RuaFrameBundle], str],
    *,
    goal: str,
    epoch: int,
    window_s: float,
) -> OpeningClip:
    """Sample at fixed wall-clock offsets. Use actual capture times for motion reasoning."""
    start = time.monotonic()
    earliest = time.time()
    observations = []
    paths = []
    samples = []
    previous: RuaFrameBundle | None = None
    for index in range(3):
        offset = window_s * index / 2
        await asyncio.sleep(max(0, start + offset - time.monotonic()))
        frame = await asyncio.to_thread(sim.request_fresh_frames, 0.8)
        if (
            frame is None
            or not frame.d435_jpeg
            or not frame.wrist_jpeg
            or not math.isfinite(frame.wall_ts)
            or frame.wall_ts < earliest
            or (previous and (frame.seq <= previous.seq or frame.wall_ts <= previous.wall_ts))
        ):
            raise ValueError("Missing or stale opening frames")
        previous = frame
        samples.append({"seq": frame.seq, "wall_ts": frame.wall_ts, "sim_time_s": frame.sim_time_s})
        saved = history.save_frame_bundle(frame, label=f"e{epoch}_understand{index + 1}")
        assert saved.d435_path and saved.wrist_path
        paths.append(saved.d435_path)
        if index == 2:
            paths.append(saved.wrist_path)
        observations.append(f"Front image {index + 1}: {format_observation(frame)}")
    assert previous is not None
    captured_at = time.monotonic() - max(0.0, time.time() - previous.wall_ts)
    prompt = (
        f"ACTIVE USER GOAL: {goal}\n"
        + "\n".join(observations)
        + "\nImage 4: wrist camera synchronized with image 3. The scene continues during analysis. "
        "Classify the intended target in the latest phase using the actual capture intervals. "
        "Keep time-sensitive details only in motion so they can expire."
    )
    return OpeningClip(prompt, paths, captured_at, samples)
