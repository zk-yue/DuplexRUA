"""Run with ./run.sh demo. The model stream and single-axis arm are scripted."""

import argparse
import asyncio
from pathlib import Path

from duplex_rua import RuaEvent, RuaHistoryStore, RuaRuntime, RuaRuntimeConfig

RED = "Hover over red"
BLUE = "Hover over blue"


class ScriptedModel:
    model = "scripted"
    last_ttft_ms = None

    async def start(self):
        self.interrupted = asyncio.Event()

    async def stream_fast_action(self, prompt_text, image_paths):
        # Split the verb across chunks. The first newline starts the motion
        # while the model's response is still open.
        blue = BLUE in prompt_text
        yield "mo"
        yield f"ve 0.46 {0.14 if blue else -0.12} 0.25\n"
        if blue:
            yield 'done "Above blue"\n'
        else:
            await self.interrupted.wait()

    async def interrupt_active_turn(self):
        self.interrupted.set()
        return True


class ScriptedArm:
    """Only the Y coordinate changes. No physics, cameras or robot hardware."""

    def __init__(self):
        self.y = 0.0
        self.elapsed = 0.0
        self.motion = None
        self.halfway = asyncio.Event()

    def submit_move_pose(self, x, y, z, **kwargs):
        self.motion = asyncio.create_task(self._move(y))
        return self.motion

    async def _move(self, target):
        start = self.y
        for tick in range(1, 7):
            await asyncio.sleep(0.05)
            self.elapsed += 0.05
            self.y = start + (target - start) * tick / 6
            print(f"  arm             y = {self.y:+.3f} m", flush=True)
            if tick == 3:
                self.halfway.set()
        return {"ok": True, "steps_taken": tick, "start_y": start, "end_y": self.y}

    def preempt_motion(self, reason):
        if self.motion and not self.motion.done():
            self.motion.cancel()
            return 1
        return 0

    def get_proprioception(self):
        return {"eef_pose": {"position": [0.46, self.y, 0.25]}, "timing": {"sim_time_s": self.elapsed}}

    def get_benchmark_eval(self, goal_text):
        return {}

    def request_fresh_frames(self, timeout_s):
        return None

    def get_latest_frames(self):
        return None

    def set_hud(self, header, status, *, completed=False):
        pass


def show_event(event: RuaEvent):
    data = event.data
    if event.kind == "goal.preempted":
        print(f"goal.preempted    {data['previous_goal']} -> {data['new_goal']}")
    elif event.kind in ("goal.started", "goal.finished"):
        print(f"{event.kind:<17} {data['goal']} {data.get('status', '')}".rstrip())
    elif event.kind == "action.emit":
        print(f"  parsed          {data['raw']}")


async def run_demo(runs_dir=Path("outputs/demo")):
    print("DuplexRUA | scripted model and arm | CPU only")
    arm = ScriptedArm()
    history = RuaHistoryStore(runs_dir)
    config = RuaRuntimeConfig(reflect_on_done=False, post_action_settle_s=0)
    runtime = RuaRuntime(arm, ScriptedModel(), history=history, cfg=config)
    runtime.on_event(show_event)
    await runtime.start()

    # The first command returns immediately. Replace it mid-motion without a reset.
    await runtime.switch_command(RED, source="demo")
    await asyncio.wait_for(arm.halfway.wait(), timeout=5)
    result = await runtime.switch_command(BLUE, source="demo", wait=True)
    print(f"Logs in {history.root}")
    if result["status"] != "completed":
        raise RuntimeError(result)
    return history


class ComparisonArm(ScriptedArm):
    """Advance the first motion in two explicit ticks, independent of CPU timing."""

    def submit_move_pose(self, x, y, z, **kwargs):
        if self.motion is None:
            self.motion = asyncio.get_running_loop().create_future()
            self.waypoint = y
            self.y = y / 2
            self.halfway.set()
            print(f"  halfway         y = {self.y:+.3f} m")
            return self.motion

        if not self.motion.done():
            print(f"  replace target  {self.waypoint:+.3f} -> {y:+.3f} m at y = {self.y:+.3f} m")
            self.motion.set_result({"ok": True, "preempted": True})
        return super().submit_move_pose(x, y, z, **kwargs)

    def finish_waypoint(self):
        self.y = self.waypoint
        print(f"  reached         y = {self.y:+.3f} m")
        self.motion.set_result({"ok": True, "reached": True, "end_y": self.y})


class ComparisonModel(ScriptedModel):
    def __init__(self, mode, arm):
        self.mode = mode
        self.arm = arm
        self.turn = 0

    async def stream_fast_action(self, prompt_text, image_paths):
        self.turn += 1
        if self.mode == "primitive" and self.turn == 1:
            yield "move 0.46 0.08 0.25\n"
            await self.arm.halfway.wait()
            yield "move 0.46 0.14 0.25\n"
            # The runtime has queued line two. Let the first motion finish.
            self.arm.finish_waypoint()
        elif self.mode == "delta" and self.turn <= 2:
            target = 0.08 if self.turn == 1 else 0.14
            dy = target - self.arm.y
            yield f"move_delta 0 {dy:+.3f} 0 0 0 0\n"
        else:
            yield 'done "Above blue"\n'


async def compare_modes(runs_dir=Path("outputs/demo")):
    print("DuplexRUA | same goal, scripted model and Y axis | CPU only")
    histories = {}
    for mode in ("primitive", "delta"):
        print(f"\n[{mode}] y = 0.000 -> +0.140 m")
        arm = ComparisonArm()
        history = RuaHistoryStore(runs_dir)
        cfg = RuaRuntimeConfig(
            control_mode=mode, reflect_on_done=False, post_action_settle_s=0, delta_min_period_s=0
        )
        runtime = RuaRuntime(arm, ComparisonModel(mode, arm), history=history, cfg=cfg)
        runtime.on_event(show_comparison)
        await runtime.start()
        result = await asyncio.wait_for(runtime.switch_command(BLUE, source="demo", wait=True), timeout=5)
        if result["status"] != "completed" or abs(arm.y - 0.14) > 1e-6:
            raise RuntimeError(f"{mode} stopped at y={arm.y}: {result}")
        histories[mode] = history
        print(f"Logs in {history.root}")
    return histories


def show_comparison(event: RuaEvent):
    data = event.data
    if event.kind == "llm.delta":
        print(f"  model turn {data['step']}    {data['delta'].strip()}")
    elif event.kind == "action.emit":
        print(f"  dispatch        {data['raw']}")
    elif event.kind == "goal.finished":
        show_event(event)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", action="store_true", help="Compare queued moves with delta updates")
    asyncio.run(compare_modes() if parser.parse_args().compare else run_demo())
