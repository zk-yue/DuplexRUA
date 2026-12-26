"""Exercise the CPU example through the public runtime and its persisted events."""

import asyncio
import json

import pytest

from examples.interrupt import BLUE, RED, run_demo


def test_mid_motion_switch_keeps_position_and_finishes_only_new_goal(tmp_path):
    history = asyncio.run(run_demo(tmp_path))
    events = [json.loads(line) for line in history.events_path.read_text(encoding="utf-8").splitlines()]

    def select(kind):
        return [event for event in events if event["kind"] == kind]

    # A fragmented command must start executing before the first stream ends.
    chunks = [e["delta"] for e in select("llm.delta") if e["epoch"] == 1]
    moves = [e for e in select("action.emit") if e["verb"] == "move"]
    assert len(chunks) > 1 and "".join(chunks).strip() == moves[0]["raw"]
    assert [move["epoch"] for move in moves] == [1, 2]

    (switch,) = select("goal.preempted")
    assert (switch["previous_goal"], switch["new_goal"]) == (RED, BLUE)
    assert "PREEMPT" in history.history_path.read_text(encoding="utf-8")

    # The old target was never reached. The new move starts halfway to it.
    (completed,) = [e for e in select("action.result") if e["verb"] == "move" and e["ok"]]
    assert completed["epoch"] == 2
    assert completed["detail"]["start_y"] == pytest.approx(-0.06)
    assert completed["detail"]["end_y"] == pytest.approx(0.14)
    (finished,) = select("goal.finished")
    assert (finished["goal"], finished["status"]) == (BLUE, "completed")
