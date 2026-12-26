"""Exercise the CPU example through the public runtime and its persisted events."""

import asyncio
import json

import pytest

from examples.interrupt import BLUE, RED, compare_modes, run_demo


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


def test_same_goal_queues_primitives_and_retargets_deltas(tmp_path, capsys):
    histories = asyncio.run(compare_modes(tmp_path))
    events = {}
    for mode, history in histories.items():
        log = [json.loads(line) for line in history.events_path.read_text(encoding="utf-8").splitlines()]
        assert log[-1]["kind"] == "goal.finished" and log[-1]["status"] == "completed"
        assert log[-1]["goal"] == BLUE and log[-1]["epoch"] == 1
        events[mode] = [e for e in log if e["kind"] in {"llm.delta", "action.emit", "action.result"}]

    # Both absolute moves come from one turn. Line two waits in the queue.
    assert [(e["kind"], e["step"]) for e in events["primitive"][:6]] == [
        ("llm.delta", 1),
        ("action.emit", 1),
        ("llm.delta", 1),
        ("action.result", 1),
        ("action.emit", 1),
        ("action.result", 1),
    ]
    assert events["primitive"][3]["detail"]["end_y"] == pytest.approx(0.08)
    assert events["primitive"][5]["detail"]["start_y"] == pytest.approx(0.08)

    # The new delta uses the midpoint as its origin. Only done waits for arrival.
    moves = [e for e in events["delta"] if e["kind"] == "action.emit" and e["verb"] == "move_delta"]
    assert [(e["step"], e["args"]["dy"]) for e in moves] == [(1, 0.08), (2, 0.10)]
    output = " ".join(capsys.readouterr().out.split("[delta]")[-1].split())
    assert "replace target +0.080 -> +0.140 m at y = +0.040 m" in output
    assert (
        output.index("model turn 3")
        < output.index("arm y = +0.140 m")
        < output.index('dispatch done "Above blue"')
    )
