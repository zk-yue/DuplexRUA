"""Offline tests for independent visual planning sessions and stop decisions."""

import argparse
import asyncio
import json

import httpx
import pytest

from duplex_rua.deepseek_client import DeepSeekRuaClient, DeepSeekRuaConfig
from duplex_rua.prompts import PLANNER_SYSTEM_PROMPT, RUA_DELTA_SYSTEM_PROMPT
from duplex_rua.reflection import PLAN_OUTPUT_SCHEMA, REFLECTION_OUTPUT_SCHEMA, parse_plan_json
from duplex_rua.types import RuaPlan
from isaac.run_rua import _build_clients, _planner_interval

PLAN = RuaPlan("Check clearance.", reason="The finger is near the surface.")


def test_plan_schema_distinguishes_advice_from_stop_and_verification():
    assert parse_plan_json(json.dumps(PLAN.to_dict())) == PLAN
    stop = RuaPlan("", emergency_stop=True, reason="Imminent collision.")
    assert parse_plan_json(json.dumps(stop.to_dict())) == stop
    for invalid in (
        {"task_completed": True, "should_continue": False},
        {**PLAN.to_dict(), "emergency_stop": "false"},
        {**PLAN.to_dict(), "emergency_stop": 1},
        {**PLAN.to_dict(), "advice": ["move"]},
        {**PLAN.to_dict(), "command": "move"},
        {"emergency_stop": True},
    ):
        with pytest.raises(ValueError):
            parse_plan_json(json.dumps(invalid))
    assert "emergency_stop" not in RUA_DELTA_SYSTEM_PROMPT
    for hint in ("conveyor", "stack", "cube", "target_pos", "held_cube", "pick_pixel", "move_delta"):
        assert hint not in PLANNER_SYSTEM_PROMPT.lower()


def test_deepseek_slow_request_can_overlap_and_reset_independently(tmp_path):
    img = tmp_path / "frame.jpg"
    img.write_bytes(b"test-frame")

    async def run():
        pending = asyncio.Event()
        requests = []

        async def handler(request):
            body = json.loads(request.content)
            requests.append(body)
            if body["stream"]:
                return httpx.Response(200, text='data: {"choices":[{"delta":{"content":"grip open"}}]}\n\n')
            if not pending.is_set():
                pending.set()
                await asyncio.Event().wait()
            return httpx.Response(
                200, json={"choices": [{"message": {"content": json.dumps(PLAN.to_dict())}}]}
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            fast = DeepSeekRuaClient(
                DeepSeekRuaConfig(api_key="test", system_prompt=RUA_DELTA_SYSTEM_PROMPT), http_client=http
            )
            slow = DeepSeekRuaClient(
                DeepSeekRuaConfig(api_key="test", system_prompt=PLANNER_SYSTEM_PROMPT, reflect_effort="high"),
                http_client=http,
            )
            old_turn = asyncio.create_task(slow.plan("old goal", [str(img)]))
            await asyncio.wait_for(pending.wait(), 1)
            assert [s async for s in fast.stream_fast_action("act")] == ["grip open"]
            assert not old_turn.done()
            await slow.reset_thread()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(old_turn, 1)
            assert await slow.plan("new goal", [str(img)]) == PLAN
            assert not await slow.interrupt_active_turn()

        _, fast_request, slow_request = requests
        assert fast_request["messages"][0]["content"] == RUA_DELTA_SYSTEM_PROMPT
        assert fast_request["messages"][1:] == [{"role": "user", "content": "act"}]
        assert slow_request["response_format"] == {"type": "json_object"}
        assert slow_request["reasoning_effort"] == "high"
        system, user = slow_request["messages"]
        assert system["content"] == PLANNER_SYSTEM_PROMPT
        assert user["content"][0]["text"] == "new goal"
        assert user["content"][1]["type"] == "image_url"

    asyncio.run(run())


def _args(provider):
    return argparse.Namespace(
        provider=provider,
        model="fast-model",
        base_url="https://example.invalid/v1",
        fast_effort="low",
        reflect_effort="medium",
        parallel_planning=True,
        planner_model="",
        planner_effort="",
    )


def test_launcher_deepseek_follows_fast_model_and_supports_opt_out():
    args = _args("deepseek")
    args.planner_effort = "none"
    fast, slow = _build_clients(args, "delta")
    assert slow.cfg.reflect_effort == "none" and fast.cfg.reflect_effort == "medium"
    assert fast is not slow and fast.model == slow.model == "fast-model"
    assert fast.cfg.base_url == slow.cfg.base_url == args.base_url
    assert fast.cfg.system_prompt == RUA_DELTA_SYSTEM_PROMPT
    assert slow.cfg.system_prompt == PLANNER_SYSTEM_PROMPT
    args.parallel_planning = False
    standalone, disabled = _build_clients(args, "primitive")
    assert disabled is None

    async def close():
        await asyncio.gather(fast.aclose(), slow.aclose(), standalone.aclose())

    asyncio.run(close())
    assert _planner_interval("0.25") == 0.25
    for invalid in ("-1", "0", "inf", "nan"):
        with pytest.raises(argparse.ArgumentTypeError):
            _planner_interval(invalid)


def test_codex_planning_and_verification_use_separate_threads_and_schemas(monkeypatch):
    args = _args("codex")
    args.planner_model = "planner-model"
    fast, slow = _build_clients(args, "primitive")
    assert fast is not slow and slow.model == args.planner_model
    replies = [
        (slow, PLAN_OUTPUT_SCHEMA, PLAN.to_dict(), "completed"),
        (fast, REFLECTION_OUTPUT_SCHEMA, {"task_completed": True, "should_continue": False}, "completed"),
        (slow, PLAN_OUTPUT_SCHEMA, PLAN.to_dict(), "interrupted"),
    ]

    async def rpc(method, params):
        if method == "thread/start":
            if params["model"] == args.planner_model:
                assert params["baseInstructions"] == PLANNER_SYSTEM_PROMPT
                assert params["environments"] == [] and params["dynamicTools"] == []
            return {"thread": {"id": params["model"]}}
        assert method == "turn/start"
        client, schema, content, status = replies.pop(0)
        assert params["threadId"] == params["model"] == client.model
        assert params["outputSchema"] == schema
        assert params["effort"] == args.reflect_effort
        assert params["input"][1]["path"] == "frame.jpg"
        client._turn_queue.put_nowait(("delta", json.dumps(content)))
        client._turn_queue.put_nowait(("done", status))
        return {"turn": {"id": "test-turn"}}

    async def run():
        for client in (fast, slow):
            monkeypatch.setattr(client, "_rpc", rpc)
            await client._start_new_thread()
            client._started = True
        assert await slow.plan("assess", ["frame.jpg"]) == PLAN
        assert (await fast.reflect_low_thinking("verify", ["frame.jpg"])).task_completed
        with pytest.raises(RuntimeError, match="interrupted"):
            await slow.plan("interrupted", ["frame.jpg"])
        assert not replies

    asyncio.run(run())


@pytest.mark.parametrize("empty", [False, True])
def test_deepseek_retries_incomplete_verification_once_without_replaying_or_reusing_partial_output(empty):
    async def run():
        calls = []

        async def handler(request):
            calls.append(json.loads(request.content))
            choice = {"message": {"content": '{"task_completed":true,"should_continue":false}'}}
            if len(calls) == 1:
                if empty:
                    choice["message"]["content"] = ""
                else:
                    choice["finish_reason"] = "length"
            return httpx.Response(200, json={"choices": [choice]})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            model = DeepSeekRuaClient(DeepSeekRuaConfig(api_key="test"), http_client=client)
            assert (await model.reflect_low_thinking("verify")).task_completed
        assert len(calls) == 2
        assert calls[0]["messages"] == calls[1]["messages"]
        assert calls[1]["thinking"] == {"type": "disabled"}
        assert "reasoning_effort" not in calls[1]

    asyncio.run(run())


def test_truncated_planner_stop_cannot_trigger_or_retry():
    async def run():
        calls = []

        async def handler(request):
            calls.append(json.loads(request.content))
            partial = json.dumps(RuaPlan("", emergency_stop=True).to_dict())
            return httpx.Response(
                200, json={"choices": [{"message": {"content": partial}, "finish_reason": "length"}]}
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            model = DeepSeekRuaClient(
                DeepSeekRuaConfig(api_key="test", reflect_effort="none"), http_client=client
            )
            with pytest.raises(ValueError, match="budget"):
                await model.plan("inspect")
        assert len(calls) == 1
        assert calls[0]["thinking"] == {"type": "disabled"}

    asyncio.run(run())


def test_interrupted_codex_turn_cannot_mark_a_new_queue_as_stopped(monkeypatch):
    async def run():
        client, planner = _build_clients(_args("codex"), "primitive")
        client._thread_id = "control"
        client._active_turn_id = "first"
        client._turn_queue = asyncio.Queue()
        pending, ack = asyncio.Event(), asyncio.Event()

        async def rpc(method, params):
            assert method == "turn/interrupt"
            pending.set()
            await ack.wait()

        monkeypatch.setattr(client, "_rpc", rpc)
        original = asyncio.create_task(client.interrupt_active_turn())
        await pending.wait()
        assert not await client.interrupt_active_turn()
        client._active_turn_id = "second"
        client._turn_queue = asyncio.Queue()
        ack.set()
        assert await original
        assert client._turn_queue.empty()
        await asyncio.gather(client.aclose(), planner.aclose())

    asyncio.run(asyncio.wait_for(run(), timeout=2))
