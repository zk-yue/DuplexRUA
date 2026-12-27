"""Offline checks for one-shot visual summaries and provider usage accounting."""

import argparse
import asyncio
import base64
import json
from types import SimpleNamespace

import httpx
import pytest

from duplex_rua import TaskContext
from duplex_rua.codex_client import CodexTerraClient
from duplex_rua.deepseek_client import DeepSeekRuaClient, DeepSeekRuaConfig
from duplex_rua.prompts import REPLAY_UNDERSTANDING_SYSTEM_PROMPT, TASK_UNDERSTANDING_SYSTEM_PROMPT
from duplex_rua.reflection import TASK_CONTEXT_OUTPUT_SCHEMA, parse_task_context_json
from isaac.run_rua import (
    _add_understanding_args,
    _build_clients,
    _build_understanding,
    _resolve_understanding_args,
)

CONTEXT = TaskContext(
    "Move the object",
    "Two items lie on an elevated surface.",
    "Rightward drift",
    "Check where the object will be at contact.",
    "Partial occlusion",
    "Object rests in the requested area.",
    "Height needs confirmation.",
)


def test_context_schema_is_concise_and_task_independent():
    valid = CONTEXT.to_dict()
    assert parse_task_context_json(json.dumps(valid)) == CONTEXT
    legacy = {k: v for k, v in valid.items() if k != "motion_state"}
    assert parse_task_context_json(json.dumps(legacy)).motion_state == "unknown"
    for state in ("stationary", "steady", "changing", "unknown"):
        assert parse_task_context_json(json.dumps(dict(valid, motion_state=state))).motion_state == state
    assert parse_task_context_json(json.dumps(dict(valid, scene="a\nb"))).scene == "a b"
    for invalid in (
        {},
        [],
        dict(valid, strategy=False),
        dict(valid, scene="  "),
        dict(valid, motion=["fast"]),
        dict(valid, motion_state="move"),
        dict(valid, motion_state=False),
        dict(valid, goal="a" * 241),
        dict(valid, command="grip open"),
        dict(valid, emergency_stop=True),
    ):
        with pytest.raises(ValueError):
            parse_task_context_json(json.dumps(invalid))


def test_observer_requests_only_the_shared_fields_without_task_or_command_hints():
    prompt = TASK_UNDERSTANDING_SYSTEM_PROMPT
    assert prompt == REPLAY_UNDERSTANDING_SYSTEM_PROMPT
    assert TASK_CONTEXT_OUTPUT_SCHEMA["properties"]["motion_state"]["enum"] == [
        "stationary",
        "steady",
        "changing",
        "unknown",
    ]
    keys = [line[2:].split(":", 1)[0] for line in prompt.splitlines() if line.startswith("- ")]
    assert keys == TASK_CONTEXT_OUTPUT_SCHEMA["required"]
    for hint in (
        "conveyor",
        "stack",
        "cube",
        "belt",
        "target_pos",
        "held_cube",
        "goto_pixel",
        "move_delta",
        "pick_pixel",
        "0.069",
        "0.081",
    ):
        assert hint not in prompt.lower()


def _args(*flags, scene="conveyor", provider="deepseek"):
    parser = argparse.ArgumentParser()
    _add_understanding_args(parser)
    parser.set_defaults(
        scene=scene,
        provider=provider,
        model="model",
        base_url="https://example.invalid/v1",
        fast_effort="low",
        reflect_effort="medium",
        parallel_planning=True,
        planner_model="planner",
        planner_effort="low",
    )
    args = parser.parse_args(flags)
    _resolve_understanding_args(args, parser)
    return args


def test_understanding_flags_and_control_group_are_exclusive():
    args = _args()
    assert not args.task_understanding and args.understanding_timeout is None
    assert args.understanding_control_wait == 0
    assert _build_understanding(args, None) is None
    args = _args("--understanding-control-wait", "1.25")
    assert args.understanding_control_wait == 1.25 and not args.task_understanding
    with pytest.raises(SystemExit):
        _args("--understanding-control-wait", "1", "--task-understanding")
    for bad in ("-1", "nan", "0", "inf"):
        with pytest.raises(SystemExit):
            _args("--understanding-timeout", bad)


def test_auto_defers_capture_selection_and_preserves_explicit_controls():
    for scene in ("stack", "conveyor"):
        args = _args("--task-understanding", scene=scene)
        assert args.understanding_mode == "auto" and args.understanding_timeout is None
        assert args.understanding_provider == "codex"
    assert _args("--understanding-mode", "auto").task_understanding
    assert _args("--understanding-mode", "auto", "--understanding-timeout", "2").understanding_mode == "brief"
    legacy = _args("--task-understanding", "--understanding-timeout", "2")
    assert legacy.understanding_mode == "brief" and legacy.understanding_provider == "deepseek"
    assert _args("--understanding-mode", "brief").task_understanding
    assert _args("--understanding-mode", "replay").understanding_mode == "replay"
    with pytest.raises(SystemExit):
        _args("--understanding-mode", "replay", scene="stack")
    with pytest.raises(SystemExit):
        _args("--understanding-mode", "replay", "--understanding-timeout", "2")
    with pytest.raises(SystemExit):
        _args("--understanding-mode", "replay", "--understanding-control-wait", "1")


def _clients(provider, effort=""):
    args = _args(
        "--task-understanding",
        "--understanding-timeout",
        "2",
        "--understanding-effort",
        effort,
        provider=provider,
        scene="stack",
    )
    fast, slow = _build_clients(args, "primitive")
    summary = _build_understanding(args, fast)
    assert summary is not slow and summary is not fast and summary.model == fast.model
    assert summary.cfg.system_prompt == TASK_UNDERSTANDING_SYSTEM_PROMPT
    assert summary.cfg.system_prompt not in (slow.cfg.system_prompt, fast.cfg.system_prompt)
    assert fast.cfg.reflect_effort == "medium" and slow.cfg.reflect_effort == "low"
    return fast, slow, summary


def test_full_pass_uses_astra_without_changing_action_sessions_or_limiting_thinking(monkeypatch):
    async def run():
        args = _args("--understanding-mode", "replay")
        fast, slow = _build_clients(args, "primitive")
        model = _build_understanding(args, fast)
        assert isinstance(fast, DeepSeekRuaClient) and isinstance(slow, DeepSeekRuaClient)
        assert (fast.model, slow.model) == ("model", "planner")
        assert isinstance(model, CodexTerraClient)
        assert model.model == "gpt-6.3-astra" and model.cfg.reflect_effort == "high"
        assert not hasattr(model.cfg, "api_key")
        model.cfg.rpc_timeout_s = 0.005
        paths = [f"sample-{i}.jpg" for i in range(15)]

        async def rpc(method, params):
            if method == "thread/start":
                assert params["model"] == model.model and params["isolatedDynamicTools"]
                assert not params["allowProviderModelFallback"]
                assert params["environments"] == params["dynamicTools"] == []
                assert params["baseInstructions"] == REPLAY_UNDERSTANDING_SYSTEM_PROMPT
                return {"thread": {"id": "preview"}, "isolatedDynamicTools": True, "model": model.model}
            assert method == "turn/start" and params["threadId"] == "preview"
            assert params["outputSchema"] == TASK_CONTEXT_OUTPUT_SCHEMA
            assert params["effort"] == "high" and params["model"] == model.model
            assert [i["path"] for i in params["input"][1:]] == paths
            loop = asyncio.get_running_loop()
            loop.call_later(0.04, model._turn_queue.put_nowait, ("delta", json.dumps(CONTEXT.to_dict())))
            loop.call_later(0.05, model._turn_queue.put_nowait, ("done", "completed"))
            return {"turn": {"id": "preview-1"}}

        monkeypatch.setattr(model, "_rpc", rpc)
        await model._start_new_thread()
        model._started = True
        assert await model.understand("observe", paths) == CONTEXT
        await asyncio.gather(fast.aclose(), slow.aclose(), model.aclose())

    asyncio.run(asyncio.wait_for(run(), 2))


@pytest.mark.parametrize("action_provider", ["codex", "deepseek"])
@pytest.mark.parametrize("understanding_provider", ["codex", "deepseek"])
def test_replay_provider_model_and_effort_overrides(action_provider, understanding_provider):
    args = _args(
        "--task-understanding",
        "--understanding-provider",
        understanding_provider,
        "--understanding-model",
        "observer",
        "--understanding-effort",
        "medium",
        provider=action_provider,
    )
    fast, slow = _build_clients(args, "delta")
    summary = _build_understanding(args, fast)
    assert (fast.model, slow.model, summary.model) == ("model", "planner", "observer")
    assert summary.cfg.reflect_effort == "medium" and summary.cfg is not fast.cfg
    if understanding_provider == "codex":
        assert isinstance(summary, CodexTerraClient) and summary.cfg.isolated_planner
    else:
        assert isinstance(summary, DeepSeekRuaClient)
        assert summary._client.timeout.read is None and summary._client.timeout.connect == 10
        if action_provider == "deepseek":
            assert fast._client.timeout.read == 45 and slow._client.timeout.read == 45

    async def close():
        await asyncio.gather(fast.aclose(), slow.aclose(), summary.aclose())

    asyncio.run(close())


def test_codex_uses_isolated_context_thread_and_ordered_images(monkeypatch):
    async def run():
        fast, slow, summary = _clients("codex")
        paths = ["front1.jpg", "front2.jpg", "front3.jpg", "wrist3.jpg"]

        async def rpc(method, params):
            if method == "thread/start":
                assert params["environments"] == [] and params["dynamicTools"] == []
                assert params["baseInstructions"] == TASK_UNDERSTANDING_SYSTEM_PROMPT
                return {"thread": {"id": "summary"}}
            assert method == "turn/start" and params["threadId"] == "summary"
            assert params["outputSchema"] == TASK_CONTEXT_OUTPUT_SCHEMA
            assert params["effort"] == "low"
            assert [i["path"] for i in params["input"][1:]] == paths
            summary._turn_queue.put_nowait(("delta", json.dumps(CONTEXT.to_dict())))
            summary._turn_queue.put_nowait(("done", "completed"))
            return {"turn": {"id": "test-turn"}}

        monkeypatch.setattr(summary, "_rpc", rpc)
        await summary._start_new_thread()
        summary._started = True
        assert await summary.understand("observe", paths) == CONTEXT
        await asyncio.gather(fast.aclose(), slow.aclose(), summary.aclose())

    asyncio.run(run())


def test_codex_replay_filters_other_provider_credentials_and_wakes_on_disconnect(monkeypatch):
    async def run():
        model = _build_understanding(_args("--task-understanding"), None)
        stdout, stderr = asyncio.StreamReader(), asyncio.StreamReader()
        pending = asyncio.Event()

        async def spawn(*args, env, **kwargs):
            assert "DEEPSEEK_API_KEY" not in env
            assert "DEEPSEEK_BASE_URL" not in env
            return SimpleNamespace(stdout=stdout, stderr=stderr, returncode=0)

        async def rpc(method, params):
            if method == "initialize":
                return {}
            if method == "thread/start":
                return {"thread": {"id": "preview"}}
            assert method == "turn/start"
            pending.set()
            return {"turn": {"id": "1"}}

        async def send(data):
            assert data["method"] == "initialized"

        monkeypatch.setenv("DEEPSEEK_API_KEY", "test-only")
        monkeypatch.setenv("DEEPSEEK_BASE_URL", "https://example.invalid")
        monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
        monkeypatch.setattr(model, "_rpc", rpc)
        monkeypatch.setattr(model, "_send", send)
        await model.start()
        turn = asyncio.create_task(model.understand("observe", ["sample.jpg"]))
        await pending.wait()
        stdout.feed_eof()
        with pytest.raises(RuntimeError, match="exited"):
            await turn
        await model.aclose()

    asyncio.run(asyncio.wait_for(run(), 1))


def test_codex_replay_cancellation_interrupts_the_provider(monkeypatch):
    async def run():
        model = _build_understanding(_args("--task-understanding"), None)
        model._thread_id, model._started = "preview", True
        started = asyncio.Event()
        calls = []

        async def rpc(method, params):
            calls.append(method)
            if method == "turn/start":
                started.set()
                return {"turn": {"id": "1"}}
            assert params == {"threadId": "preview", "turnId": "1"}

        monkeypatch.setattr(model, "_rpc", rpc)
        turn = asyncio.create_task(model.understand("observe", ["sample.jpg"]))
        await started.wait()
        turn.cancel()
        with pytest.raises(asyncio.CancelledError):
            await turn
        assert calls == ["turn/start", "turn/interrupt"] and model._turn_queue is None
        await model.aclose()

    asyncio.run(asyncio.wait_for(run(), 1))


def test_codex_usage_is_unknown_until_reported_and_accumulates_across_ephemeral_threads(monkeypatch):
    async def run():
        model = _build_understanding(_args("--task-understanding"), None)
        threads = iter(("first", "second"))

        async def rpc(method, params):
            assert method == "thread/start"
            return {"thread": {"id": next(threads)}}

        async def report(thread, inputs, outputs):
            totals = {"inputTokens": inputs, "outputTokens": outputs}
            payload = {"threadId": thread, "tokenUsage": {"total": totals}}
            msg = {"method": "thread/tokenUsage/updated", "params": payload}
            stdout.feed_data(json.dumps(msg).encode() + b"\n")
            await asyncio.sleep(0)

        stdout = asyncio.StreamReader()
        model._proc = SimpleNamespace(stdout=stdout, returncode=0)
        model._reader_task = asyncio.create_task(model._stdout_reader())
        monkeypatch.setattr(model, "_rpc", rpc)
        await model._start_new_thread()
        assert model.total_usage is None
        await report("first", 10, 2)
        await report("first", 12, 4)
        await report("first", 12, 4)
        assert model.total_usage == {"input_tokens": 12, "output_tokens": 4}
        await model._start_new_thread()
        await report("first", 15, 9)
        await report("second", 20, 3)
        await report("second", 5, None)
        assert model.total_usage == {"input_tokens": 32, "output_tokens": 7}
        await model.aclose()

    asyncio.run(run())


@pytest.mark.parametrize("effort", ["", "high"])
def test_deepseek_keeps_four_ordered_images_in_its_own_session(tmp_path, effort):
    async def run():
        fast, slow, summary = _clients("deepseek", effort)
        summary.cfg.api_key = "test-only"
        paths = [tmp_path / f"{i}.jpg" for i in range(4)]
        for p in paths:
            p.write_bytes(p.name.encode())
        calls = []

        async def handler(request):
            body = json.loads(request.content)
            calls.append(body)
            assert body["response_format"] == {"type": "json_object"}
            if effort:
                assert body["reasoning_effort"] == effort
            else:
                assert body["thinking"] == {"type": "disabled"}
            system, user = body["messages"]
            assert system["content"] == TASK_UNDERSTANDING_SYSTEM_PROMPT
            data = [item["image_url"]["url"].split(",", 1)[1] for item in user["content"][1:]]
            assert [base64.b64decode(item) for item in data] == [p.read_bytes() for p in paths]
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": json.dumps(CONTEXT.to_dict())}}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 2},
                },
            )

        await summary.aclose()
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            client = DeepSeekRuaClient(summary.cfg, http_client=http)
            for goal in ("first", "replacement"):
                await client.reset_thread()
                assert await client.understand(goal, list(map(str, paths))) == CONTEXT
            assert len(calls) == 2
            assert client.total_usage == {"input_tokens": 10, "output_tokens": 4}
        assert not fast.last_usage and not slow.last_usage
        await asyncio.gather(fast.aclose(), slow.aclose())

    asyncio.run(run())


def test_usage_counts_each_turn_once_including_invalid_and_http_errors():
    async def run():
        statuses = iter([200, 200, 429, 400])

        async def handler(request):
            status = next(statuses)
            stats = {"prompt_tokens": 15, "completion_tokens": 3}
            if status != 200:
                return httpx.Response(status, json={"error": "private", "usage": stats})
            if json.loads(request.content)["stream"]:
                chunk = "data: " + json.dumps({"usage": stats}) + "\n\n"
                return httpx.Response(200, text=chunk + chunk + "data: [DONE]\n\n")
            return httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}], "usage": stats})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            client = DeepSeekRuaClient(DeepSeekRuaConfig(api_key="test"), http_client=http)
            assert [s async for s in client.stream_fast_action("act")] == []
            assert client.total_usage == {"input_tokens": 15, "output_tokens": 3}
            with pytest.raises(ValueError):
                await client.understand("invalid", [])
            with pytest.raises(RuntimeError, match="429"):
                await client.plan("failed")
            with pytest.raises(RuntimeError, match="400"):
                _ = [s async for s in client.stream_fast_action("failed")]
            assert client.total_usage == {"input_tokens": 60, "output_tokens": 12}

    asyncio.run(run())
