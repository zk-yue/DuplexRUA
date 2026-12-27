"""Check the actual request windows without sending frames to a provider."""

import argparse
import asyncio
import json

import httpx
import pytest

from duplex_rua import RuaFrameBundle, RuaHistoryStore, RuaRuntime
from duplex_rua.deepseek_client import DeepSeekRuaClient, DeepSeekRuaConfig
from duplex_rua.types import RuaPlan
from isaac.run_rua import _build_clients, _build_understanding


@pytest.mark.parametrize("planner,keep", [(False, 3), (True, 2)])
def test_delta_history_preserves_contiguous_pairs_and_only_current_advice(tmp_path, planner, keep):
    async def run():
        requests = []
        replies = []

        async def handler(request):
            body = json.loads(request.content)
            assert body["stream"] != planner
            requests.append(body["messages"])
            n = len(requests)
            if planner:
                replies.append(json.dumps(RuaPlan(f"Review {n}").to_dict()))
                return httpx.Response(200, json={"choices": [{"message": {"content": replies[-1]}}]})
            replies.append(f"move_delta 0 0 0.0{n} 0 0 0")
            event = {"choices": [{"delta": {"content": replies[-1]}}]}
            return httpx.Response(200, text=f"data: {json.dumps(event)}\n\n")

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            cfg = DeepSeekRuaConfig(
                api_key="test", compact_history=True, max_kept_image_turns=keep, system_prompt="safety"
            )
            client = DeepSeekRuaClient(cfg, http_client=http)
            runtime = RuaRuntime(object(), client, history=RuaHistoryStore(tmp_path))
            images = [tmp_path / "front.jpg", tmp_path / "wrist.jpg"]
            observations = []
            for step in range(1, 61):
                frame = RuaFrameBundle(b"", b"", seq=step, proprio={"timing": {"sim_time_s": step}})
                observations.append(runtime._format_observation(frame))
                for path in images:
                    path.write_bytes(f"{path.stem}-{step}".encode())
                prompt = f"ACTIVE USER GOAL: lift\n{observations[-1]}\nFeedback: forecast-{step}"
                paths = [str(path) for path in images]
                if planner:
                    await client.plan(prompt, paths)
                else:
                    assert [s async for s in client.stream_fast_action(prompt, paths)] == [replies[-1]]
                assert len(requests) == step
                system, *past, current = requests[-1]
                assert system == {"role": "system", "content": "safety"}
                assert current["content"][0]["text"] == prompt
                assert len(current["content"]) == 3
                assert min(step, keep) <= len(past) // 2 + 1 <= keep + 2
                assert "forecast-" not in json.dumps(past)
                assert len(past) % 2 == 0
                for i in range(0, len(past), 2):
                    idx = step - 1 - (len(past) - i) // 2
                    user, answer = past[i : i + 2]
                    assert user["role"] == "user" and observations[idx] in user["content"][0]["text"]
                    assert user["content"][1:] == requests[idx][-1]["content"][1:]
                    assert answer == {"role": "assistant", "content": replies[idx]}

    asyncio.run(run())


def test_delta_only_enables_compaction_for_action_and_planner_sessions():
    async def run():
        args = argparse.Namespace(
            provider="deepseek",
            model="test",
            base_url="https://example.invalid",
            reflect_effort="none",
            parallel_planning=True,
            planner_model="",
            planner_effort="",
            task_understanding=True,
            understanding_provider="deepseek",
            understanding_timeout=None,
            understanding_model="",
            understanding_effort="none",
        )
        for mode in ("delta", "primitive"):
            fast, planner = _build_clients(args, mode)
            observer = _build_understanding(args, fast)
            assert fast.cfg.compact_history == planner.cfg.compact_history == (mode == "delta")
            assert not observer.cfg.compact_history
            assert planner.cfg.max_kept_image_turns == 2
            assert fast.cfg.max_kept_image_turns == (3 if mode == "delta" else 5)
            await asyncio.gather(fast.aclose(), planner.aclose(), observer.aclose())

    asyncio.run(run())


def test_missing_frames_and_interrupted_streams_cannot_extend_the_window_or_cross_goals():
    async def run():
        requests = []

        async def handler(request):
            requests.append(json.loads(request.content)["messages"])
            return httpx.Response(200, text='data: {"choices":[{"delta":{"content":"move_delta"}}]}\n\n')

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            cfg = DeepSeekRuaConfig(api_key="test", compact_history=True, max_kept_image_turns=2)
            client = DeepSeekRuaClient(cfg, http_client=http)
            for step in range(10):
                assert [s async for s in client.stream_fast_action(f"old {step}")] == ["move_delta"]
                assert len(requests[-1]) <= 8
            stream = client.stream_fast_action("old goal")
            assert await anext(stream) == "move_delta"
            await client.reset_thread()
            await stream.aclose()
            assert [s async for s in client.stream_fast_action("new goal")] == ["move_delta"]
            assert requests[-1][1:] == [{"role": "user", "content": "new goal"}]

    asyncio.run(run())
