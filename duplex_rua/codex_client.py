"""Interruptible streaming Vision-LLM client backed by Codex CLI ``app-server``.

Each instance runs one ephemeral multi-turn thread. Actions and verification share
context. Visual planning and initial analysis use independent clients and interrupts.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

from .prompts import RUA_SYSTEM_PROMPT
from .reflection import (
    PLAN_OUTPUT_SCHEMA,
    REFLECTION_OUTPUT_SCHEMA,
    TASK_CONTEXT_OUTPUT_SCHEMA,
    parse_plan_json,
    parse_reflection_json,
    parse_task_context_json,
)
from .types import RuaPlan, RuaReflection, TaskContext


@dataclass
class CodexTerraConfig:
    """Configuration for a vision model served through ``codex app-server``."""

    codex_bin: str = "codex"
    model: str = "gpt-6.1-terra"
    fast_effort: str = "low"
    reflect_effort: str = "low"
    image_detail: str = "high"
    rpc_timeout_s: float = 90.0
    system_prompt: str = RUA_SYSTEM_PROMPT
    isolated_planner: bool = False


class CodexTerraClient:
    """Persistent async JSON-RPC v2 client for Codex models."""

    def __init__(self, cfg: CodexTerraConfig | None = None):
        self.cfg = cfg or CodexTerraConfig()
        self.model = self.cfg.model
        self.last_ttft_ms: float | None = None
        self.total_usage: dict[str, int] | None = None
        self._usage_offset = {"input_tokens": 0, "output_tokens": 0}

        self._proc: asyncio.subprocess.Process | None = None
        self._reader_task: asyncio.Task[None] | None = None
        self._stderr_task: asyncio.Task[None] | None = None
        self._write_lock = asyncio.Lock()
        self._req_id = 0
        self._pending_rpcs: dict[int, asyncio.Future[Any]] = {}
        self._thread_id: str | None = None
        self._active_turn_id: str | None = None
        self._interrupting: set[str] = set()
        self._turn_queue: asyncio.Queue[tuple[str, Any]] | None = None
        self._started = False
        self._stderr_tail: list[str] = []

    async def start(self) -> None:
        if self._started and self._proc is not None and self._proc.returncode is None:
            return
        self._proc = await asyncio.create_subprocess_exec(
            self.cfg.codex_bin,
            "app-server",
            "--listen",
            "stdio://",
            # Only the HTTP clients need credentials for other providers.
            env={
                key: value
                for key, value in os.environ.items()
                if not key.startswith(("DEEPSEEK_", "ANTHROPIC_", "GEMINI_", "OPENROUTER_"))
                and key != "GOOGLE_API_KEY"
            },
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            limit=8 * 1024 * 1024,
        )
        self._reader_task = asyncio.create_task(self._stdout_reader(), name="codex-stdout-reader")
        self._stderr_task = asyncio.create_task(self._stderr_reader(), name="codex-stderr-reader")

        await self._rpc(
            "initialize",
            {
                "clientInfo": {"name": "duplex_rua", "version": "0.1.0"},
                "capabilities": {"experimentalApi": True},
            },
        )
        await self._send({"jsonrpc": "2.0", "method": "initialized", "params": {}})
        await self._start_new_thread()
        self._started = True

    async def _start_new_thread(self) -> None:
        params: dict[str, Any] = {
            "model": self.cfg.model,
            "ephemeral": True,
            "approvalPolicy": "never",
            "sandbox": "read-only",
            "baseInstructions": self.cfg.system_prompt,
        }
        if self.cfg.isolated_planner:
            params.update(
                allowProviderModelFallback=False,
                environments=[],
                isolatedDynamicTools=True,
                dynamicTools=[],
                developerInstructions="Use only the attached observations. Do not use any tools.",
            )
        res = await self._rpc("thread/start", params)
        if self.cfg.isolated_planner:
            if res.get("isolatedDynamicTools") is False:
                raise RuntimeError("Codex did not isolate the visual analysis thread")
            if res.get("model", self.cfg.model) != self.cfg.model:
                raise RuntimeError("Codex substituted a different visual analysis model")
        if self.total_usage is not None:
            self._usage_offset = self.total_usage
        self._thread_id = res["thread"]["id"]
        self._active_turn_id = None

    async def reset_thread(self) -> None:
        """Interrupt any in-flight turn and allocate a clean ephemeral thread."""
        await self.interrupt_active_turn()
        if not self._started:
            await self.start()
            return
        await self._start_new_thread()

    async def _send(self, payload: dict[str, Any]) -> None:
        if self._proc is None or self._proc.stdin is None:
            raise RuntimeError("Codex app-server is not running")
        data = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
        async with self._write_lock:
            self._proc.stdin.write(data)
            await self._proc.stdin.drain()

    async def _rpc(self, method: str, params: dict[str, Any]) -> Any:
        loop = asyncio.get_running_loop()
        self._req_id += 1
        req_id = self._req_id
        fut: asyncio.Future[Any] = loop.create_future()
        self._pending_rpcs[req_id] = fut
        try:
            await self._send({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params})
            return await asyncio.wait_for(fut, timeout=self.cfg.rpc_timeout_s)
        finally:
            self._pending_rpcs.pop(req_id, None)

    async def _stderr_reader(self) -> None:
        assert self._proc is not None and self._proc.stderr is not None
        try:
            while True:
                line = await self._proc.stderr.readline()
                if not line:
                    return
                text = line.decode("utf-8", errors="replace").strip()
                if text:
                    self._stderr_tail.append(text)
                    if len(self._stderr_tail) > 30:
                        self._stderr_tail = self._stderr_tail[-30:]
        except asyncio.CancelledError:
            raise

    def _record_usage(self, params: dict[str, Any]) -> None:
        """Replace the current thread's cumulative counts, preserving totals from earlier goals."""
        if not self._thread_id or params.get("threadId") != self._thread_id:
            return
        usage = params.get("tokenUsage")
        totals = usage.get("total") if isinstance(usage, dict) else None
        if not isinstance(totals, dict):
            return
        inputs, outputs = totals.get("inputTokens"), totals.get("outputTokens")
        if type(inputs) is int and type(outputs) is int and inputs >= 0 and outputs >= 0:
            self.total_usage = {
                "input_tokens": self._usage_offset["input_tokens"] + inputs,
                "output_tokens": self._usage_offset["output_tokens"] + outputs,
            }

    async def _stdout_reader(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        try:
            while True:
                line = await self._proc.stdout.readline()
                if not line:
                    raise RuntimeError("Codex app-server exited unexpectedly")
                try:
                    msg = json.loads(line.decode("utf-8"))
                except json.JSONDecodeError:
                    continue

                # 1. Response to one of our outgoing RPC calls.
                if "id" in msg and "method" not in msg:
                    fut = self._pending_rpcs.get(msg["id"])
                    if fut is not None and not fut.done():
                        if "error" in msg:
                            fut.set_exception(RuntimeError(f"Codex RPC error: {msg['error']}"))
                        else:
                            fut.set_result(msg.get("result"))
                    continue

                # 2. Unexpected server-initiated tool/approval request -> decline cleanly.
                method = msg.get("method", "")
                if "id" in msg and method:
                    asyncio.create_task(
                        self._send(
                            {
                                "jsonrpc": "2.0",
                                "id": msg["id"],
                                "error": {
                                    "code": -32000,
                                    "message": "Coding tools disabled in RUA vision-control mode",
                                },
                            }
                        )
                    )
                    continue

                # 3. Server notifications for the active turn.
                params = msg.get("params") or {}
                if method == "thread/tokenUsage/updated":
                    # A usage notification may arrive after the turn finished.
                    self._record_usage(params)
                    continue
                q = self._turn_queue
                if q is None:
                    continue
                if params.get("threadId") and params["threadId"] != self._thread_id:
                    continue
                turn_id = params.get("turnId") or (params.get("turn") or {}).get("id")
                if self._active_turn_id and turn_id and turn_id != self._active_turn_id:
                    continue

                if method == "item/agentMessage/delta":
                    delta = params.get("delta", "")
                    if delta:
                        q.put_nowait(("delta", delta))
                elif method == "turn/completed":
                    status = (params.get("turn") or {}).get("status", "completed")
                    q.put_nowait(("done", status))
        except Exception as exc:
            # Wake even a turn waiting without a reasoning deadline when the transport dies.
            for fut in list(self._pending_rpcs.values()):
                if not fut.done():
                    fut.set_exception(exc)
            if self._turn_queue is not None:
                self._turn_queue.put_nowait(("error", exc))

    def _build_input_items(self, prompt_text: str, image_paths: list[str] | None) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = [{"type": "text", "text": prompt_text}]
        for img_path in image_paths or []:
            items.append({"type": "localImage", "path": str(img_path), "detail": self.cfg.image_detail})
        return items

    async def interrupt_active_turn(self) -> bool:
        """Immediately abort an in-flight turn via ``turn/interrupt``."""
        tid = self._thread_id
        turn_id = self._active_turn_id
        if not tid or not turn_id or turn_id in self._interrupting:
            return False
        # Runtime preemption and stream cancellation can race to interrupt one turn.
        queue = self._turn_queue
        self._interrupting.add(turn_id)
        try:
            await self._rpc("turn/interrupt", {"threadId": tid, "turnId": turn_id})
        except Exception:
            pass
        finally:
            self._interrupting.discard(turn_id)
        if queue is not None and queue is self._turn_queue:
            queue.put_nowait(("done", "interrupted"))
        return True

    async def stream_fast_action(
        self,
        prompt_text: str,
        image_paths: list[str] | None = None,
    ) -> AsyncIterator[str]:
        """Start a streaming ``FAST_ACTION`` turn and yield text deltas."""
        if not self._started:
            await self.start()
        assert self._thread_id is not None

        self.last_ttft_ms = None
        q: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
        self._turn_queue = q
        t0 = time.perf_counter()

        try:
            turn_res = await self._rpc(
                "turn/start",
                {
                    "threadId": self._thread_id,
                    "model": self.cfg.model,
                    "effort": self.cfg.fast_effort,
                    "input": self._build_input_items(prompt_text, image_paths),
                },
            )
            self._active_turn_id = turn_res["turn"]["id"]

            while True:
                kind, payload = await asyncio.wait_for(q.get(), timeout=self.cfg.rpc_timeout_s)
                if kind == "delta":
                    if self.last_ttft_ms is None:
                        self.last_ttft_ms = (time.perf_counter() - t0) * 1000.0
                    yield str(payload)
                elif kind == "done":
                    return
                elif kind == "error":
                    raise payload
        except asyncio.CancelledError:
            await self.interrupt_active_turn()
            raise
        finally:
            self._active_turn_id = None
            if self._turn_queue is q:
                self._turn_queue = None

    async def reflect_low_thinking(
        self,
        prompt_text: str,
        image_paths: list[str] | None = None,
    ) -> RuaReflection:
        """Run a schema-constrained JSON verification turn on the same persistent thread."""
        t0 = time.perf_counter()
        raw = await self._json_turn(prompt_text, image_paths, REFLECTION_OUTPUT_SCHEMA)
        return parse_reflection_json(raw, elapsed_ms=(time.perf_counter() - t0) * 1000.0)

    async def plan(self, prompt_text: str, image_paths: list[str] | None = None) -> RuaPlan:
        """Run a schema-constrained advisory turn on the independent planner thread."""
        raw = await self._json_turn(prompt_text, image_paths, PLAN_OUTPUT_SCHEMA)
        return parse_plan_json(raw)

    async def understand(self, prompt_text: str, image_paths: list[str]) -> TaskContext:
        """Analyze ordered observations on a dedicated, tool-free thread."""
        # Brief mode has its own runtime deadline. Full replay waits until completion or cancellation.
        raw = await self._json_turn(prompt_text, image_paths, TASK_CONTEXT_OUTPUT_SCHEMA, unbounded=True)
        return parse_task_context_json(raw)

    async def _json_turn(
        self,
        prompt_text: str,
        image_paths: list[str] | None,
        schema: dict[str, Any],
        *,
        unbounded: bool = False,
    ) -> str:
        if not self._started:
            await self.start()
        assert self._thread_id is not None

        q: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
        self._turn_queue = q
        chunks: list[str] = []

        try:
            turn_res = await self._rpc(
                "turn/start",
                {
                    "threadId": self._thread_id,
                    "model": self.cfg.model,
                    "effort": self.cfg.reflect_effort,
                    "outputSchema": schema,
                    "input": self._build_input_items(prompt_text, image_paths),
                },
            )
            self._active_turn_id = turn_res["turn"]["id"]

            while True:
                kind, payload = await asyncio.wait_for(
                    q.get(), timeout=None if unbounded else self.cfg.rpc_timeout_s
                )
                if kind == "delta":
                    chunks.append(str(payload))
                elif kind == "done":
                    if payload != "completed":
                        raise RuntimeError(f"Codex JSON turn ended with status {payload!r}")
                    return "".join(chunks).strip()
                elif kind == "error":
                    raise payload
        except asyncio.CancelledError:
            await self.interrupt_active_turn()
            raise
        finally:
            self._active_turn_id = None
            if self._turn_queue is q:
                self._turn_queue = None

    async def aclose(self) -> None:
        self._started = False
        if self._reader_task is not None:
            self._reader_task.cancel()
            await asyncio.gather(self._reader_task, return_exceptions=True)
            self._reader_task = None
        if self._stderr_task is not None:
            self._stderr_task.cancel()
            await asyncio.gather(self._stderr_task, return_exceptions=True)
            self._stderr_task = None
        if self._proc is not None:
            if self._proc.returncode is None:
                self._proc.terminate()
                try:
                    await asyncio.wait_for(self._proc.wait(), timeout=3.0)
                except asyncio.TimeoutError:
                    self._proc.kill()
                    await self._proc.wait()
            self._proc = None
