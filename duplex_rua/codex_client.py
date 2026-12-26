"""Interruptible streaming Vision-LLM client backed by Codex CLI ``app-server``.

Connects to a persistent local ``codex app-server --listen stdio://`` process
running ``gpt-6.1-terra`` on a single ephemeral multi-turn thread so Fast Action
and Slow Reflector turns share server-side KV-cache context and support instant
``turn/interrupt`` preemption when the user switches commands mid-execution.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

from .prompts import RUA_SYSTEM_PROMPT
from .reflection import REFLECTION_OUTPUT_SCHEMA, parse_reflection_json
from .types import RuaReflection


@dataclass
class CodexTerraConfig:
    """Configuration for driving Codex ``gpt-6.1-terra`` via ``codex app-server``."""

    codex_bin: str = "codex"
    model: str = "gpt-6.1-terra"
    fast_effort: str = "low"
    reflect_effort: str = "low"
    image_detail: str = "high"
    rpc_timeout_s: float = 90.0
    system_prompt: str = RUA_SYSTEM_PROMPT


class CodexTerraClient:
    """Persistent async JSON-RPC v2 client for Codex ``gpt-6.1-terra``."""

    def __init__(self, cfg: CodexTerraConfig | None = None):
        self.cfg = cfg or CodexTerraConfig()
        self.model = self.cfg.model
        self.last_ttft_ms: float | None = None

        self._proc: asyncio.subprocess.Process | None = None
        self._reader_task: asyncio.Task[None] | None = None
        self._stderr_task: asyncio.Task[None] | None = None
        self._write_lock = asyncio.Lock()
        self._req_id = 0
        self._pending_rpcs: dict[int, asyncio.Future[Any]] = {}
        self._thread_id: str | None = None
        self._active_turn_id: str | None = None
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
        res = await self._rpc(
            "thread/start",
            {
                "model": self.cfg.model,
                "ephemeral": True,
                "approvalPolicy": "never",
                "sandbox": "read-only",
                "baseInstructions": self.cfg.system_prompt,
            },
        )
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

    async def _stdout_reader(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        try:
            while True:
                line = await self._proc.stdout.readline()
                if not line:
                    err = RuntimeError(
                        "Codex app-server exited unexpectedly: " + " | ".join(self._stderr_tail[-5:])
                    )
                    for fut in list(self._pending_rpcs.values()):
                        if not fut.done():
                            fut.set_exception(err)
                    if self._turn_queue is not None:
                        self._turn_queue.put_nowait(("error", err))
                    return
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
                q = self._turn_queue
                if q is None:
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
        except asyncio.CancelledError:
            raise

    def _build_input_items(self, prompt_text: str, image_paths: list[str] | None) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = [{"type": "text", "text": prompt_text}]
        for img_path in image_paths or []:
            items.append({"type": "localImage", "path": str(img_path), "detail": self.cfg.image_detail})
        return items

    async def interrupt_active_turn(self) -> bool:
        """Immediately abort an in-flight ``gpt-6.1-terra`` turn via ``turn/interrupt``."""
        tid = self._thread_id
        turn_id = self._active_turn_id
        if not tid or not turn_id:
            return False
        try:
            await self._rpc("turn/interrupt", {"threadId": tid, "turnId": turn_id})
        except Exception:
            pass
        if self._turn_queue is not None:
            self._turn_queue.put_nowait(("done", "interrupted"))
        return True

    async def stream_fast_action(
        self,
        prompt_text: str,
        image_paths: list[str] | None = None,
    ) -> AsyncIterator[str]:
        """Start a streaming ``FAST_ACTION`` turn on ``gpt-6.1-terra`` and yield text deltas."""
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
        if not self._started:
            await self.start()
        assert self._thread_id is not None

        q: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
        self._turn_queue = q
        t0 = time.perf_counter()
        chunks: list[str] = []

        try:
            turn_res = await self._rpc(
                "turn/start",
                {
                    "threadId": self._thread_id,
                    "model": self.cfg.model,
                    "effort": self.cfg.reflect_effort,
                    "outputSchema": REFLECTION_OUTPUT_SCHEMA,
                    "input": self._build_input_items(prompt_text, image_paths),
                },
            )
            self._active_turn_id = turn_res["turn"]["id"]

            while True:
                kind, payload = await asyncio.wait_for(q.get(), timeout=self.cfg.rpc_timeout_s)
                if kind == "delta":
                    chunks.append(str(payload))
                elif kind == "done":
                    break
                elif kind == "error":
                    raise payload
        except asyncio.CancelledError:
            await self.interrupt_active_turn()
            raise
        finally:
            self._active_turn_id = None
            if self._turn_queue is q:
                self._turn_queue = None

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        raw = "".join(chunks).strip()
        return parse_reflection_json(raw, elapsed_ms=elapsed_ms)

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
