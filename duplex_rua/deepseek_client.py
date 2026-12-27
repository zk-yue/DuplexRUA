"""DeepSeek sessions for streaming actions with verification, or independent visual planning."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import re
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeVar

import httpx

from .prompts import RUA_SYSTEM_PROMPT
from .reflection import parse_plan_json, parse_reflection_json, parse_task_context_json
from .types import RuaPlan, RuaReflection, TaskContext

_Result = TypeVar("_Result", RuaPlan, RuaReflection, TaskContext)

# Only measured evidence from the runtime belongs next to an older camera pair.
# Leave custom prompts intact if they don't supply this observation block.
_OBSERVATION = re.compile(
    r"^(?:RGB pair #.*|No images available)\n(?:- .*\n)*- Real-time clock: .*", re.MULTILINE
)


class IncompleteJSONResponse(ValueError):
    """The provider exhausted the output budget or returned no structured content."""


def load_dotenv_file(path: Path | str) -> dict[str, str]:
    """Load key=value pairs from a local env file into ``os.environ`` (without overwriting)."""
    p = Path(path)
    loaded: dict[str, str] = {}
    if not p.is_file():
        return loaded
    for raw_line in p.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val
            loaded[key] = val
    return loaded


def _image_path_to_data_url(path: str) -> str:
    raw = Path(path).read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    mime = "image/png" if path.lower().endswith(".png") else "image/jpeg"
    return f"data:{mime};base64,{b64}"


@dataclass
class DeepSeekRuaConfig:
    """Configuration for driving DeepSeek-V4.1-Flash (or any OpenAI-compatible VLM)."""

    base_url: str = ""
    model: str = ""
    api_key: str = field(default="", repr=False)
    timeout_s: float | None = 45.0
    fast_max_tokens: int = 384
    reflect_max_tokens: int = 1024
    reflect_effort: str = "low"
    max_kept_image_turns: int = 5
    system_prompt: str = RUA_SYSTEM_PROMPT
    compact_history: bool = False

    def resolved(self) -> DeepSeekRuaConfig:
        if self.compact_history and self.max_kept_image_turns < 1:
            raise ValueError("Compact history requires a positive observation window")
        key = (self.api_key or os.environ.get("DEEPSEEK_API_KEY", "")).strip()
        base_url = (
            (self.base_url or os.environ.get("DEEPSEEK_BASE_URL", "") or "https://api.deepseek.com/v1")
            .strip()
            .rstrip("/")
        )
        model = (self.model or os.environ.get("DEEPSEEK_MODEL", "") or "deepseek-flash").strip()
        return DeepSeekRuaConfig(
            base_url=base_url,
            model=model,
            api_key=key,
            timeout_s=self.timeout_s,
            fast_max_tokens=self.fast_max_tokens,
            reflect_max_tokens=self.reflect_max_tokens,
            reflect_effort=self.reflect_effort,
            max_kept_image_turns=self.max_kept_image_turns,
            system_prompt=self.system_prompt,
            compact_history=self.compact_history,
        )


class DeepSeekRuaClient:
    """Async streaming dual-mode client for ``deepseek-flash`` with prefix-cache memory."""

    def __init__(
        self,
        cfg: DeepSeekRuaConfig | None = None,
        *,
        http_client: httpx.AsyncClient | None = None,
    ):
        self.cfg = (cfg or DeepSeekRuaConfig()).resolved()
        self.model = self.cfg.model
        self.last_ttft_ms: float | None = None
        self.last_usage: dict[str, Any] = {}
        self.total_usage = {"input_tokens": 0, "output_tokens": 0}

        self._owns_client = http_client is None
        self._client = http_client or httpx.AsyncClient(
            timeout=httpx.Timeout(self.cfg.timeout_s, connect=10.0),
        )
        self._messages: list[dict[str, Any]] = [{"role": "system", "content": self.cfg.system_prompt}]
        self._active_cancel = asyncio.Event()
        self._active_resp: httpx.Response | None = None
        self._json_request: asyncio.Task[httpx.Response] | None = None
        self._in_flight: bool = False

    def _count_usage(self) -> None:
        # Streaming responses may repeat cumulative counts. Count the final report once per call.
        totals = self.total_usage.copy()
        for source, key in (("prompt_tokens", "input_tokens"), ("completion_tokens", "output_tokens")):
            tokens = self.last_usage.get(source, self.last_usage.get(key))
            if type(tokens) is int and tokens >= 0:
                totals[key] += tokens
        self.total_usage = totals

    def _read_error_usage(self, response: httpx.Response) -> None:
        """Account for provider-reported tokens even if a request failed."""
        try:
            body = response.json()
        except ValueError:
            return
        if isinstance(body, dict) and isinstance(body.get("usage"), dict):
            self.last_usage = body["usage"]

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.cfg.api_key:
            headers["Authorization"] = f"Bearer {self.cfg.api_key}"
        return headers

    def _endpoint(self) -> str:
        base = self.cfg.base_url.rstrip("/")
        return f"{base}/chat/completions"

    async def start(self) -> None:
        if not self.cfg.api_key:
            raise ValueError("Missing DeepSeek API key. Set DEEPSEEK_API_KEY in environment or .env.local.")

    async def reset_thread(self) -> None:
        await self.interrupt_active_turn()
        self._messages = [{"role": "system", "content": self.cfg.system_prompt}]

    def _compact_history(self) -> None:
        """Allow two turns of prefix reuse between compactions."""
        if self.cfg.compact_history:
            # Count even turns without a camera. After appending a user, history
            # is system + completed (user, assistant) pairs + current user.
            keep = self.cfg.max_kept_image_turns
            turns = len(self._messages) // 2
            if turns > keep + 2:
                del self._messages[1 : 1 + 2 * (turns - keep)]
            return
        img_turn_indices = [
            idx
            for idx, msg in enumerate(self._messages)
            if idx > 0
            and msg.get("role") == "user"
            and isinstance(msg.get("content"), list)
            and any(isinstance(p, dict) and p.get("type") == "image_url" for p in msg["content"])
        ]
        # Only compact once we exceed `max_kept_image_turns + 2` so short runs get 100% prefix cache hit.
        if len(img_turn_indices) <= self.cfg.max_kept_image_turns + 2:
            return
        to_strip = img_turn_indices[: -self.cfg.max_kept_image_turns]
        for idx in to_strip:
            parts = self._messages[idx]["content"]
            texts = [p.get("text", "") for p in parts if isinstance(p, dict) and p.get("type") == "text"]
            self._messages[idx] = {
                "role": "user",
                "content": "\n".join(texts).strip() + "\n[earlier camera frames compacted]",
            }

    def _append_user(self, prompt_text: str, image_paths: list[str] | None) -> None:
        if len(self._messages) > 1 and self._messages[-1].get("role") == "user":
            self._messages.append({"role": "assistant", "content": "# interrupted before reply"})
        if image_paths:
            parts: list[dict[str, Any]] = [{"type": "text", "text": prompt_text}]
            for p in image_paths:
                parts.append({"type": "image_url", "image_url": {"url": _image_path_to_data_url(p)}})
            self._messages.append({"role": "user", "content": parts})
        else:
            self._messages.append({"role": "user", "content": prompt_text})
        self._compact_history()

    def _append_assistant(self, text: str) -> None:
        if self.cfg.compact_history:
            # The next request supplies the goal and actual execution feedback.
            # Do not carry forward old offsets, advice or repeated action lists.
            user = self._messages[-1]
            content = user["content"]
            prompt = content[0]["text"] if isinstance(content, list) else content
            observation = _OBSERVATION.search(prompt)
            if observation:
                prior = (
                    "Prior observation. Check actual motion against the proposed response.\n" + observation[0]
                )
                if isinstance(content, list):
                    content[0]["text"] = prior
                else:
                    user["content"] = prior
        self._messages.append({"role": "assistant", "content": text or "noop"})

    async def interrupt_active_turn(self) -> bool:
        """Immediately abort an in-flight HTTP stream or structured request."""
        if not self._in_flight:
            return False
        self._active_cancel.set()
        if self._json_request is not None:
            self._json_request.cancel()
        resp = self._active_resp
        if resp is not None:
            try:
                await resp.aclose()
            except Exception:
                pass
        return True

    async def stream_fast_action(
        self,
        prompt_text: str,
        image_paths: list[str] | None = None,
    ) -> AsyncIterator[str]:
        """Stream no-CoT ``FAST_ACTION`` deltas."""
        await self.start()
        self._append_user(prompt_text, image_paths)
        messages = self._messages
        self._active_cancel.clear()
        self._in_flight = True
        self.last_ttft_ms = None
        self.last_usage = {}
        t0 = time.perf_counter()
        chunks: list[str] = []

        payload: dict[str, Any] = {
            "model": self.cfg.model,
            "messages": self._messages,
            "stream": True,
            "stream_options": {"include_usage": True},
            "temperature": 0.1,
            "max_tokens": self.cfg.fast_max_tokens,
            "thinking": {"type": "disabled"},
        }

        try:
            async with self._client.stream(
                "POST", self._endpoint(), headers=self._headers(), json=payload
            ) as resp:
                self._active_resp = resp
                if resp.status_code != 200:
                    await resp.aread()
                    self._read_error_usage(resp)
                    raise RuntimeError(f"DeepSeek API HTTP {resp.status_code}")
                async for line in resp.aiter_lines():
                    if self._active_cancel.is_set():
                        break
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if not data_str or data_str == "[DONE]":
                        break
                    try:
                        obj = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(obj.get("usage"), dict) and obj["usage"]:
                        self.last_usage.update(obj["usage"])
                    choices = obj.get("choices") or []
                    if not choices:
                        continue
                    delta = (choices[0].get("delta") or {}).get("content") or ""
                    if delta:
                        if self.last_ttft_ms is None:
                            self.last_ttft_ms = (time.perf_counter() - t0) * 1000.0
                        chunks.append(delta)
                        yield delta
        except (asyncio.CancelledError, httpx.StreamClosed, httpx.ReadError):
            if not self._active_cancel.is_set():
                raise
        finally:
            self._count_usage()
            self._active_resp = None
            self._in_flight = False
            reply = "".join(chunks).strip()
            if messages is self._messages:
                if self._active_cancel.is_set():
                    reply = (reply + "\n# interrupted by user").strip()
                self._append_assistant(reply)

    async def reflect_low_thinking(
        self,
        prompt_text: str,
        image_paths: list[str] | None = None,
    ) -> RuaReflection:
        """Run low-thinking JSON verification on the action session's history."""
        t0 = time.perf_counter()

        def parse(content: str) -> RuaReflection:
            return parse_reflection_json(content, elapsed_ms=(time.perf_counter() - t0) * 1000.0)

        try:
            return await self._json_turn(prompt_text, image_paths, parse)
        except IncompleteJSONResponse:
            if self.cfg.reflect_effort == "none":
                raise
            # A long reasoning trace can consume the entire response budget.
            # Retry verification once on the same evidence, never replay motion.
            return await self._json_turn(prompt_text, image_paths, parse, disable_thinking=True)

    async def plan(self, prompt_text: str, image_paths: list[str] | None = None) -> RuaPlan:
        """Use a dedicated planner session, independent of the controller's action history."""
        return await self._json_turn(prompt_text, image_paths, parse_plan_json)

    async def understand(self, prompt_text: str, image_paths: list[str]) -> TaskContext:
        """Analyze a single sequence without retries, independent of action and planning turns."""
        return await self._json_turn(prompt_text, image_paths, parse_task_context_json)

    async def _json_turn(
        self,
        prompt_text: str,
        image_paths: list[str] | None,
        parse: Callable[[str], _Result],
        *,
        disable_thinking: bool = False,
    ) -> _Result:
        await self.start()
        self._append_user(prompt_text, image_paths)
        messages = self._messages
        self._active_cancel.clear()
        self._in_flight = True
        self.last_usage = {}

        payload: dict[str, Any] = {
            "model": self.cfg.model,
            "messages": self._messages,
            "stream": False,
            "temperature": 0.1,
            "max_tokens": self.cfg.reflect_max_tokens,
            "response_format": {"type": "json_object"},
        }
        if disable_thinking or self.cfg.reflect_effort == "none":
            payload["thinking"] = {"type": "disabled"}
        else:
            payload["reasoning_effort"] = self.cfg.reflect_effort
        request = asyncio.create_task(
            self._client.post(self._endpoint(), headers=self._headers(), json=payload)
        )
        self._json_request = request
        try:
            resp = await request
            if self._active_cancel.is_set() or messages is not self._messages:
                raise asyncio.CancelledError
            if resp.status_code != 200:
                self._read_error_usage(resp)
                raise RuntimeError(f"DeepSeek JSON turn HTTP {resp.status_code}")
            body = resp.json()
            if isinstance(body.get("usage"), dict):
                self.last_usage = body["usage"]
            choice = (body.get("choices") or [{}])[0]
            content = (choice.get("message") or {}).get("content") or ""
            if choice.get("finish_reason") == "length" or not content.strip():
                raise IncompleteJSONResponse("No complete JSON response within the output budget")
            result = parse(content)
            self._append_assistant(content.strip())
            return result
        except BaseException:
            # An interrupted or malformed reply is not evidence for a later visual decision.
            messages.pop()
            raise
        finally:
            self._count_usage()
            if self._json_request is request:
                self._json_request = None
                self._in_flight = False

    async def aclose(self) -> None:
        await self.interrupt_active_turn()
        if self._owns_client:
            await self._client.aclose()
