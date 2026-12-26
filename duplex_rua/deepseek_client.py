"""Streaming action generation and JSON verification on a shared DeepSeek chat history."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from .prompts import RUA_SYSTEM_PROMPT
from .reflection import parse_reflection_json
from .types import RuaReflection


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
    timeout_s: float = 45.0
    fast_max_tokens: int = 384
    reflect_max_tokens: int = 1024
    reflect_effort: str = "low"
    max_kept_image_turns: int = 5
    system_prompt: str = RUA_SYSTEM_PROMPT

    def resolved(self) -> DeepSeekRuaConfig:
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

        self._owns_client = http_client is None
        self._client = http_client or httpx.AsyncClient(
            timeout=httpx.Timeout(self.cfg.timeout_s, connect=10.0),
        )
        self._messages: list[dict[str, Any]] = [{"role": "system", "content": self.cfg.system_prompt}]
        self._active_cancel = asyncio.Event()
        self._active_resp: httpx.Response | None = None
        self._in_flight: bool = False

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

    def _compact_old_images(self) -> None:
        """Hysteresis image compaction: strip base64 images from oldest turns once budget exceeded."""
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
        self._compact_old_images()

    def _append_assistant(self, text: str) -> None:
        self._messages.append({"role": "assistant", "content": text or "noop"})

    async def interrupt_active_turn(self) -> bool:
        """Immediately abort an in-flight HTTP stream."""
        if not self._in_flight:
            return False
        self._active_cancel.set()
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
                    err_body = (await resp.aread()).decode("utf-8", errors="replace")[:400]
                    raise RuntimeError(f"DeepSeek API HTTP {resp.status_code}: {err_body}")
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
                    if obj.get("usage"):
                        self.last_usage = dict(obj["usage"])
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
            self._active_resp = None
            self._in_flight = False
            reply = "".join(chunks).strip()
            if self._active_cancel.is_set():
                self._append_assistant((reply + "\n# interrupted by user").strip())
            else:
                self._append_assistant(reply or "noop")

    async def reflect_low_thinking(
        self,
        prompt_text: str,
        image_paths: list[str] | None = None,
    ) -> RuaReflection:
        """Run low-thinking JSON verification on the shared append-only history."""
        await self.start()
        self._append_user(prompt_text, image_paths)
        self._active_cancel.clear()
        self._in_flight = True
        t0 = time.perf_counter()

        payload: dict[str, Any] = {
            "model": self.cfg.model,
            "messages": self._messages,
            "stream": False,
            "temperature": 0.1,
            "max_tokens": self.cfg.reflect_max_tokens,
            "reasoning_effort": self.cfg.reflect_effort,
            "response_format": {"type": "json_object"},
        }
        try:
            resp = await self._client.post(self._endpoint(), headers=self._headers(), json=payload)
            if resp.status_code != 200:
                raise RuntimeError(f"DeepSeek Reflect HTTP {resp.status_code}: {resp.text[:400]}")
            body = resp.json()
            self.last_usage = dict(body.get("usage") or {})
            content = ((body.get("choices") or [{}])[0].get("message") or {}).get("content") or "{}"
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            reflection = parse_reflection_json(content, elapsed_ms=elapsed_ms)
            self._append_assistant(content.strip())
            return reflection
        except BaseException:
            self._append_assistant(
                '{"task_completed":false,"should_continue":false,'
                '"next_action_plan":"","reason":"interrupted"}'
            )
            raise
        finally:
            self._in_flight = False

    async def aclose(self) -> None:
        await self.interrupt_active_turn()
        if self._owns_client:
            await self._client.aclose()
