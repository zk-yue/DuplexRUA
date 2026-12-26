"""Thread-safe HTTP + Server-Sent Events (SSE) server for the RUA dashboard.

Uses Python stdlib ``ThreadingHTTPServer`` so zero additional web packages are
required inside the Isaac Sim environment.
"""

from __future__ import annotations

import asyncio
import json
import queue
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

from .runtime import RuaRuntime
from .web_ui import RUA_WEB_UI_HTML


class RuaHttpServer:
    """HTTP + SSE API exposing live RUA preset switching, telemetry, and dual cameras."""

    def __init__(
        self,
        runtime: RuaRuntime,
        loop: asyncio.AbstractEventLoop,
        *,
        host: str = "127.0.0.1",
        port: int = 8770,
    ):
        self.runtime = runtime
        self.loop = loop
        self.host = host
        self.port = port
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._shutdown = threading.Event()

    @property
    def bound_port(self) -> int:
        if self._httpd is None:
            return self.port
        return int(self._httpd.server_address[1])

    def _run_coro(self, coro: Any, timeout: float = 15.0) -> Any:
        fut = asyncio.run_coroutine_threadsafe(coro, self.loop)
        return fut.result(timeout=timeout)

    def start(self) -> None:
        server_ref = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format, *args):
                return

            def _send_json(self, code: int, payload: Any) -> None:
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def _send_bytes(self, code: int, content_type: str, data: bytes) -> None:
                self.send_response(code)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(data)

            def _read_json(self) -> dict[str, Any]:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0:
                    return {}
                raw = self.rfile.read(length)
                return json.loads(raw.decode("utf-8"))

            def _handle_sse(self) -> None:
                self.close_connection = True
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("X-Accel-Buffering", "no")
                self.send_header("Connection", "keep-alive")
                self.end_headers()

                sync_q: queue.Queue[dict[str, Any] | None] = queue.Queue(maxsize=256)

                async def _bridge(async_q: asyncio.Queue) -> None:
                    try:
                        while True:
                            ev = await async_q.get()
                            if sync_q.full():
                                try:
                                    sync_q.get_nowait()
                                except queue.Empty:
                                    pass
                            sync_q.put_nowait(ev.to_dict())
                    except asyncio.CancelledError:
                        pass

                async_q = server_ref._run_coro(_subscribe(server_ref.runtime))
                bridge_fut = asyncio.run_coroutine_threadsafe(_bridge(async_q), server_ref.loop)
                try:
                    # Send initial status snapshot immediately.
                    init_payload = {"kind": "snapshot", "status": server_ref.runtime.status()}
                    init_chunk = f"data: {json.dumps(init_payload, ensure_ascii=False)}\n\n"
                    self.wfile.write(init_chunk.encode("utf-8"))
                    self.wfile.flush()
                    while not server_ref._shutdown.is_set():
                        try:
                            item = sync_q.get(timeout=1.0)
                        except queue.Empty:
                            self.wfile.write(b": keepalive\n\n")
                            self.wfile.flush()
                            continue
                        if item is None:
                            break
                        chunk = f"data: {json.dumps(item, ensure_ascii=False)}\n\n"
                        self.wfile.write(chunk.encode("utf-8"))
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                finally:
                    bridge_fut.cancel()
                    try:
                        server_ref._run_coro(_unsubscribe(server_ref.runtime, async_q), timeout=2.0)
                    except Exception:
                        pass

            def do_GET(self) -> None:
                path = urlparse(self.path).path
                if path in ("/", "/index.html"):
                    self._send_bytes(
                        HTTPStatus.OK, "text/html; charset=utf-8", RUA_WEB_UI_HTML.encode("utf-8")
                    )
                    return
                if path == "/api/health":
                    st = server_ref.runtime.status()
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "ok": True,
                            "model": st["model"],
                            "state": st["state"],
                            "realtime_factor": (
                                st["proprioception"].get("timing", {}).get("realtime_factor", 1.0)
                            ),
                        },
                    )
                    return
                if path == "/api/state":
                    self._send_json(HTTPStatus.OK, server_ref.runtime.status())
                    return
                if path == "/api/events":
                    self._handle_sse()
                    return
                if path.startswith("/api/camera/") and path.endswith(".jpg"):
                    cam = path[len("/api/camera/") : -4]
                    bundle = server_ref.runtime.sim.get_latest_frames()
                    if bundle is None:
                        self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": "No camera frames yet"})
                        return
                    mapping = {
                        "d435": bundle.d435_jpeg,
                        "wrist": bundle.wrist_jpeg,
                        "d435_vlm": bundle.d435_vlm_jpeg or bundle.d435_jpeg,
                        "wrist_vlm": bundle.wrist_vlm_jpeg or bundle.wrist_jpeg,
                    }
                    jpg = mapping.get(cam)
                    if jpg is None:
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown camera: {cam}"})
                    else:
                        self._send_bytes(HTTPStatus.OK, "image/jpeg", jpg)
                    return
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Not found: {path}"})

            def do_POST(self) -> None:
                path = urlparse(self.path).path
                try:
                    body = self._read_json()
                    if path == "/api/rua/command":
                        cmd = str(body.get("command") or "").strip()
                        source = str(body.get("source") or "ui")
                        res = server_ref._run_coro(
                            server_ref.runtime.switch_command(cmd, source=source, wait=False)
                        )
                        self._send_json(HTTPStatus.OK, res)
                        return
                    if path == "/api/rua/stop":
                        reason = str(body.get("reason") or "user_stop")
                        ms = server_ref._run_coro(server_ref.runtime.stop_current(reason=reason))
                        self._send_json(HTTPStatus.OK, {"stopped": True, "preempt_ms": round(ms, 1)})
                        return
                    if path == "/api/rua/scenario":
                        res = server_ref._run_coro(
                            _start_scenario(
                                server_ref.runtime,
                                initial_goal=str(body.get("initial_goal") or "把红色放到绿色物块上"),
                                switched_goal=str(body.get("switched_goal") or "把蓝色放到绿色物块上"),
                                trigger=str(body.get("trigger") or "on_grasp"),
                                delay_s=float(body.get("delay_s", 10.0)),
                            )
                        )
                        self._send_json(HTTPStatus.OK, res)
                        return
                    if path == "/api/rua/conveyor":
                        running = body.get("running")
                        speed = body.get("speed")
                        res = server_ref._run_coro(
                            server_ref.runtime.control_conveyor(
                                running=bool(running) if running is not None else None,
                                speed=float(speed) if speed is not None else None,
                            ),
                            timeout=10.0,
                        )
                        self._send_json(HTTPStatus.OK, res)
                        return
                    if path == "/api/rua/reset":
                        res = server_ref._run_coro(
                            server_ref.runtime.reset_scene(
                                seed=int(body["seed"]) if body.get("seed") is not None else None,
                                randomize_cubes=bool(body.get("randomize_cubes", True)),
                                belt_speed=(
                                    float(body["belt_speed"]) if body.get("belt_speed") is not None else None
                                ),
                                belt_running=(
                                    bool(body["belt_running"])
                                    if body.get("belt_running") is not None
                                    else None
                                ),
                            ),
                            timeout=30.0,
                        )
                        self._send_json(HTTPStatus.OK, res)
                        return
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Not found: {path}"})
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

        self._httpd = ThreadingHTTPServer((self.host, self.port), Handler)
        self._httpd.daemon_threads = True
        self._thread = threading.Thread(target=self._httpd.serve_forever, name="rua-http-server", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._shutdown.set()
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None


async def _subscribe(rt: RuaRuntime) -> asyncio.Queue:
    return rt.subscribe()


async def _unsubscribe(rt: RuaRuntime, q: asyncio.Queue) -> None:
    rt.unsubscribe(q)


async def _start_scenario(
    rt: RuaRuntime,
    *,
    initial_goal: str,
    switched_goal: str,
    trigger: str,
    delay_s: float,
) -> dict[str, Any]:
    return rt.start_switch_scenario(
        initial_goal=initial_goal,
        switched_goal=switched_goal,
        trigger=trigger,
        delay_s=delay_s,
    )
