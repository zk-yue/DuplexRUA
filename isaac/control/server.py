"""Thread-safe HTTP server exposing EEF-pose control API and interactive Web UI.

All Isaac Sim / PhysX calls are marshaled onto the main simulation thread via a
command queue; camera JPEG encoding runs on a dedicated background worker thread,
and HTTP handlers serve cached state and camera JPEGs safely without blocking
simulation stepping.
"""

from __future__ import annotations

import json
import queue
import threading
import time
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

import cv2
import numpy as np

from .llm_agent import LlmAgentConfig, LlmStackAgent
from .protocol import EefPoseClient, get_openai_tool_schemas
from .web_ui import WEB_UI_HTML


def encode_rgb_jpeg(rgb_uint8: np.ndarray, quality: int = 84) -> bytes:
    """Encode an HxWx3 uint8 RGB image into JPEG bytes."""
    bgr = cv2.cvtColor(np.ascontiguousarray(rgb_uint8, dtype=np.uint8), cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("Failed to JPEG-encode camera frame")
    return buf.tobytes()


@dataclass
class _CommandRequest:
    op: str
    params: dict[str, Any]
    done: threading.Event = field(default_factory=threading.Event)
    result: Any = None
    error: str | None = None


class EefControlServer:
    """HTTP + Web UI server wrapping an EefPoseController on the main sim thread."""

    def __init__(self, controller: Any, host: str = "127.0.0.1", port: int = 8765):
        self.controller = controller
        self.host = host
        self.port = port
        self._cmd_queue: queue.Queue[_CommandRequest] = queue.Queue()
        self._cache_lock = threading.Lock()
        self._cached_state: dict[str, Any] = {}
        self._cached_frames: dict[str, bytes] = {}
        self._encode_cond = threading.Condition()
        self._pending_job: tuple[dict[str, np.ndarray], Any, Any] | None = None
        self._pending_gen: int = 0
        self._encoded_gen: int = 0
        self._jpeg_thread: threading.Thread | None = None
        self._shutdown = threading.Event()
        self._llm_lock = threading.Lock()
        self._llm_status: dict[str, Any] = {
            "running": False,
            "success": False,
            "error": None,
            "trace": [],
        }
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def _ensure_jpeg_worker(self):
        if self._jpeg_thread is not None and self._jpeg_thread.is_alive():
            return
        self._jpeg_thread = threading.Thread(
            target=self._jpeg_worker_loop, name="eef-jpeg-encoder", daemon=True
        )
        self._jpeg_thread.start()

    def _jpeg_worker_loop(self):
        while True:
            with self._encode_cond:
                while self._pending_job is None and not self._shutdown.is_set():
                    self._encode_cond.wait(timeout=0.5)
                if self._pending_job is None and self._shutdown.is_set():
                    return
                job = self._pending_job
                gen = self._pending_gen
                self._pending_job = None
            rgb_batch, cuda_event, release_fn = job
            encoded: dict[str, bytes] = {}
            try:
                if cuda_event is not None:
                    cuda_event.synchronize()
                if rgb_batch is not None:
                    for name, img in rgb_batch.items():
                        encoded[name] = encode_rgb_jpeg(img, quality=82 if name == "overview" else 84)
            finally:
                if release_fn is not None:
                    release_fn()
            with self._cache_lock:
                self._cached_frames = encoded
            with self._encode_cond:
                self._encoded_gen = gen
                self._encode_cond.notify_all()

    def refresh_cache(self, *, blocking: bool = False):
        """Capture latest state on main thread and JPEG-encode camera frames asynchronously."""
        state = self.controller.get_state()
        with self._cache_lock:
            self._cached_state = state

        if hasattr(self.controller, "capture_cameras_async"):
            job = self.controller.capture_cameras_async()
            if job is None:
                if not blocking:
                    return
                # Wait briefly for a pinned slot if a blocking snapshot was requested.
                with self._encode_cond:
                    self._encode_cond.wait(timeout=0.5)
                job = self.controller.capture_cameras_async()
                if job is None:
                    return
            self._ensure_jpeg_worker()
            old_release = None
            with self._encode_cond:
                if self._pending_job is not None:
                    old_release = self._pending_job[2]
                self._pending_job = job
                self._pending_gen += 1
                target_gen = self._pending_gen
                self._encode_cond.notify()
                if old_release is not None:
                    old_release()
                if blocking:
                    while self._encoded_gen < target_gen and not self._shutdown.is_set():
                        self._encode_cond.wait(timeout=1.0)
        elif hasattr(self.controller, "capture_cameras_rgb"):
            rgb_frames = self.controller.capture_cameras_rgb()
            self._ensure_jpeg_worker()
            with self._encode_cond:
                self._pending_job = (rgb_frames, None, None)
                self._pending_gen += 1
                target_gen = self._pending_gen
                self._encode_cond.notify()
                if blocking:
                    while self._encoded_gen < target_gen and not self._shutdown.is_set():
                        self._encode_cond.wait(timeout=1.0)
        elif hasattr(self.controller, "capture_cameras_jpeg"):
            frames = self.controller.capture_cameras_jpeg()
            with self._cache_lock:
                self._cached_frames = frames

    def get_cached_state(self) -> dict[str, Any]:
        with self._cache_lock:
            return dict(self._cached_state)

    def get_cached_frame(self, name: str) -> bytes | None:
        with self._cache_lock:
            return self._cached_frames.get(name)

    def submit_command(self, op: str, params: dict[str, Any], timeout: float = 180.0) -> Any:
        req = _CommandRequest(op=op, params=params)
        self._cmd_queue.put(req)
        if not req.done.wait(timeout=timeout):
            raise TimeoutError(f"Command {op!r} timed out after {timeout}s")
        if req.error is not None:
            raise RuntimeError(req.error)
        return req.result

    def process_one_pending(self, timeout: float = 0.02) -> bool:
        """Process at most one queued command on the main thread. Returns True if handled."""
        try:
            req = self._cmd_queue.get(timeout=timeout)
        except queue.Empty:
            return False
        try:
            req.result = self._execute_on_main_thread(req.op, req.params)
            self.refresh_cache()
        except Exception as exc:
            req.error = str(exc)
        finally:
            req.done.set()
        return True

    def _execute_on_main_thread(self, op: str, params: dict[str, Any]) -> Any:
        if op == "move_eef_pose":
            return self.controller.move_eef_pose(
                x=float(params["x"]),
                y=float(params["y"]),
                z=float(params["z"]),
                yaw_deg=float(params["yaw_deg"]) if params.get("yaw_deg") is not None else None,
                quat_wxyz=params.get("quat_wxyz"),
                gripper=params.get("gripper"),
                max_steps=int(params.get("max_steps", 160)),
                pos_tol=float(params.get("pos_tol", 0.003)),
            )
        if op == "move_eef_delta":
            return self.controller.move_eef_delta(
                dx=float(params.get("dx", 0.0)),
                dy=float(params.get("dy", 0.0)),
                dz=float(params.get("dz", 0.0)),
                dyaw_deg=float(params.get("dyaw_deg", 0.0)),
                gripper=params.get("gripper"),
            )
        if op == "set_gripper":
            return self.controller.set_gripper(
                command=params["command"],
                steps=int(params.get("steps", 18)),
            )
        if op == "go_home":
            return self.controller.go_home()
        if op == "wait_steps":
            return self.controller.wait_steps(steps=int(params.get("steps", 12)))
        if op == "reset":
            return self.controller.reset_scene(
                instruction=params.get("instruction"),
                order=params.get("order"),
                seed=int(params["seed"]) if params.get("seed") is not None else None,
                randomize_cubes=params.get("randomize_cubes"),
            )
        if op == "tool":
            return self.controller.dispatch_tool(params["name"], params.get("arguments"))
        raise ValueError(f"Unknown server op: {op!r}")

    def start_llm_background(self, params: dict[str, Any]) -> dict[str, Any]:
        with self._llm_lock:
            if self._llm_status["running"]:
                raise RuntimeError("An LLM agent run is already in progress.")
            self._llm_status = {"running": True, "success": False, "error": None, "trace": []}

        base_url = str(params.get("base_url") or "").strip()
        cfg = LlmAgentConfig(
            provider=str(params.get("provider") or "openai"),
            model=str(params.get("model") or ""),
            api_key=str(params.get("api_key") or "").strip(),
            base_url=base_url,
            allow_env_credentials=not base_url,
            include_vision=bool(params.get("include_vision", False)),
            max_turns=int(params.get("max_turns", 32)),
        )
        prompt = params.get("prompt")

        def _on_event(ev: dict[str, Any]):
            with self._llm_lock:
                self._llm_status["trace"].append(ev)

        def _worker():
            try:
                client = EefPoseClient(f"http://127.0.0.1:{self.bound_port}")
                agent = LlmStackAgent(client, cfg, on_event=_on_event)
                res = agent.run(user_prompt=prompt)
                with self._llm_lock:
                    self._llm_status["success"] = res.success
                    self._llm_status["running"] = False
            except Exception as exc:
                with self._llm_lock:
                    self._llm_status["error"] = str(exc)
                    self._llm_status["trace"].append(
                        {"ts": round(time.time(), 3), "type": "error", "error": str(exc)}
                    )
                    self._llm_status["running"] = False

        threading.Thread(target=_worker, name="llm-stack-agent", daemon=True).start()
        return {"started": True}

    def get_llm_status(self) -> dict[str, Any]:
        with self._llm_lock:
            return {
                "running": self._llm_status["running"],
                "success": self._llm_status["success"],
                "error": self._llm_status["error"],
                "trace": list(self._llm_status["trace"]),
            }

    @property
    def bound_port(self) -> int:
        if self._httpd is None:
            return self.port
        return int(self._httpd.server_address[1])

    def start(self):
        """Start the background HTTP server thread."""
        self.refresh_cache(blocking=True)
        server_ref = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                return  # Keep simulator stdout clean.

            def _send_json(self, code: int, payload: Any):
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def _send_bytes(self, code: int, content_type: str, data: bytes):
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

            def do_GET(self):
                path = urlparse(self.path).path
                if path in ("/", "/index.html"):
                    self._send_bytes(HTTPStatus.OK, "text/html; charset=utf-8", WEB_UI_HTML.encode("utf-8"))
                    return
                if path == "/api/health":
                    self._send_json(HTTPStatus.OK, {"ok": True})
                    return
                if path == "/api/state":
                    self._send_json(HTTPStatus.OK, server_ref.get_cached_state())
                    return
                if path == "/api/tools":
                    self._send_json(HTTPStatus.OK, {"tools": get_openai_tool_schemas()})
                    return
                if path == "/api/llm/status":
                    self._send_json(HTTPStatus.OK, server_ref.get_llm_status())
                    return
                if path.startswith("/api/camera/") and path.endswith(".jpg"):
                    cam_name = path[len("/api/camera/") : -4]
                    jpg = server_ref.get_cached_frame(cam_name)
                    if jpg is None:
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown camera: {cam_name}"})
                    else:
                        self._send_bytes(HTTPStatus.OK, "image/jpeg", jpg)
                    return
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Not found: {path}"})

            def do_POST(self):
                path = urlparse(self.path).path
                try:
                    params = self._read_json()
                    if path == "/api/move_eef_pose":
                        res = server_ref.submit_command("move_eef_pose", params)
                    elif path == "/api/move_eef_delta":
                        res = server_ref.submit_command("move_eef_delta", params)
                    elif path == "/api/set_gripper":
                        res = server_ref.submit_command("set_gripper", params)
                    elif path == "/api/go_home":
                        res = server_ref.submit_command("go_home", params)
                    elif path == "/api/wait_steps":
                        res = server_ref.submit_command("wait_steps", params)
                    elif path == "/api/reset":
                        res = server_ref.submit_command("reset", params)
                    elif path == "/api/tool":
                        res = server_ref.submit_command("tool", params)
                    elif path == "/api/llm/run":
                        res = server_ref.start_llm_background(params)
                    else:
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Not found: {path}"})
                        return
                    self._send_json(HTTPStatus.OK, res)
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

        self._httpd = ThreadingHTTPServer((self.host, self.port), Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, name="eef-http-server", daemon=True)
        self._thread.start()

    def stop(self):
        self._shutdown.set()
        with self._encode_cond:
            self._encode_cond.notify_all()
        if self._jpeg_thread is not None:
            self._jpeg_thread.join(timeout=2.0)
            self._jpeg_thread = None
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
