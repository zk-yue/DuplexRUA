"""Asynchronous side-by-side dual-camera video recorder.

Offloads GPU->CPU DMA synchronization (via pinned host memory + CUDA events),
BGR conversion, optional resizing, HUD drawing, and OpenCV video encoding to a
dedicated background thread so the simulation loop maintains 1:1 wall-clock
realtime pacing while recording.
"""

from __future__ import annotations

import os
import queue
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

_CJK_FONT_BOLD_CANDIDATES = (
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
)
_CJK_FONT_REG_CANDIDATES = (
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
)

_PHASE_COLORS_RGB: dict[str, tuple[int, int, int]] = {
    "idle": (71, 85, 105),
    "blue": (37, 99, 235),
    "purple": (124, 58, 237),
    "orange": (234, 88, 12),
    "red": (220, 38, 38),
    "cyan": (8, 145, 178),
    "amber": (217, 119, 6),
    "green": (5, 150, 105),
}


def _load_pil_font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = _CJK_FONT_BOLD_CANDIDATES if bold else _CJK_FONT_REG_CANDIDATES
    for path in candidates:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


class AsyncDualViewRecorder:
    """Record side-by-side Front D435 + Wrist Cam frames on a background thread."""

    def __init__(
        self,
        path: Path,
        *,
        fps: float = 30.0,
        panel_size: tuple[int, int] = (640, 480),
        bar_h: int = 44,
        footer_h: int = 0,
        max_queue: int = 120,
        pinned_pool_size: int = 16,
    ):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = "VP80" if self.path.suffix.lower() == ".webm" else "mp4v"
        self.panel_w, self.panel_h = int(panel_size[0]), int(panel_size[1])
        self.bar_h = int(bar_h)
        self.footer_h = max(0, int(footer_h))
        self.size = (self.panel_w * 2, self.panel_h + self.bar_h + self.footer_h)
        self._writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*fourcc), fps, self.size)
        if not self._writer.isOpened():
            raise RuntimeError(f"Failed to open video writer for {self.path}")

        self.frames = 0
        self.written_frames = 0
        self._closed = False
        self._error: BaseException | None = None
        self._queue: queue.Queue[tuple | None] = queue.Queue(maxsize=max(2, int(max_queue)))
        self._pinned_pool_size = max(2, int(pinned_pool_size))
        self._pinned_free: queue.Queue[tuple[Any, Any]] | None = None
        self._pinned_shapes: tuple[tuple[int, ...], tuple[int, ...]] | None = None
        self._fonts: dict[tuple[int, bool], Any] = {}
        self._top_cache_key: Any = None
        self._top_cache_bgr: np.ndarray | None = None
        self._footer_cache_key: Any = None
        self._footer_cache_bgr: np.ndarray | None = None
        self._banner_cache_key: Any = None
        self._banner_cache_bgr: np.ndarray | None = None
        self._thread = threading.Thread(target=self._worker, name="async-video-writer", daemon=True)
        self._thread.start()

    def _get_font(self, size: int, *, bold: bool = False):
        key = (size, bold)
        f = self._fonts.get(key)
        if f is None:
            f = _load_pil_font(size, bold=bold)
            self._fonts[key] = f
        return f

    def _init_pinned_pool(self, d435_shape: tuple[int, ...], wrist_shape: tuple[int, ...]):
        import torch

        pool: queue.Queue[tuple[Any, Any]] = queue.Queue()
        for _ in range(self._pinned_pool_size):
            a = torch.empty(d435_shape, dtype=torch.uint8, pin_memory=True)
            b = torch.empty(wrist_shape, dtype=torch.uint8, pin_memory=True)
            pool.put((a, b))
        self._pinned_free = pool
        self._pinned_shapes = (d435_shape, wrist_shape)

    def submit_arrays(
        self,
        d435_rgb: np.ndarray,
        wrist_rgb: np.ndarray,
        *,
        step_idx: int,
        sim_t: float,
        order_str: str,
        status: str,
        completed: bool = False,
        header_text: str | None = None,
        overlay: dict[str, Any] | None = None,
    ):
        """Enqueue raw uint8 RGB numpy arrays for asynchronous compositing and encoding."""
        if self._closed:
            raise RuntimeError("Cannot submit frames to a closed recorder")
        if self._error is not None:
            raise RuntimeError("Background video writer failed") from self._error
        self._queue.put(
            (
                np.ascontiguousarray(d435_rgb, dtype=np.uint8),
                np.ascontiguousarray(wrist_rgb, dtype=np.uint8),
                None,
                None,
                int(step_idx),
                float(sim_t),
                str(order_str),
                str(status),
                bool(completed),
                header_text,
                overlay,
            )
        )
        self.frames += 1

    def capture(
        self,
        env,
        step_idx: int,
        *,
        header_text: str | None = None,
        status_override: str | None = None,
        completed_override: bool | None = None,
        overlay: dict[str, Any] | None = None,
    ):
        """Schedule non-blocking GPU->CPU readback and enqueue for background encoding."""
        if self._closed:
            raise RuntimeError("Cannot submit frames to a closed recorder")
        if self._error is not None:
            raise RuntimeError("Background video writer failed") from self._error

        d435_t = env.scene.sensors["table_cam"].data.output["rgb"][0, :, :, :3].detach().contiguous()
        wrist_t = env.scene.sensors["wrist_cam"].data.output["rgb"][0, :, :, :3].detach().contiguous()

        task = env.extras.get("task", {})
        order_str = " -> ".join(c.upper() for c in env.target_order)
        sim_t = step_idx * env.step_dt
        completed = (
            bool(task.get("task_completed")) if completed_override is None else bool(completed_override)
        )
        status = (
            status_override
            if status_override is not None
            else (
                "COMPLETED"
                if completed
                else (
                    "STAGE 2 OK"
                    if task.get("stage2_stacked")
                    else ("STAGE 1 OK" if task.get("stage1_stacked") else "RUNNING")
                )
            )
        )

        if d435_t.device.type == "cuda" and wrist_t.device.type == "cuda":
            import torch

            shapes = (tuple(d435_t.shape), tuple(wrist_t.shape))
            if self._pinned_free is None or self._pinned_shapes != shapes:
                self._init_pinned_pool(*shapes)
            assert self._pinned_free is not None
            pin_pair = self._pinned_free.get()
            d435_pin, wrist_pin = pin_pair
            d435_pin.copy_(d435_t, non_blocking=True)
            wrist_pin.copy_(wrist_t, non_blocking=True)
            ev = torch.cuda.Event()
            ev.record()
            self._queue.put(
                (
                    d435_pin.numpy(),
                    wrist_pin.numpy(),
                    ev,
                    (self._pinned_free, pin_pair),
                    int(step_idx),
                    float(sim_t),
                    str(order_str),
                    str(status),
                    bool(completed),
                    header_text,
                    overlay,
                )
            )
            self.frames += 1
            return

        d435_rgb = d435_t.cpu().numpy().copy()
        wrist_rgb = wrist_t.cpu().numpy().copy()
        self.submit_arrays(
            d435_rgb,
            wrist_rgb,
            step_idx=step_idx,
            sim_t=sim_t,
            order_str=order_str,
            status=status,
            completed=completed,
            header_text=header_text,
            overlay=overlay,
        )

    def _draw_rich_hud(
        self,
        canvas_bgr: np.ndarray,
        step_idx: int,
        sim_t: float,
        overlay: dict[str, Any],
    ) -> np.ndarray:
        """Render cached CJK top/footer strips onto canvas_bgr (< 2 ms/frame, 1.00x RT)."""
        w = self.size[0]
        f_title = self._get_font(18, bold=True)
        f_badge = self._get_font(16, bold=True)
        f_sub = self._get_font(15, bold=True)
        f_log = self._get_font(14, bold=False)
        f_log_b = self._get_font(14, bold=True)

        # ---- Top Bar (only 1280 x bar_h, never converts the 1280x480 camera panels) ----
        phase = str(overlay.get("phase") or "空闲")
        phase_color_key = str(overlay.get("phase_color") or "blue")
        goal = str(overlay.get("goal") or "等待指令")
        rtf = float(overlay.get("rtf", 1.0))
        switch_info = overlay.get("switch_info")
        just_switched = (
            isinstance(switch_info, dict)
            and switch_info.get("sim_t") is not None
            and 0.0 <= (sim_t - float(switch_info["sim_t"])) <= 2.8
        )

        # Quantize clock display to 10 Hz (0.1s) so top bar caches 3 frames at a time.
        clock_text = f"t={sim_t:5.2f}s  |  1:1实时 {rtf:4.2f}x  |  step {step_idx:03d}"
        top_key = (phase, phase_color_key, goal, just_switched, round(sim_t, 1), round(rtf, 2), step_idx // 3)
        if self._top_cache_key != top_key or self._top_cache_bgr is None:
            top_bg = (124, 45, 18) if just_switched else (18, 25, 40)
            top_img = Image.new("RGB", (w, self.bar_h), top_bg)
            draw = ImageDraw.Draw(top_img)
            pill_rgb = _PHASE_COLORS_RGB.get(
                "red" if just_switched else phase_color_key, _PHASE_COLORS_RGB["blue"]
            )
            pill_text = f" {phase} "
            pill_bbox = draw.textbbox((0, 0), pill_text, font=f_badge)
            pill_w = (pill_bbox[2] - pill_bbox[0]) + 16
            draw.rounded_rectangle([(10, 8), (10 + pill_w, self.bar_h - 8)], radius=6, fill=pill_rgb)
            draw.text((18, 12), pill_text, fill=(255, 255, 255), font=f_badge)
            draw.text((22 + pill_w, 11), f"当前目标: {goal}", fill=(248, 250, 252), font=f_title)
            cb = draw.textbbox((0, 0), clock_text, font=f_badge)
            draw.text((w - (cb[2] - cb[0]) - 14, 13), clock_text, fill=(148, 163, 184), font=f_badge)
            self._top_cache_bgr = cv2.cvtColor(np.asarray(top_img), cv2.COLOR_RGB2BGR)
            self._top_cache_key = top_key
        canvas_bgr[: self.bar_h, :] = self._top_cache_bgr

        # ---- Camera Labels (fast OpenCV ASCII) ----
        cv_font = cv2.FONT_HERSHEY_SIMPLEX
        for label, x0 in (("Front D435", 16), ("Wrist Cam", self.panel_w + 16)):
            cv2.rectangle(
                canvas_bgr, (x0 - 6, self.bar_h + 10), (x0 + 135, self.bar_h + 38), (15, 23, 42), -1
            )
            cv2.putText(
                canvas_bgr, label, (x0, self.bar_h + 31), cv_font, 0.60, (248, 250, 252), 1, cv2.LINE_AA
            )

        # ---- Switch Flash Strip (cached per switch event) ----
        if just_switched and isinstance(switch_info, dict):
            sw_t = float(switch_info["sim_t"])
            sw_ms = float(switch_info.get("preempt_ms", 0.0))
            sw_prev = str(switch_info.get("prev_goal") or "")
            sw_new = str(switch_info.get("new_goal") or "")
            sw_reason = str(switch_info.get("reason") or "")
            b_key = (sw_t, sw_ms, sw_prev, sw_new, sw_reason)
            if self._banner_cache_key != b_key or self._banner_cache_bgr is None:
                b_img = Image.new("RGB", (w, 40), (194, 65, 12))
                b_draw = ImageDraw.Draw(b_img)
                banner_txt = (
                    f"[指令切换] @ t={sw_t:.2f}s (抢占 {sw_ms:.1f}ms · {sw_reason}): "
                    f"「{sw_prev}」  ==>  「{sw_new}」"
                )
                b_draw.text((16, 9), banner_txt, fill=(255, 255, 255), font=f_title)
                self._banner_cache_bgr = cv2.cvtColor(np.asarray(b_img), cv2.COLOR_RGB2BGR)
                self._banner_cache_key = b_key
            by0 = self.bar_h + 44
            canvas_bgr[by0 : by0 + 40, :] = self._banner_cache_bgr

        # ---- Footer Telemetry & VLM Update Panel (cached by content) ----
        if self.footer_h > 0:
            action_now = str(overlay.get("current_action") or "待机")
            tcp = overlay.get("tcp") or [0.0, 0.0, 0.0]
            rpy = overlay.get("rpy_deg") or [0.0, 0.0, 0.0]
            gap_mm = float(overlay.get("gap_mm", 85.0))
            model = str(overlay.get("model") or "deepseek-flash")
            upd_count = int(overlay.get("vlm_update_count", 0))
            last_ttft = overlay.get("last_ttft_ms")
            last_iv = overlay.get("last_interval_s")
            logs = list(overlay.get("update_logs") or [])[-5:]
            sw_key = (
                (switch_info.get("sim_t"), switch_info.get("preempt_ms"), switch_info.get("reason"))
                if isinstance(switch_info, dict)
                else None
            )
            f_key = (
                action_now,
                round(float(tcp[0]), 2),
                round(float(tcp[1]), 2),
                round(float(tcp[2]), 2),
                round(float(rpy[0]), 0),
                round(float(rpy[1]), 0),
                round(float(rpy[2]), 0),
                round(gap_mm, 0),
                model,
                upd_count,
                last_ttft,
                last_iv,
                sw_key,
                tuple((e.get("kind"), e.get("line")) for e in logs),
            )
            if self._footer_cache_key != f_key or self._footer_cache_bgr is None:
                f_img = Image.new("RGB", (w, self.footer_h), (15, 23, 42))
                draw = ImageDraw.Draw(f_img)
                draw.line([(0, 0), (w, 0)], fill=(51, 65, 85), width=2)

                grip_lbl = "OPEN" if gap_mm > 60.0 else ("HOLD" if gap_mm >= 36.0 else "CLOSED")
                row1_l = f"正在执行: {action_now}"
                row1_r = (
                    f"6D: ({tcp[0]:.3f},{tcp[1]:.3f},{tcp[2]:.3f})m "
                    f"RPY=({rpy[0]:+.1f},{rpy[1]:+.1f},{rpy[2]:+.1f})deg | 夹爪={gap_mm:.0f}mm ({grip_lbl})"
                )
                draw.text((14, 8), row1_l[:64], fill=(226, 232, 240), font=f_sub)
                r1b = draw.textbbox((0, 0), row1_r, font=f_log_b)
                draw.text((w - (r1b[2] - r1b[0]) - 14, 10), row1_r, fill=(125, 211, 252), font=f_log_b)

                ttft_s = f"{float(last_ttft):.0f}ms" if last_ttft is not None else "--"
                iv_s = f"{float(last_iv):.2f}s" if last_iv is not None else "--"
                if isinstance(switch_info, dict) and switch_info.get("sim_t") is not None:
                    sw_tag = (
                        f"切换时刻: t={float(switch_info['sim_t']):.2f}s "
                        f"(抢占 {float(switch_info.get('preempt_ms', 0.0)):.1f}ms, "
                        f"{switch_info.get('reason', '')})"
                    )
                    sw_col = (251, 146, 60)
                else:
                    sw_tag = "切换时刻: 尚未触发"
                    sw_col = (148, 163, 184)
                row2_l = (
                    f"模型: {model}  |  VLM 更新次数: {upd_count}  |  "
                    f"最近首字延迟(TTFT): {ttft_s}  |  最近更新间隔: {iv_s}"
                )
                draw.text((14, 35), row2_l, fill=(148, 163, 184), font=f_log_b)
                r2b = draw.textbbox((0, 0), sw_tag, font=f_log_b)
                draw.text((w - (r2b[2] - r2b[0]) - 14, 35), sw_tag, fill=sw_col, font=f_log_b)

                draw.line([(12, 60), (w - 12, 60)], fill=(30, 41, 59), width=1)
                draw.text(
                    (14, 65),
                    "每次更新记录（时间戳 | 距上次更新间隔 | 推理耗时 | 输出动作）:",
                    fill=(100, 116, 139),
                    font=f_log_b,
                )

                y_cur = 89
                for entry in logs:
                    kind = entry.get("kind", "fast")
                    txt = str(entry.get("line") or "")
                    if kind == "switch":
                        col = (253, 186, 116)
                        font_use = f_log_b
                    elif kind == "reflect":
                        col = (110, 231, 183)
                        font_use = f_log_b
                    else:
                        col = (226, 232, 240)
                        font_use = f_log
                    draw.text((14, y_cur), txt[:125], fill=col, font=font_use)
                    y_cur += 24

                self._footer_cache_bgr = cv2.cvtColor(np.asarray(f_img), cv2.COLOR_RGB2BGR)
                self._footer_cache_key = f_key
            fy = self.bar_h + self.panel_h
            canvas_bgr[fy : fy + self.footer_h, :] = self._footer_cache_bgr

        return canvas_bgr

    def _compose_and_write(
        self,
        d435_rgb: np.ndarray,
        wrist_rgb: np.ndarray,
        step_idx: int,
        sim_t: float,
        order_str: str,
        status: str,
        completed: bool,
        header_text: str | None = None,
        overlay: dict[str, Any] | None = None,
    ):
        d435 = cv2.cvtColor(d435_rgb, cv2.COLOR_RGB2BGR)
        if d435.shape[1] != self.panel_w or d435.shape[0] != self.panel_h:
            d435 = cv2.resize(d435, (self.panel_w, self.panel_h), interpolation=cv2.INTER_AREA)

        wrist = cv2.cvtColor(wrist_rgb, cv2.COLOR_RGB2BGR)
        if wrist.shape[1] != self.panel_w or wrist.shape[0] != self.panel_h:
            wrist = cv2.resize(wrist, (self.panel_w, self.panel_h), interpolation=cv2.INTER_AREA)

        canvas = np.full((self.size[1], self.size[0], 3), (24, 29, 42), dtype=np.uint8)
        y0 = self.bar_h
        y1 = self.bar_h + self.panel_h
        canvas[y0:y1, : self.panel_w] = d435
        canvas[y0:y1, self.panel_w :] = wrist
        canvas[y0:y1, self.panel_w - 1 : self.panel_w + 1] = (71, 85, 105)

        if overlay is not None:
            canvas = self._draw_rich_hud(canvas, step_idx, sim_t, overlay)
            self._writer.write(canvas)
            self.written_frames += 1
            return

        status_color = (110, 231, 183) if completed else (248, 250, 252)
        font = cv2.FONT_HERSHEY_SIMPLEX
        title = (
            f"{header_text}  t={sim_t:5.2f}s  step={step_idx:03d}"
            if header_text
            else f"UR5 RGB Stack (Bottom -> Top: {order_str})  t={sim_t:5.2f}s  step={step_idx:03d}"
        )
        cv2.putText(
            canvas,
            title,
            (14, 29),
            font,
            0.58,
            (226, 232, 240),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            f"STATUS: {status}",
            (self.size[0] - 260, 29),
            font,
            0.60,
            status_color,
            2,
            cv2.LINE_AA,
        )
        for label, x0 in (("Front D435", 16), ("Wrist Cam", self.panel_w + 16)):
            cv2.rectangle(canvas, (x0 - 6, self.bar_h + 10), (x0 + 135, self.bar_h + 38), (15, 23, 42), -1)
            cv2.putText(canvas, label, (x0, self.bar_h + 31), font, 0.62, (248, 250, 252), 1, cv2.LINE_AA)

        self._writer.write(canvas)
        self.written_frames += 1

    def _worker(self):
        try:
            while True:
                item = self._queue.get()
                if item is None:
                    self._queue.task_done()
                    break
                (
                    d435_rgb,
                    wrist_rgb,
                    cuda_event,
                    pin_release,
                    step_idx,
                    sim_t,
                    order_str,
                    status,
                    completed,
                    header_text,
                    overlay,
                ) = item
                try:
                    if cuda_event is not None:
                        cuda_event.synchronize()
                    self._compose_and_write(
                        d435_rgb,
                        wrist_rgb,
                        step_idx,
                        sim_t,
                        order_str,
                        status,
                        completed,
                        header_text,
                        overlay,
                    )
                finally:
                    if pin_release is not None:
                        pool, pin_pair = pin_release
                        pool.put(pin_pair)
                    self._queue.task_done()
        except BaseException as exc:  # pragma: no cover - defensive worker error capture
            self._error = exc
        finally:
            self._writer.release()

    @staticmethod
    def _find_ffmpeg() -> str | None:
        env_bin = os.environ.get("FFMPEG_BIN", "").strip()
        if env_bin and Path(env_bin).is_file():
            return env_bin
        return shutil.which("ffmpeg")

    def _transcode_mp4_h264(self) -> None:
        """Transcode OpenCV's mp4v output to browser/Electron-compatible H.264 (yuv420p + faststart)."""
        if self.path.suffix.lower() != ".mp4" or not self.path.is_file():
            return
        ffmpeg = self._find_ffmpeg()
        if not ffmpeg:
            return
        tmp_out = self.path.with_suffix(".h264.tmp.mp4")
        cmd = [
            ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(self.path),
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(tmp_out),
        ]
        try:
            res = subprocess.run(cmd, check=False, capture_output=True, timeout=120)
            if res.returncode == 0 and tmp_out.is_file() and tmp_out.stat().st_size > 0:
                tmp_out.replace(self.path)
            else:
                tmp_out.unlink(missing_ok=True)
        except Exception:
            tmp_out.unlink(missing_ok=True)

    def close(self):
        """Flush all queued frames on the worker thread and finalize browser-compatible output."""
        if self._closed:
            return
        self._closed = True
        self._queue.put(None)
        self._thread.join()
        if self._error is not None:
            raise RuntimeError("Background video writer failed") from self._error
        self._transcode_mp4_h264()
