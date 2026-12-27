"""Persistent session archive for RUA runs (history.txt, events.jsonl, frames/)."""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import replace
from pathlib import Path
from typing import Any

from .types import RuaActionResult, RuaEvent, RuaFrameBundle, RuaReflection, format_ts


class RuaHistoryStore:
    """Persist human-readable logs, structured JSONL events, and dual-camera frames."""

    def __init__(self, runs_dir: Path | str = "outputs/rua_runs", session_id: str | None = None):
        self.session_id = session_id or f"rua_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        self.root = Path(runs_dir).resolve() / self.session_id
        self.frames_dir = self.root / "frames"
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        self.history_path = self.root / "history.txt"
        self.events_path = self.root / "events.jsonl"
        self._append_history(f"=== RUA Session {self.session_id} started at {format_ts()} ===")

    def _append_history(self, line: str) -> None:
        with self.history_path.open("a", encoding="utf-8") as fh:
            fh.write(line.rstrip() + "\n")

    def log_event(self, event: RuaEvent) -> None:
        with self.events_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(event.to_dict(), ensure_ascii=False) + "\n")

    def save_frame_bundle(self, bundle: RuaFrameBundle, *, label: str = "obs") -> RuaFrameBundle:
        safe_label = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in label)[:32]
        d435_file = self.frames_dir / f"seq_{bundle.seq:05d}_{safe_label}_d435.jpg"
        wrist_file = self.frames_dir / f"seq_{bundle.seq:05d}_{safe_label}_wrist.jpg"
        d435_file.write_bytes(bundle.d435_vlm_jpeg or bundle.d435_jpeg)
        wrist_file.write_bytes(bundle.wrist_vlm_jpeg or bundle.wrist_jpeg)
        spatial_path = None
        if bundle.spatial is not None:
            spatial = bundle.spatial
            prefix = f"seq_{bundle.seq:05d}_{safe_label}"
            view = self.frames_dir / f"{prefix}_{spatial.mode}.jpg"
            view.write_bytes(spatial.view_jpeg)
            spatial_path = str(view)
            # Store the metric source once per observed sequence for offline reprojection.
            raw = self.frames_dir / f"seq_{bundle.seq:05d}_depth_mm.png"
            if not raw.exists():
                raw.write_bytes(spatial.depth_png())
                raw.with_suffix(".json").write_text(
                    json.dumps(
                        dict(
                            spatial.metadata(),
                            seq=bundle.seq,
                            sim_time_s=bundle.sim_time_s,
                            wall_ts=bundle.wall_ts,
                        )
                    ),
                    encoding="utf-8",
                )
        # The same cached observation can be used by both controllers.
        return replace(
            bundle, d435_path=str(d435_file), wrist_path=str(wrist_file), spatial_path=spatial_path
        )

    def log_goal(self, goal: str, *, epoch: int, source: str, preempted_goal: str | None = None) -> None:
        if preempted_goal:
            self._append_history(
                f"[{format_ts()}] PREEMPT epoch={epoch} ({source}): '{preempted_goal}' -> '{goal}'"
            )
        else:
            self._append_history(f"[{format_ts()}] GOAL epoch={epoch} ({source}): '{goal}'")

    def log_actions(
        self,
        *,
        epoch: int,
        step: int,
        raw_text: str,
        results: list[RuaActionResult],
        ttft_ms: float | None = None,
    ) -> None:
        ttft_str = f" ttft={ttft_ms:.0f}ms" if ttft_ms is not None else ""
        self._append_history(f"[{format_ts()}] FAST epoch={epoch} step={step}{ttft_str}:")
        for r in results:
            status = "PREEMPTED" if r.preempted else ("OK" if r.ok else f"ERR({r.error})")
            self._append_history(f"    {r.command.raw} -> {status} ({r.elapsed_ms:.0f}ms)")
        if not results and raw_text.strip():
            self._append_history(f"    (raw: {raw_text.strip()[:160]})")

    def log_reflection(self, *, epoch: int, step: int, reflection: RuaReflection) -> None:
        self._append_history(
            f"[{format_ts()}] REFLECT epoch={epoch} step={step} ({reflection.elapsed_ms:.0f}ms): "
            f"completed={reflection.task_completed} continue={reflection.should_continue} "
            f"plan={reflection.next_action_plan!r}"
        )

    def log_note(self, text: str) -> None:
        self._append_history(f"[{format_ts()}] {text}")

    def summary(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "root": str(self.root),
            "history_path": str(self.history_path),
            "events_path": str(self.events_path),
        }
