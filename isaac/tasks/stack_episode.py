"""Episode state and Isaac Lab hooks for RGB stacking."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from .rgb_stack_spec import (
    ALL_ORDERS,
    DEFAULT_ORDER,
    StackEvalResult,
    evaluate_stack,
    format_instruction,
    order_to_matrix,
    parse_instruction,
    validate_order,
)


class StackEpisode:
    """Track the episode goal, tower stability, reward and termination."""

    def __init__(self, cfg, render_mode=None, **kwargs):
        self._rng = np.random.default_rng(cfg.seed if cfg.seed is not None else 0)
        self._pending_reset_options: dict[str, Any] = {}
        self.target_order: tuple[str, str, str] = DEFAULT_ORDER
        self.instruction: str = format_instruction(DEFAULT_ORDER, language=cfg.language)
        self._goal_order_tensor: torch.Tensor | None = None
        self._success_hold_count: int = 0
        self._last_eval: StackEvalResult | None = None
        super().__init__(cfg, render_mode, **kwargs)
        self._update_goal_tensor()

    def _update_goal_tensor(self):
        self._goal_order_tensor = torch.tensor(
            order_to_matrix(self.target_order), device=self.device, dtype=torch.float32
        ).unsqueeze(0)

    def _resolve_episode_goal(self, options: dict[str, Any]) -> tuple[tuple[str, str, str], str]:
        language = options.get("language", self.cfg.language)
        if "instruction" in options and options["instruction"] is not None:
            instruction = str(options["instruction"])
            return parse_instruction(instruction), instruction
        if "order" in options and options["order"] is not None:
            order = validate_order(options["order"])
            return order, format_instruction(order, language=language, rng=self._rng)
        if self.cfg.instruction is not None:
            instruction = str(self.cfg.instruction)
            return parse_instruction(instruction), instruction
        if self.cfg.target_order is not None:
            order = validate_order(self.cfg.target_order)
            return order, format_instruction(order, language=language, rng=None)
        if self.cfg.randomize_order:
            order = ALL_ORDERS[int(self._rng.integers(0, len(ALL_ORDERS)))]
            return order, format_instruction(order, language=language, rng=self._rng)
        return DEFAULT_ORDER, format_instruction(DEFAULT_ORDER, language=language, rng=None)

    def reset(self, seed: int | None = None, options: dict[str, Any] | None = None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._pending_reset_options = dict(options) if options else {}
        try:
            return super().reset(seed=seed, options=options)
        finally:
            self._pending_reset_options = {}

    def _reset_stack_goal(self):
        self.target_order, self.instruction = self._resolve_episode_goal(self._pending_reset_options)
        self._update_goal_tensor()
        self._success_hold_count = 0

    def _update_task_evaluation(self) -> StackEvalResult:
        poses = self.get_cube_poses()
        tcp = self.tcp.detach().cpu().numpy()
        gap = float(torch.dist(*self.surfaces).item())
        result = evaluate_stack(
            poses,
            self.target_order,
            tcp_pos=tcp,
            gripper_gap_m=gap,
            cube_size=self.cfg.cube_size,
            ground_height=self.cfg.ground_height,
            xy_tol=self.cfg.xy_tol,
            z_tol=self.cfg.z_tol,
            tilt_tol_deg=self.cfg.tilt_tol_deg,
            release_clearance_m=self.cfg.release_clearance_m,
        )
        self._last_eval = result
        self.extras["task"] = {
            "instruction": self.instruction,
            "target_order": list(self.target_order),
            "base_on_table": result.base_on_table,
            "stage1_stacked": result.stage1_stacked,
            "stage2_stacked": result.stage2_stacked,
            "all_stacked": result.all_stacked,
            "released": result.released,
            "success": result.success,
            "held_steps": self._success_hold_count,
            "task_completed": self._success_hold_count >= self.cfg.success_hold_steps,
            "reward": result.reward,
            "xy_errors_m": list(result.xy_errors_m),
            "z_errors_m": list(result.z_errors_m),
            "tilt_deg": dict(result.tilt_deg),
            "cube_poses": {
                color: {"pos": pos.tolist(), "quat_wxyz": quat.tolist()}
                for color, (pos, quat) in poses.items()
            },
        }
        return result

    def _get_dones(self):
        result = self._update_task_evaluation()
        if result.success:
            self._success_hold_count += 1
        else:
            self._success_hold_count = 0
        self.extras["task"]["held_steps"] = self._success_hold_count
        self.extras["task"]["task_completed"] = self._success_hold_count >= self.cfg.success_hold_steps

        timeout = (
            self.episode_length_buf >= self.max_episode_length
            if self.cfg.episode_timeout_enabled
            else torch.zeros_like(self.episode_length_buf, dtype=torch.bool)
        )
        if self.cfg.terminate_on_success and self._success_hold_count >= self.cfg.success_hold_steps:
            terminated = torch.ones_like(timeout)
        else:
            terminated = torch.zeros_like(timeout)
        return terminated, timeout

    def _get_rewards(self):
        result = self._last_eval if self._last_eval is not None else self._update_task_evaluation()
        return torch.tensor([result.reward], device=self.device, dtype=torch.float32)
