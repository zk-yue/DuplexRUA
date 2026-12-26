"""Check the stacking episode hooks using CPU tensors."""

from types import SimpleNamespace

import numpy as np
import pytest

from isaac.tasks import rgb_stack_spec as spec

torch = pytest.importorskip("torch")
from isaac.tasks.stack_episode import StackEpisode  # noqa: E402


class _Backend:
    device = "cpu"
    max_episode_length = 7200

    def __init__(self, cfg, render_mode):
        self.cfg = cfg
        self.extras = {}
        self.episode_length_buf = torch.zeros(1, dtype=torch.long)
        self.tcp = torch.tensor(spec.TASK_HOME_TCP)
        self.surfaces = torch.tensor([[0, 0, 0], [0, 0.085, 0]])

    def reset(self, *, seed, options):
        self._reset_stack_goal()
        self._update_task_evaluation()

    def get_cube_poses(self):
        return {
            color: (
                np.array([0.45, 0, self.cfg.ground_height + (i + 0.5) * spec.CUBE_SIZE]),
                np.array([1, 0, 0, 0]),
            )
            for i, color in enumerate(self.target_order)
        }


class _Episode(StackEpisode, _Backend):
    pass


@pytest.fixture
def episode():
    return _Episode(
        SimpleNamespace(
            seed=0,
            language="zh",
            instruction=None,
            target_order=None,
            randomize_order=True,
            cube_size=spec.CUBE_SIZE,
            ground_height=0.03,
            xy_tol=spec.DEFAULT_XY_TOL,
            z_tol=spec.DEFAULT_Z_TOL,
            tilt_tol_deg=spec.DEFAULT_TILT_DEG,
            release_clearance_m=spec.DEFAULT_RELEASE_CLEARANCE,
            success_hold_steps=2,
            terminate_on_success=True,
            episode_timeout_enabled=True,
        )
    )


def test_reset_options_apply_once_and_seed_reproduces_goal(episode):
    episode.reset(seed=25)
    expected = episode.target_order, episode.instruction
    order = ("blue", "green", "red")
    instruction = spec.format_instruction(order, language="en")
    episode.reset(options={"instruction": instruction, "order": spec.DEFAULT_ORDER})
    assert (episode.target_order, episode.instruction) == (order, instruction)
    np.testing.assert_array_equal(episode._goal_order_tensor.numpy(), spec.order_to_matrix(order)[None])
    episode.reset(seed=25)
    assert (episode.target_order, episode.instruction) == expected


def test_success_requires_consecutive_steps_and_reset_clears_hold(episode):
    episode.reset()
    assert episode.extras["task"]["base_on_table"]
    assert not episode._get_dones()[0].item()
    assert episode._get_rewards().item() == pytest.approx(episode.extras["task"]["reward"])
    # Returning the gripper to the top cube interrupts the release condition.
    top = episode.get_cube_poses()[episode.target_order[-1]][0]
    episode.tcp = torch.tensor(top)
    assert not episode._get_dones()[0].item()
    assert episode.extras["task"]["held_steps"] == 0
    episode.tcp = torch.tensor(spec.TASK_HOME_TCP)
    assert not episode._get_dones()[0].item()
    assert episode._get_dones()[0].item()
    assert episode.extras["task"]["task_completed"]
    episode.reset()
    assert episode.extras["task"]["held_steps"] == 0
    assert not episode.extras["task"]["task_completed"]


def test_interactive_mode_can_disable_episode_timeout(episode):
    episode.reset()
    episode.cfg.terminate_on_success = False
    episode.episode_length_buf.fill_(episode.max_episode_length)
    assert episode._get_dones()[1].item()
    episode.cfg.episode_timeout_enabled = False
    terminated, timeout = episode._get_dones()
    assert not terminated.item() and not timeout.item()
