"""Custom observation terms for Chitrak."""

from __future__ import annotations

import math
import torch
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def gait_clock(
    env: ManagerBasedRLEnv,
    command_name: str = "base_velocity",
    freq: float = 2.5,
    cmd_threshold: float = 0.02,
) -> torch.Tensor:
    """2D phase clock (sin, cos) for a diagonal trot; zero when standing still."""
    cmd = env.command_manager.get_command(command_name)
    is_moving = (torch.norm(cmd[:, :2], dim=1) > cmd_threshold) | (cmd[:, 2].abs() > cmd_threshold)
    t = env.episode_length_buf.float() * env.step_dt
    phase = 2.0 * math.pi * ((t * freq + gait_phase_offset(env)) % 1.0)
    clock = torch.stack([torch.sin(phase), torch.cos(phase)], dim=-1)
    return clock * is_moving.unsqueeze(-1).float()

def gait_phase_offset(env) -> torch.Tensor:
    """Per-env gait phase offset in [0, 1), re-drawn at every reset by `randomize_gait_phase`.

    Diagnostic 2026-12-15 (~/chitrak_ws/symdiag): with the clock tied to episode_length_buf (reset to 0), EVERY episode started at
    phase 0, so the trot schedule always lifted FL+BR first. Policies of 3 different seeds all learned a fixed front-left-forward
    stance (+2.5..+8 cm); shifting the start by half a cycle removed it. A random start phase makes FL-first and FR-first equally common.
    """
    off = getattr(env, "_gait_phase_offset", None)
    if off is None or off.shape[0] != env.num_envs:
        off = torch.rand(env.num_envs, device=env.device)
        env._gait_phase_offset = off
    return off


def randomize_gait_phase(env, env_ids: torch.Tensor | None) -> None:
    """Reset event: new random gait start phase for the reset envs."""
    off = gait_phase_offset(env)
    if env_ids is None:
        off[:] = torch.rand_like(off)
    else:
        off[env_ids] = torch.rand(len(env_ids), device=off.device)
