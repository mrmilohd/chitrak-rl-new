"""Command terms for Chitrak.

`TurnInPlaceVelocityCommand` exists because Isaac Lab's stock
`UniformVelocityCommand` samples each axis INDEPENDENTLY:

    vel_command_b[:, 0] = uniform(*ranges.lin_vel_x)   # 0.0 .. 0.5
    vel_command_b[:, 1] = uniform(*ranges.lin_vel_y)   # 0.0 .. 0.3
    vel_command_b[:, 2] = uniform(*ranges.ang_vel_z)   # 0.0 .. 0.2

so a *stationary* turn (vx~0 AND vy~0 AND wz>0) needs both linear axes to land
near zero by chance: P(vx<0.05) * P(vy<0.03) ~ 1% of resamples. The policy
therefore sees turning almost exclusively while translating, and learns arcs
rather than spinning on the spot. Measured on the 2026-08-03 run:

    arc      vx=0.30 + wz=0.20  ->  achieved wz 0.259   (good)
    in place        wz=0.20     ->  achieved wz 0.097   (weak)
    in place        wz=0.10     ->  achieved wz -0.016  (wrong direction)

This term reserves a configurable fraction of environments for turn-in-place:
linear axes forced to zero, yaw drawn from its own range.

`rel_standing_envs` does NOT do this -- standing envs get ALL THREE axes zeroed
(see UniformVelocityCommand._update_command), which is the opposite of what is
wanted here.
"""

from __future__ import annotations

from dataclasses import MISSING

import torch

from isaaclab.envs.mdp.commands.velocity_command import UniformVelocityCommand
from isaaclab.envs.mdp.commands.commands_cfg import UniformVelocityCommandCfg
from isaaclab.utils.configclass import configclass


class TurnInPlaceVelocityCommand(UniformVelocityCommand):
    """Uniform velocity command with a guaranteed share of turn-in-place commands."""

    cfg: TurnInPlaceVelocityCommandCfg

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)

        if self.cfg.rel_turn_in_place_envs <= 0.0:
            return

        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        if ids.numel() == 0:
            return

        pick = torch.rand(ids.numel(), device=self.device) <= self.cfg.rel_turn_in_place_envs
        turn_ids = ids[pick]
        if turn_ids.numel() == 0:
            return

        # zero the linear axes so the ONLY task is rotation
        self.vel_command_b[turn_ids, 0] = 0.0
        self.vel_command_b[turn_ids, 1] = 0.0

        # Draw yaw from a dedicated range. Reusing ranges.ang_vel_z would let a
        # turn-in-place env sample wz ~ 0, i.e. an all-zero command, which is a
        # standing env -- not a turning one. Bound magnitude away from zero.
        lo, hi = self.cfg.turn_in_place_ang_vel_z
        mag = torch.empty(turn_ids.numel(), device=self.device).uniform_(lo, hi)
        if self.cfg.turn_in_place_symmetric:
            sign = torch.where(
                torch.rand(turn_ids.numel(), device=self.device) < 0.5, -1.0, 1.0
            )
            mag = mag * sign
        self.vel_command_b[turn_ids, 2] = mag

        # A turn-in-place env must not also be a standing env, or _update_command
        # would zero the yaw command we just set.
        self.is_standing_env[turn_ids] = False


@configclass
class TurnInPlaceVelocityCommandCfg(UniformVelocityCommandCfg):
    """Configuration for :class:`TurnInPlaceVelocityCommand`."""

    class_type: type = TurnInPlaceVelocityCommand

    rel_turn_in_place_envs: float = 0.0
    """Fraction of environments commanded to turn on the spot (linear axes zeroed).

    0.0 reproduces stock UniformVelocityCommand exactly. ~0.25 gives the policy a
    substantial share of pure-rotation experience without starving the forward
    task, which is what `track_lin_vel_xy_exp` (weight 2.5) still pays most for.
    """

    turn_in_place_ang_vel_z: tuple[float, float] = MISSING
    """Yaw magnitude range for turn-in-place envs, bounded AWAY FROM ZERO.

    Kept separate from ``ranges.ang_vel_z`` so these envs always get a meaningful
    rotation instead of occasionally sampling ~0 and degenerating into standing.
    """

    turn_in_place_symmetric: bool = False
    """If True, randomly negate the turn-in-place yaw command with p=0.5."""
