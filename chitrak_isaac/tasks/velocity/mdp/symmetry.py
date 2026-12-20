"""Exact left-right mirror symmetry augmentation for Chitrak.

Verified against description/urdf/chitrak_full.urdf and chitrak_isaac/robots/chitrak.py:
- Masses, CoMs, inertia tensors, and STL meshes are L/R mirror-symmetric under y -> -y.
- Joint ordering (12 DOF):
    0: bl_hip_roll,   1: br_hip_roll,   2: fl_hip_roll,   3: fr_hip_roll,
    4: bl_hip_pitch,  5: br_hip_pitch,  6: fl_hip_pitch,  7: fr_hip_pitch,
    8: bl_knee,       9: br_knee,      10: fl_knee,      11: fr_knee
- Under L <-> R mirror (y -> -y), EVERY joint swaps with its L/R twin AND negates:
    * hip_roll: L and R share the same x-axis sign -> roll flips sign under y -> -y.
    * hip_pitch & knee: L (+y axis) and R (-y axis) have opposite axes, opposite limits,
      and opposite default poses -> same physical pitch/knee angle is negated in joint space.
- gait_clock (sin(2*pi*phi), cos(2*pi*phi)): L <-> R swaps diagonal pairs (FR+BL <-> FL+BR),
  which is a half-period shift phi -> phi + 0.5, negating both sin and cos.
- Works identically for forward and backward vx (vx is invariant under y -> -y).
"""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

_LR_SWAP = (1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10)


def _mirror_joints(x: torch.Tensor) -> torch.Tensor:
    return -x[..., _LR_SWAP]


def _mirror_policy_obs(obs: torch.Tensor) -> torch.Tensor:
    m = obs.clone()
    # base_lin_vel (0:3): (vx, -vy, vz)
    m[..., 1] = -obs[..., 1]
    # base_ang_vel (3:6): (-wx, wy, -wz)
    m[..., 3] = -obs[..., 3]
    m[..., 5] = -obs[..., 5]
    # projected_gravity (6:9): (gx, -gy, gz)
    m[..., 7] = -obs[..., 7]
    # velocity_commands (9:12): (cmd_vx, -cmd_vy, -cmd_wz)
    m[..., 10] = -obs[..., 10]
    m[..., 11] = -obs[..., 11]
    # joint_pos (12:24), joint_vel (24:36), last_actions (36:48)
    m[..., 12:24] = _mirror_joints(obs[..., 12:24])
    m[..., 24:36] = _mirror_joints(obs[..., 24:36])
    m[..., 36:48] = _mirror_joints(obs[..., 36:48])
    # gait_clock (48:50): (sin, cos) -> (-sin, -cos)
    if obs.shape[-1] >= 50:
        m[..., 48:50] = -obs[..., 48:50]
    return m


def _mirror_actions(actions: torch.Tensor) -> torch.Tensor:
    return _mirror_joints(actions)


def compute_symmetric_states(
    env: ManagerBasedRLEnv,
    obs=None,
    actions: torch.Tensor | None = None,
    obs_type: str = "policy",
):
    """Augment observations and/or actions with their exact L/R mirror counterparts."""
    if obs is None and actions is None:
        return None, None

    obs_aug = None
    if obs is not None:
        if isinstance(obs, torch.Tensor):
            obs_aug = torch.cat((obs, _mirror_policy_obs(obs)), dim=0)
        else:
            # TensorDict (rsl-rl >= 3.0 / 5.0)
            batch_size = obs.batch_size[0]
            obs_aug = obs.repeat(2)
            for key in obs.keys():
                obs_aug[key][:batch_size] = obs[key][:]
                obs_aug[key][batch_size:] = _mirror_policy_obs(obs[key])

    actions_aug = None
    if actions is not None:
        actions_aug = torch.cat((actions, _mirror_actions(actions)), dim=0)

    return obs_aug, actions_aug
