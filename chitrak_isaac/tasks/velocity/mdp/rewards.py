from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.assets import RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor
from isaaclab.utils.math import quat_apply, quat_apply_inverse

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def base_height_exp(
    env: ManagerBasedRLEnv,
    target_height: float,
    std: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward the asset for approaching a target base height, exponential kernel.

    Same shape as the stock velocity-tracking rewards (exp(-error^2/std^2)):
    positive, bounded in (0, 1], peaks at `target_height`, falls off
    symmetrically on either side -- rewards standing taller as height
    approaches the target without unboundedly rewarding jumping past it
    (unlike a plain `reward = height` term, which has no ceiling).

    Isaac Lab's stock `base_height_l2` is the penalty version of this same
    quantity (squared error, negative weight); this is a positive-reward
    variant of the same underlying error term.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    height_error = torch.square(asset.data.root_pos_w[:, 2] - target_height)
    return torch.exp(-height_error / std**2)


def trot_contact_schedule(
    env: ManagerBasedRLEnv,
    sensor_cfg_a: SceneEntityCfg,
    sensor_cfg_b: SceneEntityCfg,
    command_name: str = "base_velocity",
    freq: float = 2.5,
    duty: float = 0.55,
    cmd_threshold: float = 0.02,
    force_threshold: float = 0.5,
) -> torch.Tensor:
    """Reward matching a diagonal trot contact schedule (pair A = FR+BL, pair B = FL+BR).

    When moving (linear or yaw command above threshold), pair A is in stance for
    phase in [0, duty) and swing for [duty, 1), while pair B is shifted by 0.5.
    When stopped, all four feet are rewarded for staying in contact.
    Returns fraction of feet matching the desired contact state in [0, 1].
    """
    cmd = env.command_manager.get_command(command_name)
    is_moving = (torch.norm(cmd[:, :2], dim=1) > cmd_threshold) | (cmd[:, 2].abs() > cmd_threshold)
    t = env.episode_length_buf.float() * env.step_dt
    from .observations import gait_phase_offset
    phi_a = (t * freq + gait_phase_offset(env)) % 1.0
    phi_b = (phi_a + 0.5) % 1.0

    des_a = (~is_moving) | (phi_a < duty)
    des_b = (~is_moving) | (phi_b < duty)

    sensor_a: ContactSensor = env.scene.sensors[sensor_cfg_a.name]
    sensor_b: ContactSensor = env.scene.sensors[sensor_cfg_b.name]
    c_a = sensor_a.data.net_forces_w[:, sensor_cfg_a.body_ids, :].norm(dim=-1) > force_threshold
    c_b = sensor_b.data.net_forces_w[:, sensor_cfg_b.body_ids, :].norm(dim=-1) > force_threshold

    match_a = (c_a == des_a.unsqueeze(-1)).float().mean(dim=1)
    match_b = (c_b == des_b.unsqueeze(-1)).float().mean(dim=1)
    return 0.5 * (match_a + match_b)


def stand_still_joint_deviation(
    env: ManagerBasedRLEnv,
    command_name: str = "base_velocity",
    cmd_threshold: float = 0.02,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """L1 joint deviation from the default pose, ONLY while the command is zero (standing).

    Diagnostic 2026-12-15 (~/chitrak_ws/symdiag/symfix5.json): after a stop the robot freezes mid-stride; the stance asymmetry
    follows the gait phase at which it stopped (sign flips every half cycle, back feet 4-9 cm apart fore/aft) and nothing in the
    reward asks it to square up again. Always-on posture penalties (run 1340) fought walking; this one is zero while moving.
    """
    from isaaclab.envs import mdp as base_mdp
    dev = base_mdp.joint_deviation_l1(env, asset_cfg)
    if not torch.is_tensor(dev):
        dev = dev.torch if hasattr(dev, "torch") else torch.as_tensor(dev)
    cmd = env.command_manager.get_command(command_name)
    standing = (torch.norm(cmd[:, :2], dim=1) <= cmd_threshold) & (cmd[:, 2].abs() <= cmd_threshold)
    return dev * standing.float()


def stand_still_vel_l1(
    env: ManagerBasedRLEnv,
    command_name: str = "base_velocity",
    cmd_threshold: float = 0.02,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """L1 base xy linear speed + |yaw rate|, ONLY while the command is zero (standing).

    Targets slow deceleration on moving->stop transitions (Exp B stop 2/3 had exy=0.017/0.023,
    ewz=0.030/0.029 because track_lin std=0.20 / track_ang std=0.15 pay 96-99% for small drift).
    Identically zero while moving; 100% Markovian and exact L/R mirror-invariant.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    lin_vel = asset.data.root_lin_vel_b
    ang_vel = asset.data.root_ang_vel_b
    if not torch.is_tensor(lin_vel):
        lin_vel = lin_vel.torch if hasattr(lin_vel, "torch") else torch.as_tensor(lin_vel, device=env.device)
    if not torch.is_tensor(ang_vel):
        ang_vel = ang_vel.torch if hasattr(ang_vel, "torch") else torch.as_tensor(ang_vel, device=env.device)
    cmd = env.command_manager.get_command(command_name)
    standing = (torch.norm(cmd[:, :2], dim=1) <= cmd_threshold) & (cmd[:, 2].abs() <= cmd_threshold)
    vel_err = torch.norm(lin_vel[:, :2], dim=1) + ang_vel[:, 2].abs()
    return vel_err * standing.float()


def _as_torch(x, device) -> torch.Tensor:
    if torch.is_tensor(x):
        return x
    return x.torch if hasattr(x, "torch") else torch.as_tensor(x, device=device)


def stand_still_dof_vel_l2(
    env: ManagerBasedRLEnv,
    command_name: str = "base_velocity",
    cmd_threshold: float = 0.02,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Squared joint velocity norm ONLY while command is zero (standing).

    Suppresses Stop 2/3 post-motion twist chatter on planted feet (ewz=0.042, w_sd=0.032)
    with zero tax while moving. Exact L/R mirror-invariant.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    jvel = _as_torch(asset.data.joint_vel, env.device)
    cmd = _as_torch(env.command_manager.get_command(command_name), env.device)
    standing = (torch.norm(cmd[:, :2], dim=1) <= cmd_threshold) & (cmd[:, 2].abs() <= cmd_threshold)
    return torch.sum(torch.square(jvel), dim=1) * standing.float()


def foot_tip_slide(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    command_name: str = "base_velocity",
    cmd_threshold: float = 0.05,
    force_threshold: float = 0.5,
) -> torch.Tensor:
    """EXACT world-frame STL foot-tip horizontal slip speed while in stance contact (moving only).

    CRITICAL: Uses `body_link_lin_vel_w` & `body_link_ang_vel_w` (link actor / knee origin),
    NOT `body_lin_vel_w` (which is CoM velocity 7.25 cm down the calf in IsaacLab 3 and caused
    an 8.9x phantom slip penalty on clean walking in O1/O2/P1).
    Gated OFF at stops so it never blocks squaring steps. Exact L/R mirror-invariant.
    """
    cmd = _as_torch(env.command_manager.get_command(command_name), env.device)
    moving = (torch.norm(cmd[:, :2], dim=1) > cmd_threshold) | (cmd[:, 2].abs() > cmd_threshold)

    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    forces = _as_torch(contact_sensor.data.net_forces_w, env.device)[:, sensor_cfg.body_ids, :]
    contacts = (forces.norm(dim=-1) > force_threshold).float()

    asset: RigidObject = env.scene[asset_cfg.name]
    body_ids = asset_cfg.body_ids
    cache_key = f"_slide_tip_local_{tuple(body_ids)}"
    local_tip = getattr(env, cache_key, None)
    body_quat_w = _as_torch(asset.data.body_link_quat_w, env.device)[:, body_ids, :]
    body_lin_vel_w = _as_torch(asset.data.body_link_lin_vel_w, env.device)[:, body_ids, :]
    body_ang_vel_w = _as_torch(asset.data.body_link_ang_vel_w, env.device)[:, body_ids, :]

    if local_tip is None:
        names = asset.data.body_names
        offs = []
        for bid in body_ids:
            y_sign = 1.0 if names[bid].startswith(("fl", "bl")) else -1.0
            offs.append([0.1541, y_sign * 0.0171, -0.0287])
        local_tip = torch.tensor(offs, device=env.device, dtype=body_lin_vel_w.dtype)
        setattr(env, cache_key, local_tip)

    off_exp = local_tip.unsqueeze(0).expand_as(body_lin_vel_w)
    r_w = quat_apply(body_quat_w.reshape(-1, 4), off_exp.reshape(-1, 3)).reshape_as(body_lin_vel_w)
    v_tip_w = body_lin_vel_w + torch.linalg.cross(body_ang_vel_w, r_w, dim=-1)
    slip_xy = v_tip_w[:, :, :2].norm(dim=-1)
    return torch.sum(slip_xy * contacts, dim=1) * moving.float()


def rear_foot_x_limit(
    env: ManagerBasedRLEnv,
    x_max: float = -0.12,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=["bl_calf_link", "br_calf_link"]),
) -> torch.Tensor:
    """Body-frame forward-x soft barrier on rear foot-tip position: sum(relu(x_tip_b - x_max)).

    Pass 22 #2 exact 34/34 URDF FK separatrix guard: reuses exact STL tip offset from knee origin,
    rotated into base frame. Costs 0.000 at default (-0.164 m) and ALL 24 good runs ([-0.180, -0.128 m]),
    while sealing BOTH stilt-rear AND 3-leg tucked-rear collapse ([-0.111, -0.003 m]).
    Exact L/R mirror-invariant.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    body_ids = asset_cfg.body_ids
    cache_key = f"_rear_x_tip_local_{tuple(body_ids)}"
    local_tip = getattr(env, cache_key, None)

    body_pos_w = _as_torch(asset.data.body_link_pos_w, env.device)[:, body_ids, :]
    body_quat_w = _as_torch(asset.data.body_link_quat_w, env.device)[:, body_ids, :]
    root_pos_w = _as_torch(asset.data.root_pos_w, env.device)
    root_quat_w = _as_torch(asset.data.root_quat_w, env.device)

    if local_tip is None:
        names = asset.data.body_names
        offs = []
        for bid in body_ids:
            y_sign = 1.0 if names[bid].startswith(("fl", "bl")) else -1.0
            offs.append([0.1541, y_sign * 0.0171, -0.0287])
        local_tip = torch.tensor(offs, device=env.device, dtype=body_pos_w.dtype)
        setattr(env, cache_key, local_tip)

    off_exp = local_tip.unsqueeze(0).expand_as(body_pos_w)
    r_w = quat_apply(body_quat_w.reshape(-1, 4), off_exp.reshape(-1, 3)).reshape_as(body_pos_w)
    p_tip_w = body_pos_w + r_w
    rel_w = p_tip_w - root_pos_w.unsqueeze(1)
    root_quat_exp = root_quat_w.unsqueeze(1).expand(-1, rel_w.shape[1], -1)
    p_tip_b = quat_apply_inverse(root_quat_exp.reshape(-1, 4), rel_w.reshape(-1, 3)).reshape_as(rel_w)
    return torch.sum(torch.relu(p_tip_b[:, :, 0] - x_max), dim=1)
