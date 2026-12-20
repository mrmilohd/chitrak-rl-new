"""Single-pass sanity check: registration, live config values, and GPU stepping.

One Isaac Sim launch instead of several — app startup dominates, so bundling every
check into one process keeps this to ~1 min rather than several.

    ./isaaclab.sh -p tools/dry_run.py
"""

import sys
from pathlib import Path

from isaaclab.app import AppLauncher

_app = AppLauncher(headless=True).app

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry, parse_env_cfg  # noqa: E402

import chitrak_isaac  # noqa: F401,E402

TASK = "Isaac-Velocity-Flat-Chitrak-Walk-v0"
ok = True


def check(label, got, expect=None):
    global ok
    if expect is None:
        print(f"[dry] {label:<22} {got}", flush=True)
        return
    good = got == expect
    ok = ok and good
    print(f"[dry] {label:<22} {got}   {'OK' if good else f'EXPECTED {expect}'}", flush=True)


ids = sorted(k for k in gym.registry if "Chitrak" in k)
check("tasks registered", len(ids), 8)

cfg = parse_env_cfg(TASK, device="cuda:0", num_envs=64)
agent = load_cfg_from_registry(TASK, "rsl_rl_cfg_entry_point")

check("lin_vel weight", cfg.rewards.track_lin_vel_xy_exp.weight, 2.5)
check("ang_vel weight", cfg.rewards.track_ang_vel_z_exp.weight, 2.0)
check("ang_vel_z range", tuple(cfg.commands.base_velocity.ranges.ang_vel_z), (0.0, 0.2))
check("turn-in-place frac", cfg.commands.base_velocity.rel_turn_in_place_envs, 0.05)
check("command term", type(cfg.commands.base_velocity).__name__, "TurnInPlaceVelocityCommandCfg")
check("PPO actor init_std", agent.actor.distribution_cfg.init_std, 1.0)
check("action_scale", cfg.actions.joint_pos.scale, 0.25)

env = gym.make(TASK, cfg=cfg)
env.reset()
term = env.unwrapped.command_manager.get_term("base_velocity")
check("command term (live)", type(term).__name__, "TurnInPlaceVelocityCommand")

c = term.command
lin = c[:, :2].norm(dim=1)
frac = ((lin < 1e-6) & (c[:, 2].abs() > 0.05)).float().mean().item()
check("turn-in-place sampled", f"{frac * 100:.1f}% of envs (target ~5%)")

a = torch.zeros(env.unwrapped.action_space.shape, device="cuda:0")
for _ in range(5):
    _, rew, *_ = env.step(a)
check("GPU stepping", f"5 steps, mean reward {float(rew.mean()):+.4f}")

env.close()
print(f"\n[dry] RESULT: {'ALL OK' if ok else 'FAILED'}", flush=True)
_app.close()
sys.exit(0 if ok else 1)
