"""Drive a trained Chitrak policy through scripted commands, one video per command.

Unlike play_chitrak3.py (which replays whatever the env's sampler produces), this
holds explicit (vx, vy, wz) commands for fixed durations so each axis can be seen
in isolation. Each phase is written as its own mp4, named for the command.

    ./isaaclab.sh -p drive_chitrak.py --checkpoint <path/to/model_999.pt>

Output (default):
    run_results/commands/<shortform>.mp4      e.g. vx050.mp4, vy030.mp4, yaw050.mp4

Command ranges the walk policy was TRAINED on (chitrak_walk_env_cfg.py):
    lin_vel_x  0.0 .. 0.5 m/s
    lin_vel_y  0.0 .. 0.3 m/s   (one-sided -- positive/left only)
    ang_vel_z  0.0 .. 0.0       <-- yaw PINNED, heading_command=False

The yaw phase is therefore deliberately OUT OF DISTRIBUTION: the policy was never
rewarded for rotating. Expect it to ignore the command. That is the finding.
"""

import argparse
import os
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parent
_ISAACLAB = Path(os.environ.get("ISAACLAB_PATH") or _REPO.parent / "IsaacLab3")

_pre = argparse.ArgumentParser(add_help=False)
_pre.add_argument("--checkpoint", required=True)
_pre.add_argument("--task", default="Isaac-Velocity-Flat-Chitrak-Walk-Play-v0")
_pre.add_argument("--phase_steps", type=int, default=200, help="steps per phase (50 Hz)")
_pre.add_argument("--out_dir", default=str(_REPO / "run_results" / "run1"))
_pre.add_argument("--single", action="store_true",
                  help="write ONE continuous mp4 of the whole sequence instead of one per phase")
_pre.add_argument("--single_name", default="full_sequence.mp4")
_pre.add_argument("--sequence", choices=["basic", "full"], default="basic",
                  help="'full' adds turning phases (only meaningful if ang_vel_z was trained)")
_pre.add_argument("--cam_dist", type=float, default=1.3,
                  help="camera distance along the diagonal; smaller = more zoomed in")
_pre.add_argument("--cam_height", type=float, default=0.7, help="camera height above the robot")
_pre.add_argument("--fps", type=int, default=50)
_args, _ = _pre.parse_known_args()

# App up BEFORE the Chitrak configs resolve — see SETUP.md §5.
sys.path.insert(0, str(_REPO))
from isaaclab.app import AppLauncher  # noqa: E402

# visualizer=["kit"] sets the carb setting /isaaclab/visualizer/types, which makes
# SimulationContext.has_active_visualizers() True. ManagerBasedEnv only builds the
# ViewportCameraController when (has_gui or has_active_visualizers) and has_kit() --
# so without this, headless runs get controller=None and ViewerCfg's
# origin_type="asset_root" tracking silently never happens.
_app = AppLauncher(headless=True, enable_cameras=True, visualizer=["kit"]).app

import importlib.metadata as _md  # noqa: E402

import gymnasium as gym  # noqa: E402
import imageio.v2 as imageio  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry, parse_env_cfg  # noqa: E402

import chitrak_isaac  # noqa: F401,E402

# (vx, vy, wz, filename stem, human label)
BASIC = [
    (0.50, 0.00, 0.00, "vx050", "forward   vx=0.50"),
    (0.25, 0.00, 0.00, "vx025", "forward   vx=0.25 (half speed)"),
    (0.00, 0.00, 0.00, "stop", "stop      zero command"),
    (0.00, 0.30, 0.00, "vy030", "strafe    vy=0.30"),
    (0.35, 0.20, 0.00, "diag_vx035_vy020", "diagonal  vx=0.35 vy=0.20"),
    (0.00, 0.00, 0.50, "yaw050_ood", "YAW       wz=0.50 (out of distribution)"),
]

# Turning phases are only meaningful once ranges.ang_vel_z is non-zero in the walk
# cfg. With yaw pinned at (0,0) the policy was never rewarded for rotating and
# simply ignores a yaw command (measured: ~0.02 rad/s against a commanded 0.50).
FULL = [
    (0.00, 0.00, 0.00, "01_stop", "stop        zero command"),
    (0.25, 0.00, 0.00, "02_vx025", "forward     vx=0.25"),
    (0.50, 0.00, 0.00, "03_vx050", "forward     vx=0.50 (max)"),
    (0.00, 0.00, 0.00, "04_stop", "stop        zero command"),
    (0.00, 0.15, 0.00, "05_vy015", "strafe      vy=0.15"),
    (0.00, 0.30, 0.00, "06_vy030", "strafe      vy=0.30 (max)"),
    (0.35, 0.20, 0.00, "07_diag", "diagonal    vx=0.35 vy=0.20"),
    (0.00, 0.00, 0.10, "08_yaw010", "turn        wz=0.10"),
    (0.00, 0.00, 0.20, "09_yaw020", "turn        wz=0.20 (max trained)"),
    (0.30, 0.00, 0.20, "10_arc", "arc         vx=0.30 + wz=0.20"),
    (0.50, 0.00, 0.20, "11_fast_arc", "fast arc    vx=0.50 + wz=0.20"),
    (0.30, 0.15, 0.20, "12_all_axes", "all axes    vx=0.30 vy=0.15 wz=0.20"),
    (0.00, 0.00, 0.00, "13_stop", "stop        zero command"),
]

# harness override (2026-12-15): replay the SAME command set as evaluate.py v2, 100 steps (2 s) each
import json as _json
PHASES = []
for _vx, _vy, _wz, _kind in [
    (0.00, 0.00, 0.00, "stop"), (0.25, 0.00, 0.00, "lin"), (0.50, 0.00, 0.00, "lin"), (-0.25, 0.00, 0.00, "lin"), (-0.50, 0.00, 0.00, "lin"),
    (0.00, 0.00, 0.00, "stop"), (0.00, 0.25, 0.00, "lin"), (0.00, 0.50, 0.00, "lin"), (0.00, -0.25, 0.00, "lin"), (0.00, -0.50, 0.00, "lin"),
    (0.35, 0.35, 0.00, "lin"), (0.35, -0.35, 0.00, "lin"),
    (0.00, 0.00, 0.10, "turn_inplace"), (0.00, 0.00, -0.10, "turn_inplace"), (0.00, 0.00, 0.25, "turn_inplace"), (0.00, 0.00, -0.25, "turn_inplace"),
    (0.00, 0.00, 0.50, "turn_inplace"), (0.00, 0.00, -0.50, "turn_inplace"),
    (0.30, 0.00, 0.30, "arc"), (0.30, 0.00, -0.30, "arc"), (0.50, 0.00, 0.50, "arc"), (0.50, 0.00, -0.50, "arc"),
    (-0.30, 0.00, 0.30, "arc"), (-0.30, 0.00, -0.30, "arc"), (0.30, 0.20, 0.30, "arc"), (0.30, -0.20, -0.30, "arc"),
    (0.00, 0.00, 0.00, "stop")]:
    PHASES.append((_vx, _vy, _wz, f"p{len(PHASES):02d}", f"{_kind} vx={_vx:+.2f} vy={_vy:+.2f} wz={_wz:+.2f}"))

env_cfg = parse_env_cfg(_args.task, device="cuda:0", num_envs=1)
agent_cfg = load_cfg_from_registry(_args.task, "rsl_rl_cfg_entry_point")
# rsl-rl 5.0.1 rejects some cfg fields (e.g. `stochastic`) without Isaac Lab's
# compat shim — train/play_rsl_rl.py both call this before building the runner.
agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, _md.version("rsl-rl-lib"))

# Isaac Lab draws velocity-command debug arrows above the base. At close camera
# range they completely hide a 0.24 m robot — the first zoomed render was nothing
# but a giant green arrow.
env_cfg.commands.base_velocity.debug_vis = False

# Zoomed bird's-eye that TRACKS the robot. The default viewer is a static world
# camera at eye=(7.5,7.5,7.5) — ~13 m out, so a 0.24 m robot is a speck.
# origin_type="asset_root" re-anchors eye/lookat to the robot each frame.
env_cfg.viewer.origin_type = "asset_root"
env_cfg.viewer.asset_name = "robot"
env_cfg.viewer.env_index = 0
env_cfg.viewer.eye = (_args.cam_dist, _args.cam_dist, _args.cam_height)
env_cfg.viewer.lookat = (0.0, 0.0, 0.0)
env_cfg.viewer.resolution = (1280, 720)

total_steps = len(PHASES) * _args.phase_steps
# Episode must outlast the sequence or a reset wipes the held command mid-run.
env_cfg.episode_length_s = max(env_cfg.episode_length_s, total_steps / 50.0 + 5.0)

env = gym.make(_args.task, cfg=env_cfg, render_mode="rgb_array")
env = RslRlVecEnvWrapper(env)

runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device="cuda:0")
runner.load(_args.checkpoint)
policy = runner.get_inference_policy(device="cuda:0")
print(f"[drive] loaded {_args.checkpoint}", flush=True)

out_dir = Path(_args.out_dir)
out_dir.mkdir(parents=True, exist_ok=True)
all_frames = []
_PH_IDX = []

term = env.unwrapped.command_manager.get_term("base_velocity")
# Sanity check: without visualizer=["kit"] above this is None, tracking silently
# no-ops, and the robot walks out of frame after ~1 s with no warning.
_cam = getattr(env.unwrapped, "viewport_camera_controller", None)
print(f"[drive] camera controller: {'ACTIVE (tracking)' if _cam else 'None (STATIC!)'}", flush=True)
if _cam is None:
    print("[drive] WARNING: camera will NOT follow the robot. See README section 6.", flush=True)


def _follow():
    """Re-aim at the robot. The controller's own callback also does this; calling
    it explicitly keeps the camera correct on the frame we are about to capture."""
    if _cam is not None:
        _cam.update_view_to_asset_root("robot")


obs = env.get_observations()
summary = []

with torch.inference_mode():
    for vx, vy, wz, stem, label in PHASES:
        cmd = torch.tensor([[vx, vy, wz]], device="cuda:0", dtype=torch.float32)
        # Pin the sampler too, so a resample cannot overwrite the held command.
        term.cfg.ranges.lin_vel_x = (vx, vx)
        term.cfg.ranges.lin_vel_y = (vy, vy)
        term.cfg.ranges.ang_vel_z = (wz, wz)
        print(f"[drive] {label}", flush=True)

        frames = []
        for _ in range(_args.phase_steps):
            term.vel_command_b[:] = cmd  # hold it every step
            actions = policy(obs)
            obs, _, _, _ = env.step(actions)
            _follow()
            f = env.unwrapped.render()
            if f is not None:
                frames.append(f)

        d = env.unwrapped.scene["robot"].data
        ach = (float(d.root_lin_vel_b[0][0]), float(d.root_lin_vel_b[0][1]),
               float(d.root_ang_vel_b[0][2]))
        path = out_dir / f"{stem}.mp4"
        if _args.single:
            _PH_IDX.append((label, len(all_frames), len(all_frames) + len(frames)))
            all_frames.extend(frames)
        elif frames:
            imageio.mimsave(path, frames, fps=_args.fps, macro_block_size=1)
        print(f"[drive]   achieved vx={ach[0]:+.3f} vy={ach[1]:+.3f} wz={ach[2]:+.3f}"
              f"  -> {path.name} ({len(frames)} frames)", flush=True)
        summary.append((label, vx, vy, wz, *ach, path.name))

print("\n[drive] === SUMMARY: commanded vs achieved ===", flush=True)
print(f"[drive] {'phase':<34}{'cmd vx':>8}{'ach vx':>8}{'cmd vy':>8}{'ach vy':>8}"
      f"{'cmd wz':>8}{'ach wz':>8}", flush=True)
for label, cvx, cvy, cwz, avx, avy, awz, fn in summary:
    print(f"[drive] {label:<34}{cvx:>8.2f}{avx:>8.3f}{cvy:>8.2f}{avy:>8.3f}"
          f"{cwz:>8.2f}{awz:>8.3f}", flush=True)

if _args.single and all_frames:
    single = out_dir / _args.single_name
    imageio.mimsave(single, all_frames, fps=_args.fps, macro_block_size=1)
    (out_dir / "replay_phases.json").write_text(_json.dumps(_PH_IDX))
    print(f"\n[drive] single video: {single}  ({len(all_frames)} frames, "
          f"{len(all_frames)/_args.fps:.1f}s)", flush=True)

env.close()
print(f"\n[drive] output -> {out_dir}", flush=True)
_app.close()
