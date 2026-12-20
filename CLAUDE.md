# Chitrak on kratos — session handoff

Quadruped locomotion RL. 1.3 kg, 12 DOF, Isaac Lab + RSL-RL PPO.
This file is the short version; `SETUP.md` has the full detail and the reasoning.

> **`CLAUDE1.md` in `$HOME` is OBSOLETE.** It describes the Lightning AI / Tesla T4 setup
> (Python 3.11, Isaac Sim 5.1.0, `/teamspace/...` paths). None of it applies here.

---

## Machine + stack

**kratos**: RTX 5070 Ti (Blackwell / sm_120, 16 GB), driver 595.71.05, Ubuntu 24.04. **Shared** —
other users are on the GPU constantly; always `nvidia-smi` before launching.

```
venv    ~/venvs/isaacsim6      Python 3.12
repo    ~/chitrak_ws/chitrak-rl-new     branch: kratos-isaacsim6
lab     ~/chitrak_ws/IsaacLab3          v3.0.0-beta2.patch1
        isaacsim 6.0.1.0 · rsl-rl-lib 5.0.1 · torch cu128 (sm_120) · numpy 2.3.1
```

```bash
source ~/venvs/isaacsim6/bin/activate
export ISAACLAB_PATH=$HOME/chitrak_ws/IsaacLab3 OMNI_KIT_ACCEPT_EULA=Y
```

**Why 6.0.1 and not the repo's original 5.1.0:** Isaac Sim 5.1.0 **segfaults** in its RTX renderer
on Blackwell + driver 595 (proven by A/B: same probe, 5.1.0 → SIGSEGV exit 139, 6.0.1 → clean,
1260 physics steps/s). 5.1.0 targets driver 580 / CUDA 12.8 / Python 3.11; 6.0.1 targets
595.58.03+ / CUDA 13 / Python 3.12 — which is this box. Every "Python 3.11 only / numpy<2 /
pypi.nvidia.com" rule in the old docs **inverts** here. See SETUP.md §1.

---

## Running things

Everything goes through `./isaaclab.sh -p`, from `$ISAACLAB_PATH`:

```bash
cd $ISAACLAB_PATH
# train
./isaaclab.sh -p ~/chitrak_ws/chitrak-rl-new/train_chitrak3.py \
  --task Isaac-Velocity-Flat-Chitrak-Walk-v0 --num_envs 4096 --max_iterations 1000 --viz none
# eval + video (one mp4 per command, or --single for one long clip)
./isaaclab.sh -p ~/chitrak_ws/chitrak-rl-new/drive_chitrak.py \
  --checkpoint <run>/model_999.pt --sequence full --single --out_dir <repo>/run_results/runN
```

`--headless` is deprecated in 3.0 → use `--viz none`. Logs land in
`$ISAACLAB_PATH/logs/rsl_rl/chitrak_walk/<timestamp>/`. W&B is live as `aaditya_b-iit-roorkee` /
project `chitrak-locomotion`.

**Long runs must be detached** (`setsid nohup ... &`) — an interrupted foreground run leaves an
orphaned Isaac Sim reparented to init, and the *next* launch then deadlocks against it with no
error. If something hangs, check for orphans first.

---

## Traps that cost real time (all fail silently)

1. **`train_chitrak3.py` launches the sim app BEFORE resolving Chitrak configs.** Stock
   `train_rsl_rl.py` resolves first, which aborts in `libusd_tf.so` (`free(): invalid pointer`)
   for these configs. Go1 doesn't trip it; Chitrak does. `CHITRAK_PRELAUNCH=0` reproduces.
2. **Camera won't follow unless `AppLauncher(..., visualizer=["kit"])`.** Without it
   `viewport_camera_controller` is `None`, `origin_type="asset_root"` no-ops, robot leaves frame
   in ~1 s. Not a headless limitation. `drive_chitrak.py` prints `camera controller: ACTIVE`.
3. **`commands.base_velocity.debug_vis = False`** when zoomed, or the command arrow hides the robot.
4. **rsl-rl 5.0.1:** `handle_deprecated_rsl_rl_cfg()` is required before `OnPolicyRunner`, and
   `get_observations()` returns obs only (not a tuple).
5. **`torch.cuda.is_available()` is not a GPU check** — it returns True with no sm_120 kernels.
   Run an actual kernel.

---

## Robot / task facts

- 12 DOF `{fr,fl,br,bl}_{hip_roll,hip_pitch,knee}_joint`; 1.3045 kg; motors 2.5 N·m, **8 rad/s**
- **Torque is not the constraint** — the 8 rad/s velocity cap is, and only in swing
- **`knee=0` is NOT a straight leg**; analytic 2-link IK does **not** work on this robot
- Init pose is load-bearing (fixes a 65 mm spawn penetration that caused years of "cannot stand")
- Commands are **one-sided** (`0..max`, not `±max`) — symmetric ranges let an oscillating policy
  score with zero net displacement, a measured exploit
- Reward maths: `Episode_Reward/<term> = episodic_sum / episode_length_s`; for a bounded-[0,1]
  kernel the max equals its weight

Full reward-design history, the three measured reward exploits, and the init-pose root cause are in
`README_main.md` — hardware-independent, still valid.

---

## Where the experiments are

| Run | Change | Mean reward | Notes |
|---|---|---|---|
| baseline | yaw pinned `(0,0)`, yaw weight 0.25 | **48.75** | matches the old T4 result (49.6–53.1) → port is sound |
| `lz8s56pk` | yaw `(0,0.2)`, weight 0.75 | **57.93** | yaw term at 84% of ceiling, not exploited; falls 0.50% |
| `fg7pvf4z` | + 5% turn-in-place sampling | *running* | weight still 0.75; isolates the sampling change |

**Reward scale changed** between rows 1 and 2 (weight 0.25→0.75 raises the ceiling), so 48.75 vs
57.93 is not a like-for-like comparison. What *is* comparable: `error_vel_xy` held (0.0212 → 0.0205)
and falls dropped (0.72% → 0.50%).

### The open problem

Turning works **in arcs** but poorly **in place** (measured on `lz8s56pk`: arc vx 0.30 + wz 0.20 →
0.259 achieved; in-place wz 0.20 → 0.097; in-place wz 0.10 → **−0.016**, wrong direction).

Cause: stock `UniformVelocityCommand` samples axes independently, so pure rotation
(vx≈0 ∧ vy≈0 ∧ wz>0) is ~1% of samples. Fix in
`chitrak_isaac/tasks/velocity/mdp/commands.py` — `TurnInPlaceVelocityCommand` reserves a fraction of
envs for pure rotation with yaw bounded away from zero. Currently `rel_turn_in_place_envs=0.05`.
Raise it if in-place turning stays weak; watch `error_vel_xy` for forward-task regression.

Note `rel_standing_envs` does **not** do this — it zeroes all three axes.

Also still open from the original project: gait quality. Duty factor 91–95% per leg (a trot is
~50%) — it walks by shuffling, and `track_lin_vel_xy_exp` sits near its ceiling so a shuffle and a
clean trot score alike. `feet_air_time` is inert (~0.0003).

---

## Not verified on this stack

Stand task · `verify_usd.py` masses (expect 1.3045 kg total, 0.531 torso) · MuJoCo replay under
numpy 2.x · rough/flat variants.

---

## Conventions

- Videos → `run_results/runN/`, **not committed** (`.gitignore` has `*.mp4`); regenerate from a checkpoint
- `main` branch is the T4 stack and does **not** run here; its removed files are recoverable with
  `git show 21bd5a5:<file>`
- Don't act on single-run readings — instantaneous end-of-phase velocities (especially uncommanded
  yaw) swing a lot run to run. Compare at matched fall rates, not matched iteration.
