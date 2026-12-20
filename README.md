# Chitrak — Locomotion RL on Isaac Lab (**kratos** branch)

Training walk and stand policies for **Chitrak**, a 1.3 kg 12-DOF quadruped from
[MARS, IIT Roorkee](https://github.com/marsiitr/chitrak), in NVIDIA Isaac Lab with RSL-RL PPO.

> **This branch targets one machine: `kratos` — RTX 5070 Ti (Blackwell / sm_120), NVIDIA driver
> 595.71.05, Ubuntu 24.04.**
>
> `main` targets **Isaac Sim 5.1.0 + Isaac Lab 2.3.2**, which **cannot run on this hardware at all**
> — Isaac Sim 5.1.0 segfaults in its RTX renderer on Blackwell with driver 595. This branch moves to
> **Isaac Sim 6.0.1 + Isaac Lab 3.0.0-beta2.patch1** and ports the task configs accordingly.
> Evidence in [§1](#1-why-this-branch-exists).

```bash
git clone -b kratos-isaacsim6 https://github.com/mrmilohd/chitrak-rl-new.git
cd chitrak-rl-new
./install_kratos.sh          # ~20 min, no sudo
```

---

## 1. Why this branch exists

`main`'s docs (preserved here as `README_main.md`) were written for a **Tesla T4** on the CUDA 12 /
driver 580 generation. Every hard constraint they state is specific to Isaac Sim 5.1.0, and **all of
them invert on this machine**:

| `main` says | Reality on kratos |
|---|---|
| "Python **3.11 ONLY** — Isaac Sim ships no 3.12+ wheels" | Isaac Sim 6.0.1 requires `==3.12.*` |
| "numpy **MUST stay <2**" | numpy 2.3.1 |
| install via `--extra-index-url https://pypi.nvidia.com` | 6.0.1 is **not on** pypi.nvidia.com; it's on regular PyPI |
| "torch installed transitively as 2.7.0+cu128" | resolves to **cu126** (no sm_120) — must be explicit |
| "`sudo apt-get install libglu1-mesa`" | already present; **no sudo needed anywhere** |
| Vulkan ICD missing → PhysX → CPU → deadlock (§6) | Vulkan works out of the box; that failure never occurs |
| "Never pass `--video` to `play.py`" (no RT cores) | 5070 Ti **has** RT cores — native recording works |

### The measured evidence

Identical probe script, same GPU, same driver — only the Isaac Sim version differs:

| | Isaac Sim 5.1.0 | Isaac Sim 6.0.1 |
|---|---|---|
| `SimulationApp` construct | **SIGSEGV** (`librtx.scenedb.plugin.so`) | ✅ |
| `sim.reset()` | never reached | ✅ 0.48 s |
| GPU physics stepping | never reached | ✅ **1260 steps/s** |
| Exit code | **139** | **0** |

The version/driver alignment is unambiguous:

| | Isaac Sim 5.1.0 | Isaac Sim 6.0.1 | **kratos** |
|---|---|---|---|
| Linux driver | tested 580.65.06 | min **595.58.03** | **595.71.05** |
| CUDA | 12.8 | **13** | **13.2** |
| Python | 3.11 | **3.12** | 3.12 |

kratos sits squarely in the Isaac Sim 6.0 generation.

---

## 2. The stack this branch installs

| Component | Version |
|---|---|
| Python | 3.12.3 |
| `isaacsim` | **6.0.1.0** (from PyPI) |
| Isaac Lab | **v3.0.0-beta2.patch1** (all **15** source packages) |
| `rsl-rl-lib` | **5.0.1** (was 3.0.1) |
| torch | 2.11.0+**cu128** — `arch_list` must contain `sm_120` |
| numpy | 2.3.1 |
| wandb | **0.26.0** (pinned, see below) |

### Pins that are not optional

- **`wandb<=0.26`** — 0.27+ requires `click>=8.2.0`, but `isaacsim-kernel` pins `click==8.1.7`;
  installing both is `ResolutionImpossible`. *(This bug also exists on the `main` branch: its
  `requirements.txt` pins `wandb==0.28.0`, which cannot resolve against Isaac Sim at all. It only
  ever worked because `MIGRATION.md` there installed wandb in a **separate** pip call, so pip
  never performed a joint resolution.)*
- **`psutil==5.9.8`**, **`typing_extensions==4.12.2`** — `isaacsim-kernel` pins these;
  `isaaclab_mimic` pulls `ipython`, which drags newer ones in.
- **torch must be installed explicitly from the cu128 index.** Resolving transitively gives the
  **cu126** build, whose `arch_list` stops at `sm_90` — no Blackwell kernels. It then fails at the
  first CUDA kernel *while `torch.cuda.is_available()` still returns `True`*.

### Things from `main` that are NOT needed here

- **The `share_cnn_encoders` patch.** It existed only because Isaac Lab 2.3.2 declared a kwarg
  rsl-rl 3.0.1 rejected. Isaac Lab 3.0 pairs with rsl-rl 5.0.1, where the field is expected.
  `install_kratos.sh` patches no vendor code.
- **`libglu1-mesa`**, the Vulkan ICD copy, and every other `sudo` step.
- **The MuJoCo pipeline for rendering** — see [§6](#6-video).

---

## 3. Install

```bash
./install_kratos.sh
```

Then add to `~/.bashrc`:

```bash
export PATH="$HOME/.local/bin:$PATH"
source $HOME/venvs/isaacsim6/bin/activate
export ISAACLAB_PATH=$HOME/chitrak_ws/IsaacLab3
export OMNI_KIT_ACCEPT_EULA=Y
```

Two details that will bite you if you deviate:

1. **`uv venv` needs `--seed`.** Without it the venv has no `pip` and every later step fails.
2. **All 15 Isaac Lab packages must be installed.** 2.3.2 had 5; installing only those gives
   `ModuleNotFoundError: No module named 'isaaclab_ovphysx'` when the locomotion velocity env cfg
   imports. `isaaclab_ovphysx`, `isaaclab_physx` and `isaaclab_newton` are required.

---

## 4. Verification ladder

Run in order; stop at the first failure.

```bash
source $HOME/venvs/isaacsim6/bin/activate
export ISAACLAB_PATH=$HOME/chitrak_ws/IsaacLab3 OMNI_KIT_ACCEPT_EULA=Y
```

**1. sm_120 kernels actually execute** — `torch.cuda.is_available()` is *not* sufficient:

```bash
python -c "
import torch; print(torch.__version__, torch.cuda.get_arch_list())
assert 'sm_120' in torch.cuda.get_arch_list()
print(torch.zeros(8,device='cuda').add_(1).sum().item())   # 8.0"
```

**2. Isaac Lab GPU physics** — bounded, unlike the stock `create_empty.py` tutorial, whose
`while simulation_app.is_running()` loop never terminates and can only end by timeout:

```bash
cd $ISAACLAB_PATH
./isaaclab.sh -p $HOME/chitrak_ws/chitrak-rl-new/tools/lab3_probe.py
# expect: sim.reset() returns, 200 steps, ~1260 steps/s, exit 0
```

**3. Stock Isaac Lab trains** (framework, independent of this repo):

```bash
cd $ISAACLAB_PATH
./isaaclab.sh train --rl_library rsl_rl --task Isaac-Velocity-Flat-Unitree-Go1-v0 \
  --num_envs 4 --max_iterations 2 --viz none
```

**4. Chitrak tasks register** — expect 8 ids:

```bash
cd $ISAACLAB_PATH
./isaaclab.sh -p $HOME/chitrak_ws/chitrak-rl-new/tools/check_registration.py
```

**5. Tiny Chitrak run:**

```bash
cd $ISAACLAB_PATH
./isaaclab.sh -p $HOME/chitrak_ws/chitrak-rl-new/train_chitrak3.py \
  --task Isaac-Velocity-Flat-Chitrak-Walk-v0 --num_envs 4 --max_iterations 3 --viz none
```

Expect learning iterations to print and a run dir under
`$ISAACLAB_PATH/logs/rsl_rl/chitrak_walk/<timestamp>/` with `model_*.pt` and `params/`.

---

## 5. Train

The trainer on this branch is **`train_chitrak3.py`**.

```bash
cd $ISAACLAB_PATH
./isaaclab.sh -p $HOME/chitrak_ws/chitrak-rl-new/train_chitrak3.py \
  --task Isaac-Velocity-Flat-Chitrak-Walk-v0 --num_envs 4096 --max_iterations 1000 --viz none
```

It replaces `main`'s `train_chitrak.py` (removed here — see [§7](#7-code-changes-on-this-branch)),
which delegated to `scripts/reinforcement_learning/rsl_rl/train.py`. Isaac Lab 3.0 **deprecates**
that script in favour of `train_rsl_rl.py` / `./isaaclab.sh train`.

Three non-obvious things `train_chitrak3.py` handles — each a hard failure otherwise:

1. **It launches the simulation app *before* the Chitrak configs resolve.** `train_rsl_rl.py` calls
   `resolve_task_config()` **before** `launch_simulation()`, importing the env cfg while Isaac Sim's
   USD runtime is uninitialised. For the Chitrak configs that aborts with `free(): invalid pointer`
   / **SIGABRT** inside `libusd_tf.so` — the dynamic-linker crash
   `isaaclab_tasks/utils/sim_launcher.py` warns about. Go1 does not trip it; Chitrak does.
   Set `CHITRAK_PRELAUNCH=0` to disable the workaround and reproduce the crash.
2. **`common.py` lives one directory above `train_rsl_rl.py`**, so its parent must be on `sys.path`
   or you get `ModuleNotFoundError: No module named 'common'`.
3. **`train_rsl_rl.py` has no `if __name__ == "__main__"` guard** — it exposes `run(argv)` and must
   be imported and called. `runpy` merely defines its functions and **exits 0 without training**.

CLI differences from `main`: `--headless` is deprecated (use `--viz none`); `--num_envs` and
`--max_iterations` are passed directly rather than via `TASK=`/`EXPERIMENT=` env vars.

**Never run two Isaac Sim processes at once** — they contend for VRAM and hang with no error.
`kratos` is **shared**, so check for *other users* too:

```bash
nvidia-smi
ps aux | grep -E "train_chitrak|isaaclab" | grep -v grep
```

4096 envs needs ~14–16 GB of the 16 GB card, i.e. exclusive access. Drop to 2048 (~8 GB) to coexist.

---

## 6. Video

**Native RTX recording works on this machine.** The 5070 Ti has RT cores, so `main`'s
"never pass `--video` to `play.py`" warning does not apply — that was a T4 limitation, where
`--video` loaded `rtx.raytracing.plugin` and hung forever compiling shaders.

There are two ways to record. Use the second one for anything you actually want to look at.

### 6.1 Quick replay of a checkpoint

```bash
cd $ISAACLAB_PATH
./isaaclab.sh -p $HOME/chitrak_ws/chitrak-rl-new/play_chitrak3.py \
  --task Isaac-Velocity-Flat-Chitrak-Walk-Play-v0 --num_envs 1 \
  --video --video_length 200 --viz none
```

Output goes **inside the run directory**, next to the checkpoints:

```
$ISAACLAB_PATH/logs/rsl_rl/chitrak_walk/<timestamp>/videos/play/rl-video-step-0.mp4
```

This uses Isaac Lab 3.0's own convention — **not** the repo's `video_logs/runN/` layout, so the
run-dir → `runN` mapping (and the `.registry` guessing hazard `main` warns about) is moot here.

It replays whatever the env's command sampler produces, from a **static** camera 13 m away. Fine
as a smoke test; the robot is a speck and you cannot choose what it does.

### 6.2 Scripted commands, one video per command (recommended)

`drive_chitrak.py` holds explicit `(vx, vy, wz)` commands for fixed durations and writes a separate
mp4 per phase, with a **zoomed camera that follows the robot**:

```bash
cd $ISAACLAB_PATH
./isaaclab.sh -p $HOME/chitrak_ws/chitrak-rl-new/drive_chitrak.py \
  --checkpoint $ISAACLAB_PATH/logs/rsl_rl/chitrak_walk/<timestamp>/model_999.pt
```

Writes to `run_results/commands/`:

```
vx050.mp4  vx025.mp4  stop.mp4  vy030.mp4  diag_vx035_vy020.mp4  yaw050_ood.mp4
```

It also prints a commanded-vs-achieved table, which is the actual deliverable — the video just
shows you *how* it achieved it:

```
phase                        cmd vx  ach vx  cmd vy  ach vy  cmd wz  ach wz
forward   vx=0.50              0.50   0.496    0.00   0.003    0.00   0.002
strafe    vy=0.30              0.00  -0.010    0.30   0.302    0.00  -0.221
diagonal  vx=0.35 vy=0.20      0.35   0.342    0.20   0.186    0.00   0.023
YAW       wz=0.50 (OOD)        0.00   0.003    0.00   0.001    0.50   0.022
```

Note the yaw row: `ang_vel_z` is pinned to `(0.0, 0.0)` during training
(`chitrak_walk_env_cfg.py`, `heading_command=False`), so **this policy cannot turn on command** —
it delivers ~4 % of a commanded 0.5 rad/s. That phase is deliberately out of distribution. Widening
`ranges.ang_vel_z` is a *training* change, not an evaluation one.

Useful flags: `--phase_steps` (default 200 = 4 s @ 50 Hz), `--cam_dist` / `--cam_height`,
`--out_dir`, `--task`, `--fps`.

### 6.3 Getting a good video — the four things that will silently break it

Each of these fails **without an error message**, which is what makes them expensive.

**1. The camera will not follow unless a visualizer is declared at launch.**
This is the big one. `ManagerBasedEnv` only builds the tracking controller when:

```python
if (self.sim.has_gui or self.sim.has_active_visualizers()) and has_kit():
    self.viewport_camera_controller = ViewportCameraController(self, self.cfg.viewer)
else:
    self.viewport_camera_controller = None      # <-- tracking silently no-ops
```

and `has_active_visualizers()` is:

```python
bool(get_setting("/isaaclab/visualizer/types")) or bool(get_setting("/isaaclab/video/auto_start_kit"))
```

`AppLauncher` sets `/isaaclab/visualizer/types` from its `visualizer` argument, so you need:

```python
AppLauncher(headless=True, enable_cameras=True, visualizer=["kit"])   # <-- visualizer is REQUIRED
```

Without it the controller is `None`, `ViewerCfg.origin_type="asset_root"` does nothing, the camera
stays wherever `ViewerCfg.eye` put it at construction, and the robot walks out of frame in ~1 s.
**It is not a headless limitation** — headless tracking works fine once the setting is present.
(The official `--video` path works because it sets the other setting, `auto_start_kit`.)
`drive_chitrak.py` prints `camera controller: ACTIVE (tracking)` at startup — if it says
`None (STATIC!)`, this is why.

**2. Turn off the command debug arrows when zoomed in.**
Isaac Lab draws velocity-command arrows above the base. At a 1.3 m camera distance they completely
obscure a 0.24 m robot — the first zoomed render was a full-frame green arrow and nothing else:

```python
env_cfg.commands.base_velocity.debug_vis = False
```

**3. Camera distance and phase length must move together.**
If the camera cannot track (see 1), the robot travels `phase_steps / 50 * vx` metres out of a fixed
frame — 4 s at 0.5 m/s is 2 m, far outside a 1.3 m shot. With tracking active this stops mattering;
without it, either pull the camera back or shorten the phases.

**4. Frame 0 is black.** The RTX renderer has not produced anything on the first `render()` call.
Harmless — one frame at 50 fps — but drop it if you need a clean first frame.

### 6.4 Two rsl-rl 5.0.1 API notes for any eval script

Both differ from rsl-rl 3.0.1 and produce confusing errors:

```python
agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, metadata.version("rsl-rl-lib"))
# required before OnPolicyRunner(...), else:
#   TypeError: MLPModel.__init__() got an unexpected keyword argument 'stochastic'

obs = env.get_observations()          # returns obs ONLY
# obs, _ = env.get_observations()  ->  ValueError: not enough values to unpack
```

### 6.5 Where the files go, and git

`run_results/` is **not** committed — `.gitignore` excludes `*.mp4`. Videos are build artefacts;
regenerate them from a checkpoint with the command above. Download them with the VSCode Explorer
(right-click → Download) or `scp`; they cannot be played in the editor over Remote-SSH.

### 6.6 The MuJoCo pipeline

`play_log_chitrak.py` → `mujoco/replay_to_mp4.py` remains useful for **offline trajectory analysis**
(foot heights, duty factors from the `.npz`) — just not for rendering, which is now native.

### Interactive viewing (optional)

Isaac Sim supports WebRTC livestreaming via `--livestream 2`. It needs **TCP 49100** and
**UDP 47998** reachable from the client; `ssh -L` cannot forward UDP, so use the LAN address or a
VPN. The endpoints have **no authentication or encryption** — never expose them publicly.

## 7. Code changes on this branch

Only three, all mechanical. The robot cfg, USD asset, reward terms and env structure are untouched.

| Change | Files | Why |
|---|---|---|
| `from isaaclab.utils import configclass` → `from isaaclab.utils.configclass import configclass` | 5 config files | In 3.0 `isaaclab.utils.configclass` is a **module**, not the decorator. The old form works only until something imports the submodule first, after which the module shadows the function → `TypeError: 'module' object is not callable`. The explicit form is import-order independent. |
| `policy = RslRlPpoActorCriticCfg(...)` → separate `actor` / `critic` `RslRlMLPModelCfg` | `agents/rsl_rl_ppo_cfg.py` | rsl-rl 5.0.1 API, matching Go2's config in Isaac Lab 3.0. `actor_hidden_dims`→`actor.hidden_dims`, `init_noise_std`→`actor.distribution_cfg.init_std`; `algorithm` unchanged. **All tuned values carried over exactly**, along with the full tuning commentary. |
| New launchers | `train_chitrak3.py`, `play_chitrak3.py` | See [§5](#5-train). |

### Files removed on this branch

This branch is **standalone for kratos**, so the Isaac Sim 5.1.0 / Isaac Lab 2.3.2 tooling has been
deleted rather than left to mislead: `install.sh`, `requirements.txt`, `train_chitrak.py`,
`play_chitrak.py`, `train_and_record.sh`, `record_chitrak.sh`, `auto_record.sh` and `MIGRATION.md`.
None of them can run on Blackwell + driver 595 — see [§1](#1-why-this-branch-exists). They remain on
`main` for T4-class hardware; `git show main:<file>` retrieves any of them.

`play_log_chitrak.py` and `mujoco/` are **kept** — superseded for rendering, still used for offline
`.npz` trajectory analysis (see [§6.6](#66-the-mujoco-pipeline)).

---

## 8. Status / not yet verified

Verified working on kratos:

- Isaac Sim 6.0.1 GPU physics — 1260 steps/s
- All 8 Chitrak tasks register
- Walk env instantiates and steps on GPU (obs `(N,48)`, act `(N,12)`), rewards computing
- Training runs, producing checkpoints, TensorBoard events and `params/*.yaml`
- Native RTX video recording

**Not yet verified — do not assume these work:**

- **Whether the ported hyperparameters reproduce `main`'s ~50 mean reward.** Only a 3-iteration
  smoke test has been run (mean reward −2.63). rsl-rl 3.0.1 → 5.0.1 is a major version jump and the
  PPO implementation may differ in ways that change results even with identical config values.
  **This is the most important open question on this branch.**
- The **stand** task and the rough/flat variants (only walk was exercised)
- `verify_usd.py` (expects total ≈ 1.3045 kg, torso 0.531 kg, calf ≈ 0.049 kg)
- The MuJoCo replay path under numpy 2.x on Python 3.12
- W&B logging (all runs so far used `WANDB_MODE=offline`)

---

## 9. Everything else

For the robot, reward design, the reward exploits found, the init-pose root cause and the open
gait-quality problem, see **`README_main.md`** — this branch's copy of `main`'s README, kept
precisely because that material is hardware-independent and still applies in full. Only its
installation and launcher instructions are superseded here (it describes files this branch has
removed; see [§7](#7-code-changes-on-this-branch)).

The longer-form gotchas dossier lives in `MIGRATION.md` on the `main` branch:
`git show main:MIGRATION.md`.
