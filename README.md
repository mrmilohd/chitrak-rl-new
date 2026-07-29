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

`main`'s `README_main.md` and `MIGRATION.md` were written for a **Tesla T4** on the CUDA 12 /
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
  installing both is `ResolutionImpossible`. *(This bug also exists on `main`: its
  `requirements.txt` pins `wandb==0.28.0`, which cannot resolve against Isaac Sim at all. It only
  ever worked because `MIGRATION.md` installed wandb in a **separate** pip call, so pip never
  performed a joint resolution.)*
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

**Use `train_chitrak3.py`, not `train_chitrak.py`.**

```bash
cd $ISAACLAB_PATH
./isaaclab.sh -p $HOME/chitrak_ws/chitrak-rl-new/train_chitrak3.py \
  --task Isaac-Velocity-Flat-Chitrak-Walk-v0 --num_envs 4096 --max_iterations 1000 --viz none
```

`train_chitrak.py` delegates to `scripts/reinforcement_learning/rsl_rl/train.py`, which Isaac Lab
3.0 **deprecates** in favour of `train_rsl_rl.py` / `./isaaclab.sh train`.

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
"never pass `--video`" warning does not apply — that was a T4 limitation, where `--video` loaded
`rtx.raytracing.plugin` and hung forever compiling shaders.

```bash
cd $ISAACLAB_PATH
./isaaclab.sh -p $HOME/chitrak_ws/chitrak-rl-new/play_chitrak3.py \
  --task Isaac-Velocity-Flat-Chitrak-Walk-Play-v0 --num_envs 1 \
  --video --video_length 200 --viz none
```

Output lands **inside the run directory**, next to the checkpoints:

```
$ISAACLAB_PATH/logs/rsl_rl/chitrak_walk/<timestamp>/videos/play/rl-video-step-0.mp4
```

This is Isaac Lab 3.0's convention — **not** the repo's `video_logs/runN/` layout, so the
run-dir → `runN` mapping (and the `.registry` guessing hazard `main` warns about) is moot here.

`play_chitrak3.py` launches the app with `enable_cameras=True`, which native recording requires,
and applies the same pre-launch ordering fix as the trainer.

The `play_log_chitrak.py` → `mujoco/replay_to_mp4.py` pipeline remains useful for **offline
trajectory analysis** (foot heights, duty factors from the `.npz`) — just not for rendering.

### Interactive viewing (optional)

Isaac Sim supports WebRTC livestreaming via `--livestream 2`. It needs **TCP 49100** and
**UDP 47998** reachable from the client; `ssh -L` cannot forward UDP, so use the LAN address or a
VPN. The endpoints have **no authentication or encryption** — never expose them publicly.

---

## 7. Code changes on this branch

Only three, all mechanical. The robot cfg, USD asset, reward terms and env structure are untouched.

| Change | Files | Why |
|---|---|---|
| `from isaaclab.utils import configclass` → `from isaaclab.utils.configclass import configclass` | 5 config files | In 3.0 `isaaclab.utils.configclass` is a **module**, not the decorator. The old form works only until something imports the submodule first, after which the module shadows the function → `TypeError: 'module' object is not callable`. The explicit form is import-order independent. |
| `policy = RslRlPpoActorCriticCfg(...)` → separate `actor` / `critic` `RslRlMLPModelCfg` | `agents/rsl_rl_ppo_cfg.py` | rsl-rl 5.0.1 API, matching Go2's config in Isaac Lab 3.0. `actor_hidden_dims`→`actor.hidden_dims`, `init_noise_std`→`actor.distribution_cfg.init_std`; `algorithm` unchanged. **All tuned values carried over exactly**, along with the full tuning commentary. |
| New launchers | `train_chitrak3.py`, `play_chitrak3.py` | See [§5](#5-train). |

`train_chitrak.py`, `play_chitrak.py`, `train_and_record.sh`, `record_chitrak.sh`, `auto_record.sh`
and `install.sh` are left untouched for `main` — **they do not work on this branch's stack.**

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
gait-quality problem, see **`README_main.md`** (this branch's copy of `main`'s README) and
`MIGRATION.md`. Those sections are hardware-independent and still apply in full — only the
installation and launcher instructions are superseded here.
