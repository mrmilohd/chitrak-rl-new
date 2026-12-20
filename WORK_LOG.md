# Chitrak locomotion RL — work log

Quadruped locomotion reinforcement learning on NVIDIA Isaac Lab. 1.3 kg, 12-DOF robot from
MARS, IIT Roorkee.

This document is the **record of work done**: the platform migration, the diagnostic methodology,
the tooling built, and every experiment run. Configuration values and their justifications live in
[`EXPERIMENTS.md`](EXPERIMENTS.md); setup instructions in [`SETUP.md`](SETUP.md).

---

## Summary

| | |
|---|---|
| **Scope** | Two repositories: [`chitrak-isaac`](https://github.com/mrmilohd/chitrak-isaac) (env + rewards built from scratch, Jun–Jul 2026) and `chitrak-rl-new` (this one) |
| **Platform migration** | Isaac Sim 5.1.0 / Isaac Lab 2.3.2 → **6.0.1 / 3.0**, driven by a diagnosed hardware incompatibility |
| **Training runs** | 6 on this machine (4096 envs × 1000 iterations each) |
| **Policies trained** | walk, with velocity + yaw command tracking |
| **Best result** | mean reward 77.98, `error_vel_xy` **0.0246**, falls **0.17–0.50%** |
| **Baseline parity** | reproduced the prior Tesla T4 result (48.75 vs 49.6–53.1) on a completely different stack |
| **Tooling written** | ~680 lines: installer, 2 launchers, evaluation harness, 3 diagnostic probes, 1 custom command term |
| **Documentation** | ~880 lines across 3 documents |
| **Videos produced** | 10 clips across 5 evaluation runs (plus 10 in the earlier repo) |
| **Major bugs found** | phantom 77% mass overestimate · 3 silent Go1 scale bugs · unresolvable dependency pin · wrong CUDA build · USD init-order crash |

---

## Part 0 — Prior work (`chitrak-isaac`, Jun–Jul 2026)

Before this repository, the task was built from scratch in
[`mrmilohd/chitrak-isaac`](https://github.com/mrmilohd/chitrak-isaac) on the Tesla T4:
**20 commits, 2026-06-29 → 07-03, +5478 / −4694 lines**, plus 10 rendered videos and 3 logged
trajectories. That work established the environment, the reward set, and — more importantly — the
debugging methodology that everything since has relied on.

The engineering record lives in the **commit messages** (that repo has no design docs), so the
substantive findings are summarised here.

### Physics bug: a 77% phantom mass overestimate

`chitrak_simplified.urdf`'s `base_link` is an intentionally **massless reference link** — all torso
mass lives on `torso_link`, attached by a zero-offset fixed joint. This is a standard URDF
convention (Unitree's Go1 URDF uses the identical pattern).

The original USD conversion used `merge_fixed_joints=False`, keeping `base_link` as its own PhysX
rigid body. **PhysX cannot have a body with undefined mass, so it silently defaulted it to 1.0 kg** —
a **2.3045 kg simulated robot against a 1.3045 kg design**, present in *every* test and training run
up to that point.

Fixed by re-converting with `--merge-joints`, and verified against the *live simulated* robot rather
than the config. This is the origin of the project's habit of validating what the simulator actually
instantiated, not what the config claims.

### Three reward/observation scale bugs inherited from Go1

All found by checking Go1's stock numbers against **Chitrak's actual physical ranges** instead of
trusting copy-pasted values:

| Bug | Effect |
|---|---|
| `feet_air_time` **silently dead** | The stock function gates on `norm(cmd_xy) > 0.1`, but Chitrak's whole command range (±0.05 m/s/axis) tops out at ~0.0707 — the reward computed **exactly zero every step regardless of weight**. Fixed with a local copy taking a configurable threshold. |
| `track_lin_vel_xy_exp` `std = 0.5` | Go1's value — **10× Chitrak's entire command range**, making the exponential kernel nearly flat. Standing still against a 0.05 command still scored **~0.99 of max reward**. |
| `dof_torques_l2` weight | Go1's `−0.0002` **under-penalised torque saturation ~90×**, since Chitrak's `effort_limit` is 9.48× smaller and torque² terms scale by the square. |

A 15 kg robot's constants do not transfer to a 1.3 kg one, and two of these three failed **silently**
— producing plausible-looking training curves that were measuring nothing.

### Custom reward terms written

- **`knee_near_ground`** — after the first fixes the robot stopped falling but settled into a twisted
  pose, one leg straining at 2.4–2.5 N·m (saturated 96%+ of the time) while another rested on the
  ground doing almost nothing. `undesired_contacts` **cannot** detect this: the calf's foot-tip needs
  real ground force to support weight, so a force threshold cannot distinguish "foot bearing load"
  from "shin dragging" — they are the same rigid body. Solved **geometrically** instead: `calf_link`'s
  body origin coincides with the knee pivot (a joint origin is invariant to its own rotation), so
  `body_pos_w` gives knee height directly, independent of contact forces.
- **`hip_roll_deviation`** — penalises leg splay. Took the stand task's L/R asymmetry from 8° to 0.3°.

### Task framing: stand → walk, and why

The task was pivoted to stand-only, then **back to walking** after tracing the real (non-RL) control
stack: `gait_scheduler.py` keeps `step_frequency` at minimum and `step_height` unconditional **even
at v = 0** — i.e. real "standing still" is a perpetual in-place gait, never a locked pose. Go1's own
stock tasks likewise never disable `feet_air_time` or add static-pose terms.

**The target behaviour was defined by reading the robot's existing controller**, not assumed.

### Rebuild on Go2

The environment was stripped and rebuilt as a direct port of Go2's config after Go1-based diagnostics
had accumulated too many one-off changes to reason about — including fixing `torso_link` body
targeting and Chitrak's **left/right** joint-limit convention (its joints are one-sided and mirrored
L/R, unlike Go2's front/back symmetry).

### What carried forward

The current repository inherits from this work: the reward set and its custom terms, the Go2-derived
env structure, the MuJoCo replay pipeline, the `.npz` trajectory-logging approach, and the analysis
discipline — *validate against the live simulator, check inherited constants against real physical
ranges, and prefer geometric signals over force thresholds when a body serves two purposes.*

The later T4 work (documented in `README_main.md` / `ABLATIONS.md`) then found the **65 mm spawn
penetration** root cause and produced the walking policy this project reproduced as its baseline.

---

## Part 1 — Platform migration (the main engineering work)

### The problem

The project was developed on a **Tesla T4** (Lightning AI). Moving it to `kratos` — an **RTX 5070 Ti
(Blackwell / sm_120)** with driver 595.71.05 — the entire stack failed. Isaac Sim would not run at
all.

### Diagnosis

Rather than guess, I built a **bounded probe** (`tools/physx_probe.py`) that constructs a physics
scene, steps it a fixed number of times, and exits — then ran it identically on both Isaac Sim
versions on the same GPU and driver:

| | Isaac Sim 5.1.0 | Isaac Sim 6.0.1 |
|---|---|---|
| `SimulationApp` construct | **SIGSEGV** in `librtx.scenedb.plugin.so` | ✅ |
| `sim.reset()` | never reached | ✅ 0.48 s |
| GPU physics stepping | never reached | ✅ **1260 steps/s** |
| Exit code | **139** | **0** |

A controlled A/B with one variable. The version/driver alignment then explained it completely:

| | Isaac Sim 5.1.0 | Isaac Sim 6.0.1 | **kratos** |
|---|---|---|---|
| Linux driver | tested 580.65.06 | min **595.58.03** | **595.71.05** |
| CUDA | 12.8 | **13** | **13.2** |
| Python | 3.11 | **3.12** | 3.12 |

**kratos sits in the Isaac Sim 6.0 generation.** 5.1.0 cannot run on it — not a configuration
problem, and no amount of reinstalling would have fixed it.

**A methodological note worth keeping:** the stock `create_empty.py` tutorial everyone uses to smoke-
test Isaac Lab contains `while simulation_app.is_running()` — an **infinite loop**. It can only ever
end by timeout, so "it timed out" proves nothing. That is why a purpose-built bounded probe was
necessary, and it is what made the A/B conclusive.

### Migration executed

Every constraint in the original documentation **inverted**:

| Original docs say | Reality on kratos |
|---|---|
| "Python **3.11 ONLY** — no 3.12+ wheels" | 6.0.1 requires `==3.12.*` |
| "numpy **MUST stay <2**" | numpy 2.3.1 |
| install from `pypi.nvidia.com` | 6.0.1 is **not there** — only on PyPI |
| "torch installed transitively as `2.7.0+cu128`" | resolves to **cu126**, no sm_120 kernels |
| `sudo apt-get install libglu1-mesa` | already present — **no sudo needed anywhere** |
| Vulkan ICD broken → PhysX → CPU → deadlock | Vulkan works; that failure never occurs |
| "never pass `--video`" (no RT cores) | 5070 Ti **has** RT cores — native recording works |

Bugs found and fixed during the port:

1. **`requirements.txt` could not resolve at all.** `wandb==0.28.0` needs `click>=8.2.0` while
   `isaacsim-kernel` pins `click==8.1.7` → `ResolutionImpossible`. It only ever "worked" because the
   old install used two separate pip calls, so pip never performed a joint resolution. **This bug
   exists on the original branch too.**
2. **The torch pin didn't deliver what it claimed.** Without an explicit cu128 index, pip resolves
   the **cu126** build whose `arch_list` stops at `sm_90`. It then fails at the first CUDA kernel —
   *while `torch.cuda.is_available()` still returns `True`*. The installer now runs a **real kernel**
   as a hard gate.
3. **Isaac Lab 3.0 ships 15 source packages, not 2.3.2's 5.** Installing only the old five gives
   `ModuleNotFoundError: isaaclab_ovphysx`.
4. **`install.sh` shipped non-executable** (mode 644) — `./install.sh` fails on a fresh clone.
5. **`uv venv` omits pip** unless `--seed` is passed, breaking the first install step.

### Code ported

| Change | Files | Why |
|---|---|---|
| `configclass` import | 5 | In Isaac Lab 3.0 `isaaclab.utils.configclass` is a **module**, not the decorator. The old form works *until* something imports the submodule first, then it shadows the function → `TypeError: 'module' object is not callable`. **Import-order dependent**, which is why it passed some tests and failed others. |
| PPO config → rsl-rl 5.0.1 | 1 | `policy = RslRlPpoActorCriticCfg(...)` split into separate `actor` / `critic` `RslRlMLPModelCfg`; `init_noise_std` → `actor.distribution_cfg.init_std`. All tuned values and the full tuning commentary preserved verbatim. |
| New launchers | 2 new | Isaac Lab 3.0 deprecates the entry points the old scripts called. |

**The hardest bug:** Chitrak training aborted with `free(): invalid pointer` / **SIGABRT** inside
`libusd_tf.so`. Isolation showed the launcher was fine (the stock Go1 task trained through it) — the
fault was Chitrak-specific. Root cause: `train_rsl_rl.py` calls `resolve_task_config()` **before**
`launch_simulation()`, importing the env config while Isaac Sim's USD runtime is uninitialised.
`train_chitrak3.py` brings the app up first. Set `CHITRAK_PRELAUNCH=0` to reproduce the crash.

### Result

Training reproduced the prior T4 result on a completely different stack:

| | T4 (Isaac Sim 5.1.0, rsl-rl 3.0.1) | kratos (6.0.1, rsl-rl 5.0.1) |
|---|---|---|
| Mean reward | 49.6 – 53.1 | **48.75** |
| `error_vel_xy` | 0.0391 | **0.0212** (better) |
| Falls | < 0.5% | 0.72% |
| 1000 iterations | — | **1405 s → 400 s** once the GPU was uncontended |

Reproducing the science across a two-major-version jump in both the simulator and the RL library is
the actual validation that the port was correct.

---

## Part 2 — Tooling built

| File | Lines | Purpose |
|---|---|---|
| `install_kratos.sh` | 110 | One-shot installer, **no sudo**, no vendor patching. Includes a hard sm_120 gate and a post-install check that nothing clobbered the torch build. |
| `train_chitrak3.py` | 71 | Training launcher for Isaac Lab 3.0; handles the pre-launch ordering fix. |
| `play_chitrak3.py` | 49 | Checkpoint replay with native RTX video. |
| `drive_chitrak.py` | 201 | **Evaluation harness** — scripted command sequences with per-phase measurement and video. |
| `mdp/commands.py` | 94 | `TurnInPlaceVelocityCommand` — custom command term (see Part 4). |
| `tools/physx_probe.py` | 71 | Bounded PhysX probe; produced the migration evidence. |
| `tools/lab3_probe.py` | 50 | Bounded Isaac Lab GPU-physics probe. |
| `tools/check_registration.py` | 34 | Verifies all 8 gym task IDs register. |

### The evaluation harness

`drive_chitrak.py` was the main new capability. Instead of replaying whatever the environment's
random command sampler produced, it **holds explicit `(vx, vy, wz)` commands** for fixed durations,
measures achieved velocity per phase, and renders video — either one clip per command or one
continuous sequence.

This turns evaluation from "watch it and see" into a **repeatable measurement**: the same 13-phase
sequence run against every checkpoint gives a directly comparable commanded-vs-achieved table. It is
what made the yaw experiments in Part 4 interpretable, because aggregate metrics like `error_vel_yaw`
cannot distinguish *turning on command* from *not drifting*.

### Native video recording

The original pipeline rendered via `play_log → .npz → MuJoCo EGL` **only because the T4 has no RT
cores** — `--video` there loads `rtx.raytracing.plugin` and hangs forever compiling shaders. The
5070 Ti has RT cores, so native RTX recording works and that entire detour is unnecessary. (The
MuJoCo path is retained for off-GPU trajectory analysis — foot heights, duty factors — which it is
still the right tool for.)

Four non-obvious things had to be solved to get usable video, each failing **silently**:

1. **The camera will not track unless a visualizer is declared at launch.** `ManagerBasedEnv` builds
   `ViewportCameraController` only when `(has_gui or has_active_visualizers()) and has_kit()`, and
   `has_active_visualizers()` reads the carb setting `/isaaclab/visualizer/types`. So
   `AppLauncher(headless=True, enable_cameras=True, visualizer=["kit"])` is **required** — without
   it the controller is `None`, `origin_type="asset_root"` no-ops, and the robot walks out of frame
   in ~1 s. **This is not a headless limitation** — headless tracking works fine once the setting is
   present. Found by reading Isaac Lab's source, not from documentation.
2. **Command debug arrows hide the robot** when zoomed — the first close-up render was a full-frame
   green arrow. `commands.base_velocity.debug_vis = False`.
3. Without tracking, camera distance and phase length are coupled — 4 s at 0.5 m/s is 2 m of travel.
4. Frame 0 is black (RTX warm-up).

### Logging and reproducibility

- **W&B live logging** (`aaditya_b-iit-roorkee/chitrak-locomotion`) — every experiment run has a
  permanent link, listed in Part 4. Offline runs are syncable, so no data is lost when credentials
  are unavailable.
- **Checkpoints every 50 iterations** — 21 per run, so any point in training can be re-evaluated.
- **`params/{env,agent}.yaml` dumped per run** — the ground truth of what config produced a result.
- **TensorBoard events** alongside W&B.
- **Videos organised per run** (`run_results/runN/`) with a fixed command sequence, so any two runs
  are directly comparable. Not committed — `.gitignore` excludes `*.mp4`; they are build artefacts
  regenerable from a checkpoint.

---

## Part 3 — Verification methodology

A **verification ladder** was built rather than jumping to full training, because each rung isolates
a different failure class:

1. sm_120 kernels actually execute — *`torch.cuda.is_available()` is not a GPU check; it returns
   `True` with no matching kernel image*
2. Isaac Lab GPU physics steps (bounded probe, not the infinite-loop tutorial)
3. **Stock** Isaac Lab trains — proves the framework independent of this project's code
4. All 8 Chitrak task IDs register
5. Tiny Chitrak run produces checkpoints

Rung 3 is the one that repeatedly paid off: when Chitrak training crashed, running the *stock* Go1
task through the *same* launcher proved the launcher was correct and the fault was Chitrak-specific —
which is what led to the USD-ordering root cause.

**Shared-GPU discipline.** `kratos` is shared; other users' jobs appeared and disappeared throughout.
Several failures were traced to VRAM exhaustion rather than code — including a root-owned vLLM
container holding 13.3 GB with **0% utilisation** (vLLM pre-allocates its KV cache and never releases
it, so waiting would not have helped). Every launch now checks `nvidia-smi` first.

Long runs are launched **detached** (`setsid nohup`). An interrupted foreground run leaves an
orphaned Isaac Sim process reparented to init, and the *next* launch then deadlocks against it with
no error message — this cost real debugging time before it was understood.

---

## Part 4 — Experiments

All runs: 4096 environments × 1000 iterations, ~7 min each on an uncontended GPU.

### Run 0 — baseline reproduction

**Question:** does the migrated stack reproduce the science, or did the port break something subtle?

**Why this had to come first.** The port crossed two major versions in *both* the simulator
(5.1.0 → 6.0.1) and the RL library (rsl-rl 3.0.1 → 5.0.1). rsl-rl's PPO implementation could differ
in ways that change results even with identical config values. Until that was ruled out, **no later
experiment would be interpretable** — any difference could be attributed to the port rather than to
the change under test.

**Setup:** the exact config from the T4 work — 4096 envs, 1000 iterations, yaw pinned, yaw weight
0.25.

**Result:** mean reward **48.75** against the T4's 49.6–53.1, and `error_vel_xy` **0.0212** versus
0.0391 — *better* velocity tracking. Falls 0.72%.

**Conclusion:** the port is sound. Config values carried over correctly and the PPO version change
did not alter the outcome. Everything after this can be trusted as a real comparison.

---

### The turning problem — what prompted the study

With the baseline validated, `drive_chitrak.py` was run against it to characterise what the policy
could actually do. Forward and strafe tracking were excellent. **Yaw was not:** a commanded
0.5 rad/s produced ~0.02 measured — roughly 4%, i.e. the command was simply ignored.

Reading the config explained it: `ranges.ang_vel_z = (0.0, 0.0)`. **Yaw was pinned to zero, so the
policy had never been rewarded for rotating.** It wasn't failing at turning; it had never been asked
to turn.

There was also a reason the yaw *reward weight* had been cut from 0.75 to 0.25 earlier in the
project. With a zero command, `exp(-err)` is **maximal for a robot that never rotates**, so the term
paid a statue full marks. Measured at the time:

```
track_ang_vel_z_exp   +0.3209   = 43% of its 0.75 ceiling
track_lin_vel_xy_exp  +0.0914   =  6% of its 1.5 ceiling
```

**78% of all reward came from the yaw term paying the robot for not moving**, while the actual task
contributed 6%. Cutting the weight was correct — *given a zero command*.

This gives a coupled pair of changes: enabling a non-zero yaw command **removes the exploit**, which
is what makes restoring the weight defensible. The two must move together, and a note to that effect
was left in the config: if `ang_vel_z` ever returns to `(0,0)`, the weight must return to 0.25 or the
idling exploit comes straight back.

---

### Run 1 — enable yaw commands · [`lz8s56pk`](https://wandb.ai/aaditya_b-iit-roorkee/chitrak-locomotion/runs/lz8s56pk)

**Question:** can the robot learn to turn at all, and does the idling exploit return?

**Change:** `ranges.ang_vel_z` `(0,0)` → **`(0.0, 0.2)`**, yaw weight 0.25 → **0.75** (Go2 stock).
Range kept **one-sided** for the same reason as the linear axes — a symmetric range halves the
average `|command|` and lets an oscillating policy score with zero net rotation.

**What to watch:** if `track_ang_vel_z_exp` saturated at 100% of ceiling immediately, the exploit was
back.

**Result:** mean reward 57.93, and the yaw term settled at **84% of ceiling — not pinned**.
`error_vel_yaw` 0.0947 showed genuine tracking. `error_vel_xy` held at 0.0205 and falls dropped to
0.50%: adding a second tracked axis cost nothing on the original task.

**Conclusion:** yaw learning works and the exploit did not return. But per-phase evaluation showed
the win was uneven — **arcs worked (0.259 achieved at 0.20 commanded), in-place turning did not
(0.097)**. That split is what drove everything after.

---

### Diagnosing *why* in-place turning lagged

Rather than tune blindly, I read Isaac Lab's command sampler. `UniformVelocityCommand` samples each
axis **independently**:

```python
vel_command_b[:, 0] = uniform(*ranges.lin_vel_x)   # 0.0 .. 0.5
vel_command_b[:, 1] = uniform(*ranges.lin_vel_y)   # 0.0 .. 0.3
vel_command_b[:, 2] = uniform(*ranges.ang_vel_z)   # 0.0 .. 0.2
```

A *stationary* turn requires vx≈0 **and** vy≈0 **and** wz>0 at the same time —
**P(vx<0.05) × P(vy<0.03) ≈ 1%** of samples. The policy was seeing rotation almost exclusively
*while translating*, so it learned **arcs, not pivots**. That is a data-distribution problem, not a
reward problem, and it suggested a concrete fix.

`rel_standing_envs` looks like the relevant knob but is not — it zeroes **all three** axes, producing
standing environments rather than turning ones. So a custom term was needed (Part 4b below).

---

### Run 2 — 5% turn-in-place sampling · [`fg7pvf4z`](https://wandb.ai/aaditya_b-iit-roorkee/chitrak-locomotion/runs/fg7pvf4z)

**Question:** does reserving pure-rotation samples fix in-place turning?

**Change:** `rel_turn_in_place_envs = 0.05` — a deliberately light touch, ~5× the incidental rate.
Yaw weight unchanged at 0.75, **so the run isolates one variable**.

**Result:** mean reward 57.49 — statistically unchanged. In-place wz 0.20 went 0.097 → **−0.009**,
and the arc phase regressed 0.259 → 0.099.

**Conclusion:** no measurable benefit. Two readings were possible — 5% is too small to matter, or
sampling is the wrong lever entirely. Distinguishing them required going much higher.

---

### Run 3 — 20% turn-in-place sampling · [`3ia50bvd`](https://wandb.ai/aaditya_b-iit-roorkee/chitrak-locomotion/runs/3ia50bvd)

**Question:** is 5% simply too small, or is sampling not the lever?

**Change:** `rel_turn_in_place_envs` 0.05 → **0.20**. A 20× increase over incidental. Everything else
identical.

**The risk being tested:** taking a fifth of experience away from translation could degrade the main
task. `error_vel_xy` was the metric to watch.

**Result:**
- **No forward-task cost at all** — `error_vel_xy` 0.0203 (flat), falls **0.17%** (best of any run),
  perfect 1000/1000 episode length.
- **No yaw benefit either** — `error_vel_yaw` got slightly *worse* (0.0947 → 0.1078), and in-place
  wz 0.20 was still 0.019.
- Uncommanded yaw **degraded**: the robot rotated ~0.08–0.18 rad/s during stop and strafe phases
  where zero was commanded.

**Conclusion — the important one.** Across 1% → 5% → 20% there is **no trend**. A 20× increase in
rotation experience produced nothing. That rules out data distribution as the bottleneck and points
at the reward: the yaw term was already sitting at ~80% of its ceiling, so **there was almost no
gradient left to sharpen**. Feeding more data to a task the reward barely pays for cannot help. This
is the same structural point as `track_lin_vel_xy_exp` at 97%-of-ceiling — **near saturation, more
experience does nothing; only reweighting does.**

---

### Run 4 — raise the yaw weight · [`5ptok4ht`](https://wandb.ai/aaditya_b-iit-roorkee/chitrak-locomotion/runs/5ptok4ht)

**Question:** if the reward is the bottleneck, does paying rotation competitively fix it?

**Change:** yaw weight 0.75 → **2.0**, near parity with `track_lin_vel_xy_exp` (2.5). Sampling
returned to **5%** so the weight is the only variable versus run 2.

**Result:** `error_vel_yaw` **0.0890** — the best of every run, and the first change to move it in
the right direction. The yaw term rose to 1.693 (85% of its new ceiling). Forward tracking paid a
small price: `error_vel_xy` 0.0203 → 0.0246 (~21% worse), still far better than the T4's 0.0391.

**But the per-phase data told a different story than the aggregate.** In-place wz 0.20 reached only
0.041 — ~20% of commanded. What actually improved was **uncommanded** yaw: stop-phase drift fell from
0.081/0.107 to 0.015/0.060.

**Conclusion:** the aggregate metric improved because the policy **stopped rotating when it
shouldn't**, not because it learned to rotate when it should. Those are different capabilities, and
`error_vel_yaw` cannot distinguish them. Without the per-phase harness this run would have been
recorded as a success.

---

### What the four runs establish

**Neither lever fixes in-place turning** — not a 20× change in sampling, not a ~3× change in reward
weight. The consistent pattern across all four:

```
fast arc (vx 0.50)  0.261   >   arc (vx 0.30)  0.088   >   in place  0.041
```

**Yaw tracking scales with how fast the robot is already moving.** That is the signature of a
*mechanical* limitation rather than a tuning one: turning in place needs a genuinely different foot
pattern — pivoting about the body centre — whereas turning while translating is a small perturbation
of the walking gait the policy already has. With duty factor **91–95%** (feet almost never airborne),
**you cannot pivot without lifting feet.**

So the turning problem is most likely **downstream of the pre-existing gait problem**, not a separate
issue — which reframes the next step from "tune yaw" to "fix the shuffle", and is a more useful
result than either lever succeeding would have been.

---

### A custom command term — `TurnInPlaceVelocityCommand`

Diagnosing *why* in-place turning was weak required reading Isaac Lab's sampler. Stock
`UniformVelocityCommand` samples each axis **independently**:

```python
vel_command_b[:, 0] = uniform(*ranges.lin_vel_x)   # 0.0 .. 0.5
vel_command_b[:, 1] = uniform(*ranges.lin_vel_y)   # 0.0 .. 0.3
vel_command_b[:, 2] = uniform(*ranges.ang_vel_z)   # 0.0 .. 0.2
```

so a *stationary* turn needs vx≈0 **and** vy≈0 **and** wz>0 simultaneously —
**P(vx<0.05) × P(vy<0.03) ≈ 1%** of samples. The policy therefore learns **arcs, not pivots**.

`TurnInPlaceVelocityCommand` (`mdp/commands.py`) reserves a configurable fraction of environments for
pure rotation: linear axes forced to zero, yaw drawn from its **own** range bounded away from zero
(reusing `ranges.ang_vel_z` would let a "turning" env sample wz≈0, which is a standing env teaching
nothing), and `is_standing_env` forced `False` (or `_update_command` zeroes the yaw just set).

`rel_standing_envs` cannot substitute — it zeroes **all three** axes.

Verified on 2048 live environments: **24.7%** turn-in-place at a 25% setting, wz range 0.100–0.200.

### Consolidated per-phase results

Commanded vs achieved yaw across all four runs, measured with `drive_chitrak.py`:

| Phase | 1% / 0.75 | 5% / 0.75 | 20% / 0.75 | 5% / 2.0 |
|---|---|---|---|---|
| turn in place, wz 0.10 | −0.016 | −0.012 | 0.044 | 0.003 |
| turn in place, wz 0.20 | 0.097 | −0.009 | 0.019 | 0.041 |
| arc, vx 0.30 + wz 0.20 | 0.259 | 0.099 | 0.000 | 0.088 |
| fast arc, vx 0.50 + wz 0.20 | 0.063 | 0.186 | 0.121 | **0.261** |

**Neither lever fixed in-place turning.**

- **Sampling (1% → 5% → 20%) shows no trend.** A 20× increase in rotation experience changed nothing
  measurable. Notably it also cost nothing: `error_vel_xy` held at 0.0203 and falls dropped to 0.17%,
  so removing a fifth of translation experience did not damage the main task.
- **Weight (0.75 → 2.0) improved the aggregate** — `error_vel_yaw` 0.0890, best of all runs — but
  in-place turning is still ~20% of commanded. What actually improved was *uncommanded* yaw: stop-
  phase drift fell from 0.081/0.107 to 0.015/0.060. **Not rotating when you shouldn't and rotating
  when you should are different things**, and the aggregate metric cannot tell them apart. This is
  exactly why the per-phase harness was worth building.

**Working hypothesis.** Yaw tracking improves monotonically with how fast the robot is already
moving:

```
fast arc (vx 0.50)  0.261   >   arc (vx 0.30)  0.088   >   in place  0.041
```

This suggests it is **not a reward-tuning problem**. Turning in place requires a genuinely different
foot pattern — pivoting about the body centre — whereas turning while translating is a small
perturbation of the existing walking gait. With duty factor **91–95%** (feet almost never airborne),
**you cannot pivot without lifting feet.** If that holds, fixing the shuffling gait is a
*prerequisite* for in-place turning rather than a separate task — which connects this study to the
pre-existing gait-quality problem.

---

## Part 5 — Documentation produced

| File | Lines | Contents |
|---|---|---|
| `README.md` | 416 | Stack, install, verification ladder, training, video recipe, every gotcha with its source-level explanation |
| `EXPERIMENTS.md` | 325 | Every config value and **why** — robot, actuators, physics, commands, rewards, stochasticity, PPO |
| `CLAUDE.md` | 136 | Session handoff — enough to resume cold |
| `WORK_LOG.md` | this | Record of work done |

The repository was also made **standalone**: the eight Isaac Sim 5.1.0-era files that cannot run on
this hardware were removed (recoverable from `main` via `git show 21bd5a5:<file>`), and every
instruction was checked to ensure no doc points at a file that no longer exists.

---

## Part 6 — Open problems

**Gait quality (pre-existing).** `track_lin_vel_xy_exp` sits at ~97% of its ceiling, so **a limping
shuffle and a clean trot score identically**. Duty factor is 91–95% per leg (a trot is ~50%) with
1.2–2.0 cm of foot lift. `feet_air_time` reads ~0.0003 — inert. Next levers: a real foot-clearance
term, re-add `hip_roll_deviation ≈ −0.5`, restore environment stochasticity, or add an explicit gait
clock.

**In-place turning** — see Part 4. Likely blocked on the gait problem.

**Environment stochasticity is entirely off** — observation noise, spawn randomisation, and all four
domain-randomization event terms. Two different reasons are tangled: some were disabled deliberately
while debugging, others only to work around **a T4 deadlock that does not exist on this hardware**.
All must be restored before sim-to-real; DR is what makes a policy survive hardware.

**Not yet verified on this stack:** the stand task, `verify_usd.py` mass checks, the MuJoCo replay
path under numpy 2.x, and the rough/flat task variants.

---

## Analysis discipline

Rules established by getting them wrong first:

- **Compare reward terms at matched fall rates, not matched iteration.** `dof_acc_l2` looked 60× too
  heavy at iteration 50 but is 0.87–2.55× the reference at matched fall rates — the spike was fall
  impacts, not commanded motion. Acting on the naive reading would have made things strictly worse.
- **Do not act on single-run readings.** The per-phase velocities above are instantaneous end-of-
  phase samples; the `arc` column ranges 0.000–0.259 across four runs of near-identical configs.
- **A rising mean reward may be pure bookkeeping** when a weight changed.
- **Verify the tool before trusting the measurement** — the infinite-loop tutorial, the
  `torch.cuda.is_available()` false positive, and the silently-non-tracking camera each produced a
  confident wrong conclusion before being caught.
