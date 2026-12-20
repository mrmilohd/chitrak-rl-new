# Chitrak walk task — configuration and experiment log

Every setting in `chitrak_walk_env_cfg.py` / `agents/rsl_rl_ppo_cfg.py`, what it is, and **why it
is that value**. Nothing here is a default that was never questioned — each row was either measured
or inherited from Go2 and then deliberately kept.

Robot: 1.3045 kg, 12 DOF, motors 2.5 N·m / **8 rad/s**. Policy at 50 Hz
(`decimation 4`, `sim.dt 0.005`), episodes 20 s, 4096 envs, 1000 iterations.

---

## 1. The three findings the whole config rests on

**1. The original blocker was geometry, not actuation.** Years of "Chitrak cannot stand" traced to a
**65 mm spawn penetration** — the Go2-inherited init pose buried the calf links below the floor, and
PhysX's depenetration impulse launched the robot on frame 1 of *every* reset. Adding foot mass
appeared to help only because heavier feet resist the impulse, which is what produced the earlier
"torque ceiling" misdiagnosis.

**2. Torque is not the constraint.** Standing uses ~9% of 2.5 N·m; a 2× dynamic trot peak uses ~50%.
The binding limit is the **8 rad/s joint velocity cap**, and only during swing.

**3. Reward exploits dominate this task.** Three separate terms were measured paying the policy for
doing nothing. Every command range and kernel width below exists to close one of them.

---

## 2. Robot configuration — `robots/chitrak.py`

| Setting | Value | Why |
|---|---|---|
| `pos` | `(0, 0, 0.242081)` | **The fix for finding #1.** Derived from real FK (thigh 0.13, calf 0.15), not guessed. Places feet exactly on the floor plane. |
| `hip_pitch` | `±0.722868` | Same derivation. Sign is **mirrored left/right**, not front/back like Go2 — Chitrak's joints are one-sided (`fl_hip_pitch` range is `[-3.14, 0]`). |
| `knee` | `∓1.586182` | **`knee = 0` is NOT a straight leg** on this URDF — leg reach is only ~0.05 m there. Never infer a pose from joint numbers. |
| `hip_roll` | `0.0` | Was `±0.1`. `JointPositionAction` uses `use_default_offset`, so the zero-action policy *is* this pose — it should be the validated stance. |

### Actuator model and gains

| Setting | Value | Why |
|---|---|---|
| actuator class | **`IdealPDActuatorCfg`** | **Not `DCMotorCfg`.** Chitrak's real controller (the Gazebo `joint-position-controller-system` plugin) is a flat-clamped PID with **no velocity-dependent torque derating** — that is exactly `IdealPDActuator`'s model, `tau = clip(Kp·err + Kd·err_vel, ±effort_limit)`. `DCMotor`'s linear derate-to-zero-at-`velocity_limit` curve would be the wrong physics. |
| `stiffness` (Kp) | **3.0** | **Not** Chitrak's real Gazebo gain — see below. |
| `damping` (Kd) | **0.2** | Same. |
| `effort_limit` | **2.5 N·m** | Real motor spec. Standing uses ~9% of it. |
| `velocity_limit` | **8 rad/s** | Real motor spec. **This is the binding constraint**, not torque (finding #2). |
| `friction` | 0.0 | |

**Why Kp=3.0 / Kd=0.2 and not the robot's own gains — this is a measured decision, not a guess.**

Chitrak's *real* Gazebo gains (`p_gain=1.0`, `d_gain=0.01`) were tried first. They fixed the
saturation-headroom problem but left velocity tracking **flat and un-learning**: `error_vel_xy`
stuck at ~1.5 m/s from iteration 100 through 1600 of 4096, never improving.

Root cause: `p_gain=1` was validated for **smooth IK / Bézier trajectory tracking** — small, slow
target changes — and never for absorbing a neural network's raw per-step position targets. That is a
different task on the same hardware.

Kp=3.0 / Kd=0.2 comes from **Solo12** (`soloRL/Environment.hpp`), chosen because it was validated in
the *same paradigm* — an RL policy emitting direct PD position targets — on a robot of similar torque
budget. The reference was picked for matching **control paradigm**, not matching robot.

### Physics / articulation properties

| Setting | Value | Note |
|---|---|---|
| `enabled_self_collisions` | `False` | Inherited from Go2. **Flagged as questionable for Chitrak** — short legs can fold through the torso. Revisit before hardware. |
| `solver_position_iteration_count` | 4 | Go2 stock |
| `solver_velocity_iteration_count` | 0 | Go2 stock |
| `max_depenetration_velocity` | 1.0 | Directly relevant to finding #1 — this caps the impulse that was launching the robot on reset. |
| `linear_damping` / `angular_damping` | 0.0 / 0.0 | |
| `max_linear_velocity` / `max_angular_velocity` | 1000 / 1000 | effectively unbounded |
| `retain_accelerations` | `False` | |

USD asset: `description/usd/chitrak.usd` (override with `$CHITRAK_USD`). Converted from
`chitrak_full.urdf` — the **real SolidWorks export**, not the simplified-collision variant. Expect
total mass **1.3045 kg**, torso 0.531 kg, each calf/foot ~0.049 kg.

> **Analytic 2-link IK does not work on this robot** — off by 0.28 rad (16°) at the knee, because the
> leg isn't a clean 2-link chain from the hip. A scripted-gait probe built on it produced
> `vx = −0.014 m/s` with saturated torque, which looked exactly like a physics blocker and was purely
> an IK bug. Solve against real FK against the MuJoCo mesh model.

---

## 3. Command sampling

| Setting | Value | Why |
|---|---|---|
| `lin_vel_x` | `(0.0, 0.5)` | **One-sided, not ±.** `track_lin_vel_xy_exp` is evaluated *instantaneously*, so with a symmetric range a robot that merely oscillates about zero collects ~50% of the reward ceiling with **zero net displacement** — a measured exploit, not a hypothetical. |
| `lin_vel_y` | `(0.0, 0.3)` | Same reasoning. A `±0.5` range means average `\|command\|` is only 0.25. |
| `ang_vel_z` | `(0.0, 0.2)` | **Changed 2026-08-03 from `(0,0)`.** Yaw was pinned, so the policy was never rewarded for turning and *could not*: a commanded 0.5 rad/s produced ~0.02 measured. |
| `heading_command` | `False` | `True` (Go2 stock) **silently overwrites `ang_vel_z`** with an internal heading controller driven by `ranges.heading`, making `ranges.ang_vel_z` a no-op. |
| `rel_standing_envs` | `0.02` | Go2 stock. |
| `rel_turn_in_place_envs` | `0.05` | **New term — see §6.** |
| `turn_in_place_ang_vel_z` | `(0.10, 0.20)` | Bounded **away from zero** on purpose: drawing from `ranges.ang_vel_z` would let a "turning" env sample wz≈0, which is a standing env and teaches nothing. |

---

## 4. Rewards

### Positive terms

| Term | Weight | std | Why |
|---|---|---|---|
| `track_lin_vel_xy_exp` | **2.5** | 0.15 | Raised from 1.5. Must dominate, see the 78%-idle measurement below. `std` tightened 0.5 → 0.15 so a slow rock stops scoring. |
| `track_ang_vel_z_exp` | **2.0** | 0.25 | Was 0.75, before that 0.25. **Full history in §6** — this is the most-moved knob. |
| `feet_air_time` | 0.25 | — | Currently **inert (~0.0003)**. See §7. |

**Why `track_ang_vel_z_exp` was originally cut to 0.25.** Measured at iteration 245 of a run where
the policy simply idled:

```
track_ang_vel_z_exp   +0.3209   = 43% of its 0.75 ceiling
track_lin_vel_xy_exp  +0.0914   =  6% of its 1.5 ceiling
all penalties         -0.05     = 12% of positives
```

**78% of all reward came from the yaw term paying the robot for NOT ROTATING** (with wz commanded to
0, `exp(-err)` is maximal when you don't move), while the actual task contributed 6%. Penalties were
*not* the problem — a robot that does nothing incurs nothing.

### Penalties

| Term | Weight | Note |
|---|---|---|
| `lin_vel_z_l2` | −2.0 | |
| `ang_vel_xy_l2` | −0.05 | |
| `dof_torques_l2` | −2.0e-4 | |
| `dof_acc_l2` | −2.5e-7 | Looked 60× too heavy at iteration 50, but is 0.87–2.55× Go2's **at matched fall rates** — the spike was fall impacts, not commanded motion. Acting on the naive read would have made things strictly worse. |
| `action_rate_l2` | −0.01 | Relaxed from −0.05. |
| `flat_orientation_l2` | −2.5 | Relaxed from −10.0. |

> Chitrak is **under**-penalised, not over-penalised: total penalties are ~2.7% of positives versus
> Go2's 16.3%.

### Reward arithmetic

`Episode_Reward/<term> = episodic_sum / episode_length_s`, and each term is `func × weight × dt`.
**For any bounded-[0,1] kernel, max `Episode_Reward` equals its weight.** This matters when comparing
runs — raising a weight raises the ceiling, so mean reward jumps mechanically without any behaviour
change.

---

## 4b. Environment stochasticity — currently ALL OFF

This is the single biggest known gap between the current setup and anything deployable.

| Setting | Value | Why it is off |
|---|---|---|
| `observations.policy.enable_corruption` | **`False`** | Isaac Lab's default noise is scaled for Go2: `base_lin_vel ±0.1 m/s`, `base_ang_vel ±0.2 rad/s`, `joint_vel ±1.5 rad/s` (19% of Chitrak's 8 rad/s limit). While standing still the true base velocity is ~0, so that input was **pure noise**. The validated PID reads exact state; giving the policy the same clean feedback removed a variable rather than adding one. |
| `events.reset_base` `pose_range` | `x/y/yaw = (0,0)` | Deterministic spawn. With all DR already off, this jitter was the last source of per-episode variability. `reset_robot_joints` is `(1.0, 1.0)` — the exact default pose. |
| `events.physics_material` | `None` | Originally disabled for a **T4 GPU-tensor deadlock that does not occur on this hardware** (see SETUP.md §1). |
| `events.add_base_mass` | `None` | Same. |
| `events.base_external_force_torque` | `None` | Same. |
| `events.push_robot` | `None` | Same. |

**Two separate reasons are tangled here, and they should not be:**

1. `enable_corruption` and the spawn jitter were turned off **deliberately**, as a debugging measure —
   remove variability while chasing the stand failure.
2. The four `events.*` terms were turned off to work around a **Tesla T4 deadlock** where GPU tensor
   ops ran before the first sim step initialised buffers. **That deadlock does not exist on kratos** —
   Vulkan initialises correctly here. They are off purely by inheritance.

**Every one of these must be restored before sim-to-real.** Domain randomization is what makes a
policy survive hardware, and a policy trained on exact state with a deterministic spawn has never
been asked to be robust. This also matters for the gait problem in §7 — an asymmetric solution is
*free* when the environment never perturbs it, which is consistent with the observed hip-roll flare.

The rough task keeps `add_base_mass` with `mass_distribution_params = (-1.0, 3.0)` on `base_link`.

---

## 5. PPO / action scale

| Setting | Value | Why |
|---|---|---|
| `action_scale` | **0.25** | Go2 stock. The stand task uses 0.125; walking needs the joint authority. |
| `init_std` | **1.0** | Go2 stock. |
| `entropy_coef` | **0.01** | Go2 stock. |
| hidden dims | 128×3 (flat) | |
| `num_steps_per_env` | 24 | |

**The rule that generalises:** what matters is `init_noise_std × action_scale` = per-joint dither.
**Sustained dither above ~±0.07 rad breaks the gait**, whichever knob gets it there. Measured sweep
at `action_scale = 0.125`:

| `init_std` / `entropy_coef` | Result |
|---|---|
| 0.2 / 0.002 | too little — rocks in place, zero net displacement |
| **0.4 / 0.005** | **works** — `error_vel_xy` 0.0391, mean reward 49.95 |
| 0.4 / **0.01** | **normal alternating gait** — std held at 0.22 instead of collapsing to 0.11 |
| 0.4 / 0.02 | std *inflates* 0.40 → 0.78 → feet drag, `error_vel_xy` 0.0805 |
| 0.5 / 0.6 / 0.8 | all drag their feet, 7–10× worse on `error_vel_xy` |

`entropy_coef` is the right knob because it does **not** touch dither amplitude — it only resists the
decay of the std, which is what was killing exploration mid-training.

---

## 6. The yaw experiments (2026-08-03 → 04)

Goal: make the robot turn. Two levers, swept independently. All runs 4096 envs × 1000 iterations,
~7 min each on an idle GPU.

| Run | turn-in-place sampling | yaw weight | mean reward | `error_vel_xy` | `error_vel_yaw` | falls |
|---|---|---|---|---|---|---|
| baseline (T4 parity) | — (yaw pinned) | 0.25 | 48.75 | 0.0212 | — | 0.72% |
| [`lz8s56pk`](https://wandb.ai/aaditya_b-iit-roorkee/chitrak-locomotion/runs/lz8s56pk) | ~1% (incidental) | 0.75 | 57.93 | 0.0205 | 0.0947 | 0.50% |
| [`fg7pvf4z`](https://wandb.ai/aaditya_b-iit-roorkee/chitrak-locomotion/runs/fg7pvf4z) | 5% | 0.75 | 57.49 | — | — | — |
| [`3ia50bvd`](https://wandb.ai/aaditya_b-iit-roorkee/chitrak-locomotion/runs/3ia50bvd) | **20%** | 0.75 | 57.82 | 0.0203 | 0.1078 | **0.17%** |
| [`5ptok4ht`](https://wandb.ai/aaditya_b-iit-roorkee/chitrak-locomotion/runs/5ptok4ht) | 5% | **2.0** | 77.98 | 0.0246 | **0.0890** | 0.32% |

> Mean reward is **not comparable across weight changes** — the ceiling moves with the weight.
> The honest comparators are `error_vel_xy`, `error_vel_yaw` and fall rate.

### 6a. The new term: `TurnInPlaceVelocityCommand`

`chitrak_isaac/tasks/velocity/mdp/commands.py`

Isaac Lab's stock `UniformVelocityCommand` samples each axis **independently**:

```python
vel_command_b[:, 0] = uniform(*ranges.lin_vel_x)   # 0.0 .. 0.5
vel_command_b[:, 1] = uniform(*ranges.lin_vel_y)   # 0.0 .. 0.3
vel_command_b[:, 2] = uniform(*ranges.ang_vel_z)   # 0.0 .. 0.2
```

so a *stationary* turn (vx≈0 **and** vy≈0 **and** wz>0) requires both linear axes to land near zero
by chance: **P(vx<0.05) × P(vy<0.03) ≈ 1%** of resamples. The policy therefore sees rotation almost
exclusively while translating, and learns **arcs, not pivots**.

The term reserves a configurable fraction of envs for pure rotation: linear axes forced to zero, yaw
drawn from its own non-zero range, and `is_standing_env` forced `False` (or `_update_command` would
zero the yaw we just set).

**`rel_standing_envs` cannot do this** — standing envs get *all three* axes zeroed, which is the
opposite of what's wanted.

### 6b. Result: neither lever fixed in-place turning

Commanded vs achieved yaw, from `drive_chitrak.py` (videos in `run_results/run2..run5/`):

| Phase | 1% / 0.75 | 5% / 0.75 | 20% / 0.75 | 5% / **2.0** |
|---|---|---|---|---|
| turn in place, wz 0.10 | −0.016 | −0.012 | 0.044 | 0.003 |
| turn in place, wz 0.20 | 0.097 | −0.009 | 0.019 | 0.041 |
| arc, vx 0.30 + wz 0.20 | 0.259 | 0.099 | 0.000 | 0.088 |
| fast arc, vx 0.50 + wz 0.20 | 0.063 | 0.186 | 0.121 | **0.261** |

- **Sampling (1% → 5% → 20%) shows no trend.** A 20× increase in rotation experience changed nothing.
- **Weight (0.75 → 2.0) improved the aggregate** (`error_vel_yaw` best at 0.0890) but in-place is
  still only ~20% of commanded. What actually improved was *uncommanded* yaw — the policy stopped
  rotating when it shouldn't (stop-phase drift 0.081/0.107 → 0.015/0.060). **Not rotating on command
  and not drifting are different things, and the aggregate metric cannot distinguish them.**
- Linear tracking held throughout (0.475–0.504 forward, 0.289 strafe), so neither lever damaged the
  main task. Yaw weight 2.0 cost ~21% on `error_vel_xy` (0.0203 → 0.0246) — still far better than the
  T4 baseline's 0.0391.

### 6c. Working hypothesis

Yaw tracking improves monotonically with **how fast the robot is already moving**:

```
fast arc (vx 0.50)  0.261   >   arc (vx 0.30)  0.088   >   in place  0.041
```

This suggests it is **not a reward-tuning problem**. Turning in place needs a genuinely different
foot pattern — pivoting about the body centre — whereas turning while translating is a small
perturbation of the walking gait the policy already has. With duty factor **91–95%** (§7), the feet
are almost never airborne, and **you cannot pivot without lifting feet.**

If that holds, fixing the shuffle is a *prerequisite* for in-place turning, not a separate task.

---

## 7. The open problem: gait quality

`track_lin_vel_xy_exp` sits at **~97% of its ceiling**, so there is almost nothing left to gain on
the task as specified — **a limping shuffle and a clean trot score identically.** Measured duty
factors are **91–95% per leg** (a trot is ~50%) with 1.2–2.0 cm of foot lift: it walks by shuffling.
`feet_air_time` reads ~0.0003, i.e. inert.

Next levers, in order:

1. A real **foot-clearance term**, or raise `feet_air_time` — the only way to make swing phase pay.
2. Re-add `hip_roll_deviation ≈ −0.5`. It took the stand task's L/R asymmetry from 8° to 0.3°.
3. Restore environment stochasticity (obs noise, `reset_base` yaw). **Required regardless before
   hardware.**
4. Explicit gait structure (phase clock + contact schedule) if 1–3 fall short.

Also still disabled: the three domain-randomization event terms (`physics_material`,
`add_base_mass`, `apply_external_force_torque`), turned off for a T4 deadlock that **does not occur
on this hardware**. They should be re-enabled and re-verified before any sim-to-real.

---

## 8. Analysis discipline

Rules that were learned expensively and are easy to violate:

- **Compare reward terms at matched fall rates, not matched iteration.** Fall impacts dominate early
  penalty readings (see `dof_acc_l2` above).
- **Don't act on single-run readings.** The instantaneous end-of-phase velocities in §6b — especially
  uncommanded yaw — swing substantially run to run. The `arc` column ranges 0.000–0.259 across four
  runs of near-identical configs.
- **A rising mean reward may be pure bookkeeping** when a weight changed.
- W&B reports `state: crashed` on cleanly-finished runs — Isaac Sim's teardown kills the session
  before the handshake. **The logged data is intact.**

---

## 9. Where things are

```
config      chitrak_isaac/tasks/velocity/chitrak_walk_env_cfg.py
            chitrak_isaac/tasks/velocity/agents/rsl_rl_ppo_cfg.py
            chitrak_isaac/tasks/velocity/mdp/commands.py     <- new turn-in-place term
robot       chitrak_isaac/robots/chitrak.py
train       train_chitrak3.py          eval/video  drive_chitrak.py
videos      run_results/run2..run5/full_sequence.mp4   (52 s, 13 commands, not committed)
W&B         aaditya_b-iit-roorkee / chitrak-locomotion
setup       SETUP.md (stack, install, gotchas) · CLAUDE.md (session handoff)
```
