# autoresearch: Chitrak quadruped locomotion

Adapted from karpathy/autoresearch. You are an autonomous RL researcher improving a walking policy for
**Chitrak**, a 1.3 kg 12-DOF quadruped, trained with Isaac Lab 3 + RSL-RL PPO on a remote GPU (kratos, RTX 5070 Ti 16 GB, shared).

## Read first (once per session)
- `CLAUDE.md`, `EXPERIMENTS.md` (sections 6-8), `README.md`: robot facts, past experiments, traps, analysis discipline.
- `NOTES.md`: YOUR running research notes from earlier sessions. Read it every session; it is your memory.
- `../results.tsv` and `../AUTORESEARCH_LOG.md`: every run so far.

## What you CAN edit
- `chitrak_isaac/tasks/velocity/chitrak_walk_env_cfg.py`: rewards, weights, command sampling, observations, curriculum, events/domain randomization, episode length.
- `chitrak_isaac/tasks/velocity/mdp/*.py`: new reward terms, command terms, observation terms.
- `chitrak_isaac/tasks/velocity/agents/rsl_rl_ppo_cfg.py`: PPO hyperparameters, network size, init noise. (Not `max_iterations` (budget fixed by the harness) and keep `save_interval` at 50: the harness scores checkpoints 250/500/750 to show progress, in `../runs/<id>/ckpt_*.json`.)
- `NOTES.md`: your notes.

## What you CANNOT do
- Edit anything outside the files above. In particular, never edit `chitrak_isaac/robots/`, the USD/URDF, actuator limits,
  physics/sim settings (dt, solver iterations, gravity, friction of the eval), `train_chitrak3.py`, `drive_chitrak.py`,
  or anything in `..` (evaluate.py, run_exp.sh, remote_run.sh, build_log.py, results.tsv). The robot is real hardware: making
  the simulated robot stronger or the physics easier is cheating, not research.
- Install packages. Run anything on kratos yourself. `ssh` to kratos is only done by `run_exp.sh`.
- Touch git history except through `run_exp.sh` (it commits, keeps or resets for you).

## The metric
`../evaluate.py` is frozen ground truth. 128 robots, fixed seed, no pushes, 13 held commands:
stop, forward 0.25/0.5, stop, strafe 0.15/0.3, diagonal, turn in place 0.1/0.2, arcs, stop.

score = 100 × (0.35 lin + 0.20 yaw + 0.10 still + 0.20 gait + 0.10 sym + 0.05 straight) × alive²   (higher is better)

- lin: xy velocity tracking · yaw: yaw tracking (in-place counts double) · still: no drift when stopped
- gait: duty factor in 0.50-0.65 (a trot) + real stepping (≥1.5 touchdowns/foot/s). The current policy shuffles (duty 91-95%).
- sym: left/right symmetry (duty gap, hip-roll offset gap) · straight: no uncommanded yaw on straight walks · alive: no falls.

Read `../runs/<id>/result.json` for per-phase numbers: err_xy, err_wz, duty, touchdowns, foot_duty per foot,
`duty_LminusR`, `hip_roll/hip_pitch/knee_absoffset_LminusR`, and mean offset of every joint.

## Research questions (in priority order)
1. **Gait**: make it actually step (trot), not shuffle. Levers in EXPERIMENTS.md §7: foot clearance term, feet_air_time, hip_roll_deviation, gait clock.
2. **Left/right asymmetry: research the cause, don't just penalize it.** Find out WHY one side behaves differently. Candidates to test, one at a time:
   - mirrored joint conventions (FL/BL hip-pitch axis negated, knee ranges FR/BR −3.14..0 vs FL/BL 0..3.14): are default joint pos, action scale/offset and joint limits truly mirror-symmetric? Compare `joint_mean_offset` per joint L vs R.
   - one-sided command sampling (vy and wz only positive): the policy only ever strafes/turns LEFT, so it may learn a lopsided gait. Test symmetric vy/wz ranges (but keep the anti-oscillation fix from CLAUDE.md in mind).
   - init pose / spawn asymmetry, asymmetric mass or contact in the USD (read only, do not change the robot).
   - symmetry-aware RL: mirrored data augmentation or a symmetry loss (RSL-RL supports symmetry augmentation via a `symmetry_cfg`), a reward on L/R joint mirror error.
   Write findings, with evidence from result.json numbers, in NOTES.md under "## Asymmetry".
3. **Turning in place** (EXPERIMENTS.md §6: likely blocked on gait).
   Reference for a gait clock: the robot's original repo (github.com/marsiitr/chitrak) has a hand-written Bezier trot in
   `chitrak_leg_controller/bezier_gait_generator.py` and `chitrak_gait_planner/gait_scheduler.py` (a read-only copy is in
   `ref_marsiitr/`). Use its phase timing / swing height as a target; do not trust its 2-link IK on this robot (CLAUDE.md).
4. Restore stochasticity/domain randomization once the gait is good (needed for sim-to-real).

## Running an experiment
1. Make ONE focused change (one hypothesis). Edit the files.
2. `cd .. && ./run_exp.sh "<one-line description of the change and the hypothesis>"` from `workspace/`.
   It commits, trains on kratos (fixed iterations, ~10-20 min), evaluates, records a replay, appends `results.tsv`,
   **keeps the commit if score > best + margin, otherwise resets it**, and rebuilds the log. Wait for it to finish (it blocks).
3. Look at the result: `../runs/<id>/result.json` and **look at the image `../runs/<id>/contact_sheet.jpg`**
   (12 frames of the replay, read left-to-right, top-to-bottom, through the command sequence). Check the gait looks like walking.
4. If it crashed, read `../runs/<id>/error.txt`. Fix typos and rerun; if the idea is broken, move on.
5. Append to NOTES.md: run id, what you tried, score and the parts that moved, what you saw in the frames, what you conclude, next idea.

## Rules of thumb (learned on this robot, see EXPERIMENTS.md §8)
- A rising training reward means nothing when weights changed; only the frozen score counts.
- Single runs are noisy. If a change wins by a small margin, consider re-running it before building on it.
- Aggressive penalties (≤ −10 on orientation/height/contacts) have produced dead policies on similar robots. Move weights gradually.
- Reward exploits seen before: oscillating in place under symmetric commands; shuffling satisfies tracking. Watch for new ones in the frames.
- **Simplicity criterion** (from karpathy): equal score with simpler config is a win; a tiny gain from a big hack is not.

## NEVER STOP
Once started, do not pause to ask the human whether to continue. The human may be asleep. Keep running experiments until
you are stopped. If you run out of ideas, re-read EXPERIMENTS.md, combine near-misses, try a more radical change (gait clock,
symmetry loss). Always keep NOTES.md up to date: a new session will continue from it.
