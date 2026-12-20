"""FROZEN scorer for Chitrak autoresearch. The agent must NEVER edit this file.

    ./isaaclab.sh -p evaluate.py --checkpoint <model.pt> --out <result.json>

Runs the trained walk policy in N parallel envs through a fixed sequence of held
commands (no rendering, fixed seed, no pushes) and scores:
  lin   : xy velocity tracking on phases with a linear command      (0..1)
  yaw   : yaw-rate tracking on turn phases, in-place weighted 2x     (0..1)
  still : not drifting on stop phases                                (0..1)
  gait  : duty factor near a trot (0.5-0.65) on moving phases + foot swings (0..1)
  alive : fraction of env-phases with no fall                        (0..1)
  sym   : left/right symmetry (duty gap, hip-roll offset gap)        (0..1)
  straight: no uncommanded yaw on pure-linear phases                 (0..1)
v2 (2026-12-15): 27 commands over the full -0.5..0.5 box (both directions, backwards, fast turns); yaw = half rate error, half achieved heading.
score = 100 * (0.35 lin + 0.30 yaw + 0.10 still + 0.10 gait + 0.10 sym + 0.05 straight) * alive^2
"""
import argparse, json, math, os, sys
from pathlib import Path

REPO = Path(os.environ.get("CHITRAK_REPO", Path(__file__).resolve().parent))
ap = argparse.ArgumentParser()
ap.add_argument("--checkpoint", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--num_envs", type=int, default=128)
ap.add_argument("--phase_steps", type=int, default=150)   # 3 s at 50 Hz
ap.add_argument("--seed", type=int, default=12345)
args, _ = ap.parse_known_args()

sys.path.insert(0, str(REPO))
from isaaclab.app import AppLauncher
_app = AppLauncher(headless=True).app

import importlib.metadata as md
import gymnasium as gym
import torch
from rsl_rl.runners import OnPolicyRunner
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry, parse_env_cfg
import chitrak_isaac  # noqa

TASK = "Isaac-Velocity-Flat-Chitrak-Walk-v0"
# (vx, vy, wz, kind)
SCORER_VERSION = 2
# v2 (2026-12-15): full command box, both directions, -0.5..0.5 on every axis. (vx, vy, wz, kind)
PHASES = [
    (0.00, 0.00, 0.00, "stop"),
    (0.25, 0.00, 0.00, "lin"), (0.50, 0.00, 0.00, "lin"), (-0.25, 0.00, 0.00, "lin"), (-0.50, 0.00, 0.00, "lin"),
    (0.00, 0.00, 0.00, "stop"),
    (0.00, 0.25, 0.00, "lin"), (0.00, 0.50, 0.00, "lin"), (0.00, -0.25, 0.00, "lin"), (0.00, -0.50, 0.00, "lin"),
    (0.35, 0.35, 0.00, "lin"), (0.35, -0.35, 0.00, "lin"),
    (0.00, 0.00, 0.10, "turn_inplace"), (0.00, 0.00, -0.10, "turn_inplace"),
    (0.00, 0.00, 0.25, "turn_inplace"), (0.00, 0.00, -0.25, "turn_inplace"),
    (0.00, 0.00, 0.50, "turn_inplace"), (0.00, 0.00, -0.50, "turn_inplace"),
    (0.30, 0.00, 0.30, "arc"), (0.30, 0.00, -0.30, "arc"), (0.50, 0.00, 0.50, "arc"), (0.50, 0.00, -0.50, "arc"),
    (-0.30, 0.00, 0.30, "arc"), (-0.30, 0.00, -0.30, "arc"),
    (0.30, 0.20, 0.30, "arc"), (0.30, -0.20, -0.30, "arc"),
    (0.00, 0.00, 0.00, "stop"),
]
MIRROR = []   # v2: both directions are part of the main set

env_cfg = parse_env_cfg(TASK, device="cuda:0", num_envs=args.num_envs)
env_cfg.seed = args.seed
env_cfg.episode_length_s = (len(PHASES) + len(MIRROR)) * args.phase_steps / 50.0 + 10.0
env_cfg.commands.base_velocity.debug_vis = False
# Frozen eval conditions: no external pushes / interval events.
if hasattr(env_cfg.events, "push_robot"):
    env_cfg.events.push_robot = None
if hasattr(env_cfg.events, "base_external_force_torque"):
    env_cfg.events.base_external_force_torque = None

agent_cfg = load_cfg_from_registry(TASK, "rsl_rl_cfg_entry_point")
agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, md.version("rsl-rl-lib"))
env = RslRlVecEnvWrapper(gym.make(TASK, cfg=env_cfg))
runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device="cuda:0")

uw = env.unwrapped
term = uw.command_manager.get_term("base_velocity")
robot = uw.scene["robot"]
cs = uw.scene.sensors["contact_forces"]
foot_ids, foot_names = cs.find_bodies(".*_calf_link")
# left/right indices for the asymmetry diagnostics
L = [i for i, n in enumerate(foot_names) if n.startswith(("fl", "bl"))]
R = [i for i, n in enumerate(foot_names) if n.startswith(("fr", "br"))]
hr_ids, hr_names = robot.find_joints(".*_hip_roll_joint")
hp_ids, hp_names = robot.find_joints(".*_hip_pitch_joint")
kn_ids, kn_names = robot.find_joints(".*_knee_joint")
print("[eval] feet", foot_names, "hip_roll", hr_names, flush=True)
N = args.num_envs
def run_one(ckpt, out_path):
    global obs
    runner.load(ckpt)
    policy = runner.get_inference_policy(device="cuda:0")
    env.reset(); obs = env.get_observations()
    res = []
    with torch.inference_mode():
        for vx, vy, wz, kind in PHASES + MIRROR:
            cmd = torch.tensor([vx, vy, wz], device="cuda:0").repeat(N, 1)
            term.cfg.ranges.lin_vel_x = (vx, vx); term.cfg.ranges.lin_vel_y = (vy, vy)
            term.cfg.ranges.ang_vel_z = (wz, wz)
            fell = torch.zeros(N, dtype=torch.bool, device="cuda:0")
            exy, ewz, cnt = torch.zeros(N, device="cuda:0"), torch.zeros(N, device="cuda:0"), 0
            contact_steps = torch.zeros(N, len(foot_ids), device="cuda:0")
            touchdowns = torch.zeros(N, len(foot_ids), device="cuda:0")
            prev_c = None
            jsum = torch.zeros(N, robot.data.joint_pos.shape[1], device="cuda:0")
            gsum = torch.zeros(N, 3, device="cuda:0")
            yaw_int = torch.zeros(N, device="cuda:0"); wz_sq = torch.zeros(N, device="cuda:0")
            for t in range(args.phase_steps):
                term.vel_command_b[:] = cmd
                obs, _, dones, extras = env.step(policy(obs))
                to = extras.get("time_outs", torch.zeros_like(dones)).bool()
                fell |= dones.bool() & ~to
                if t >= args.phase_steps // 3:   # settle first third
                    v = robot.data.root_lin_vel_b; w = robot.data.root_ang_vel_b
                    exy += torch.sqrt((v[:, 0] - vx) ** 2 + (v[:, 1] - vy) ** 2)
                    ewz += (w[:, 2] - wz).abs()
                    c = (cs.data.net_forces_w[:, foot_ids, :].norm(dim=-1) > 0.5).float()
                    contact_steps += c
                    if prev_c is not None:
                        touchdowns += ((c > 0) & (prev_c == 0)).float()
                    prev_c = c
                    jsum += robot.data.joint_pos - robot.data.default_joint_pos
                    gsum += robot.data.projected_gravity_b
                    yaw_int += robot.data.root_ang_vel_b[:, 2] * 0.02; wz_sq += robot.data.root_ang_vel_b[:, 2] ** 2
                    cnt += 1
            alive = ~fell
            a = alive.float()
            denom = a.sum().clamp(min=1)
            m_exy = float((exy / cnt * a).sum() / denom); m_ewz = float((ewz / cnt * a).sum() / denom)
            duty = float(((contact_steps / cnt).mean(1) * a).sum() / denom)
            steps_per_s = float(((touchdowns.mean(1) / (cnt / 50.0)) * a).sum() / denom)
            foot_duty = ((contact_steps / cnt) * a[:, None]).sum(0) / denom          # per foot
            jm = ((jsum / cnt) * a[:, None]).sum(0) / denom                            # mean joint offset per joint
            # asymmetry diagnostics: L-R duty gap, L-R mean |offset| gap per joint group, lateral drift on straight walks
            duty_lr = float(foot_duty[L].mean() - foot_duty[R].mean())
            names = robot.data.joint_names
            def lr_gap(ids):
                l = [j for j in ids if names[j].startswith(("fl", "bl"))]; r = [j for j in ids if names[j].startswith(("fr", "br"))]
                return float(jm[l].abs().mean() - jm[r].abs().mean())
            v = robot.data.root_lin_vel_b
            res_extra = dict(foot_duty={foot_names[i]: round(float(foot_duty[i]), 3) for i in range(len(foot_ids))},
                             duty_LminusR=round(duty_lr, 4),
                             hip_roll_absoffset_LminusR=round(lr_gap(hr_ids), 4),
                             hip_pitch_absoffset_LminusR=round(lr_gap(hp_ids), 4),
                             knee_absoffset_LminusR=round(lr_gap(kn_ids), 4),
                             duty_FminusB=round(float(foot_duty[[i for i, n in enumerate(foot_names) if n.startswith(("fl", "fr"))]].mean()
                                                  - foot_duty[[i for i, n in enumerate(foot_names) if n.startswith(("bl", "br"))]].mean()), 4),
                         pitch_bias=round(float((((gsum / cnt)[:, 0]) * a).sum() / denom), 4),   # +: nose down/up per gravity in body x
                         roll_bias=round(float((((gsum / cnt)[:, 1]) * a).sum() / denom), 4),
                         joint_mean_offset={names[j]: round(float(jm[j]), 3) for j in range(len(names))})
            T = cnt * 0.02
            if abs(wz) > 0:
                hrel = ((yaw_int - wz * T).abs() / (abs(wz) * T))
                res_extra["heading_rel_err"] = round(float((hrel * a).sum() / denom), 4)      # 0 = turned exactly the commanded angle
            wmean = yaw_int / T
            res_extra["yaw_jitter"] = round(float((((wz_sq / cnt - wmean ** 2).clamp(min=0).sqrt()) * a).sum() / denom), 4)
            res.append(dict(vx=vx, vy=vy, wz=wz, kind=kind, err_xy=m_exy, err_wz=m_ewz, **res_extra,
                            duty=duty, touchdowns_per_foot_s=steps_per_s, alive=float(a.mean())))
            print(f"[eval] {kind:13s} cmd=({vx:.2f},{vy:.2f},{wz:.2f}) err_xy={m_exy:.3f} "
                  f"err_wz={m_ewz:.3f} duty={duty:.2f} td/s={steps_per_s:.2f} alive={a.mean():.3f} "
                  f"dutyL-R={duty_lr:+.3f} hiprollL-R={res_extra['hip_roll_absoffset_LminusR']:+.3f}", flush=True)

    all_res = res; res = [r for r in all_res if not r["kind"].startswith("mirror")]
    def k(e, s): return math.exp(-e / s)
    lin = [k(r["err_xy"], 0.10) for r in res if r["kind"] in ("lin", "arc")]
    yaw = [(0.5 * k(r["err_wz"], 0.08) + 0.5 * k(r.get("heading_rel_err", 1.0), 0.25)) * (2 if r["kind"] == "turn_inplace" else 1)
           for r in res if abs(r["wz"]) > 0]
    yaw_w = sum(2 if r["kind"] == "turn_inplace" else 1 for r in res if abs(r["wz"]) > 0)
    still = [k(r["err_xy"], 0.05) * k(r["err_wz"], 0.05) for r in res if r["kind"] == "stop"]
    moving = [r for r in res if r["kind"] != "stop"]
    def gait1(r):
        d = r["duty"]; dscore = 1.0 if 0.5 <= d <= 0.65 else max(0.0, 1 - min(abs(d - 0.5), abs(d - 0.65)) / 0.3)
        swing = min(1.0, r["touchdowns_per_foot_s"] / 1.5)   # >=1.5 steps/foot/s counts as real stepping
        return 0.6 * dscore + 0.4 * swing
    gait = [gait1(r) for r in moving]
    alive = sum(r["alive"] for r in res) / len(res)
    # symmetry: L/R duty gap and hip-roll gap on moving phases (rad), plus uncommanded yaw on pure-linear phases
    sym = [k(abs(r["duty_LminusR"]), 0.05) * k(abs(r["hip_roll_absoffset_LminusR"]), 0.05) for r in moving]
    straight = [k(r["err_wz"], 0.05) for r in res if r["kind"] == "lin"]
    parts = dict(lin=sum(lin) / len(lin), yaw=sum(yaw) / yaw_w, still=sum(still) / len(still),
                 gait=sum(gait) / len(gait), sym=sum(sym) / len(sym), straight=sum(straight) / len(straight), alive=alive)
    score = 100 * (0.35 * parts["lin"] + 0.30 * parts["yaw"] + 0.10 * parts["still"] + 0.10 * parts["gait"]
                   + 0.10 * parts["sym"] + 0.05 * parts["straight"]) * alive ** 2
    # ---- asymmetry diagnostics (NOT scored): held-out mirror commands vs their originals, and body-level biases
    def find(vx, vy, wz, rs):
        return next((r for r in rs if abs(r["vx"] - vx) < 1e-6 and abs(r["vy"] - vy) < 1e-6 and abs(r["wz"] - wz) < 1e-6), None)
    pairs = []
    for m in [r for r in res if (r["vy"] < 0 or r["wz"] < 0)]:
        o = find(m["vx"], -m["vy"], -m["wz"], res)
        if o: pairs.append(dict(cmd=(m["vx"], m["vy"], m["wz"]), err_xy_orig=o["err_xy"], err_xy_mirror=m["err_xy"],
                                err_wz_orig=o["err_wz"], err_wz_mirror=m["err_wz"], alive_orig=o["alive"], alive_mirror=m["alive"]))
    mov = [r for r in res if r["kind"] != "stop"]
    mean = lambda xs: round(sum(xs) / max(1, len(xs)), 4)
    asym = dict(
        mirror_pairs=pairs,
        mirror_err_xy_gap=mean([p["err_xy_mirror"] - p["err_xy_orig"] for p in pairs]),   # >0: worse in the unseen direction
        mirror_err_wz_gap=mean([p["err_wz_mirror"] - p["err_wz_orig"] for p in pairs]),
        mirror_alive=mean([p["alive_mirror"] for p in pairs]),
        abs_duty_LminusR=mean([abs(r["duty_LminusR"]) for r in mov]),
        abs_duty_FminusB=mean([abs(r["duty_FminusB"]) for r in mov]),
        abs_hip_roll_LminusR=mean([abs(r["hip_roll_absoffset_LminusR"]) for r in mov]),
        abs_pitch_bias=mean([abs(r["pitch_bias"]) for r in mov]), abs_roll_bias=mean([abs(r["roll_bias"]) for r in mov]),
        turn_pitch_bias=mean([r["pitch_bias"] for r in res if r["kind"] in ("turn_inplace", "arc")]),
        straight_uncommanded_yaw=mean([r["err_wz"] for r in res if r["kind"] == "lin"]),
    )
    print("[eval] ASYMMETRY", json.dumps({k_: v for k_, v in asym.items() if k_ != "mirror_pairs"}), flush=True)
    out = dict(scorer_version=SCORER_VERSION, score=round(score, 3), parts={k_: round(v, 4) for k_, v in parts.items()}, asymmetry=asym, mirror_phases=[r for r in all_res if r["kind"].startswith("mirror")], phases=res,
               checkpoint=ckpt, seed=args.seed, num_envs=N)
    Path(out_path).write_text(json.dumps(out, indent=1))
    print(f"[eval] SCORE {score:.3f} {json.dumps(out['parts'])}", flush=True)

# one Isaac Sim launch scores several checkpoints: --checkpoint a.pt,b.pt --out a.json,b.json
for _ck, _out in zip(args.checkpoint.split(","), args.out.split(",")):
    run_one(_ck, _out)
env.close(); _app.close()
