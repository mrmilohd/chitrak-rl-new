# Chitrak

**[Drive Chitrak in 3D on the product page](https://cerussite0.github.io/chitrak/)**

[![Chitrak product page](docs/assets/social.jpg)](https://cerussite0.github.io/chitrak/)

Chitrak is a 1.3 kg, 12-joint quadruped robot from [DSG](https://dsgiitr.in/) and
[MARS](https://mars.iitr.ac.in/) at IIT Roorkee. This repository trains its walking policy with
reinforcement learning (PPO) in NVIDIA Isaac Lab.

**Status:** in simulation, one policy stands, walks in every direction, turns on the spot and follows
arcs with a trotting gait. It has not run on the physical robot yet.

## Results

Every policy takes the same fixed test ([`evaluate.py`](evaluate.py)): 128 simulated robots, 27 commands,
flat ground, no pushes.

| Best run (`1217_0516_2c17bd8`) | |
|---|---|
| Overall score | **71.1 / 100** |
| Falls | 0 |
| Speed error walking at 0.5 m/s | 0.029 m/s |
| Time each foot is on the ground at 0.5 m/s | 61% (the August policy shuffled at 91–95%) |
| Policy size | 41,100 parameters, running at 50 Hz |

The same setup trained from a different random seed scored **66.0**, so results still vary between seeds.
Logs and scores for each run are in [`ar_runs/`](ar_runs), except trained checkpoints, which are not in the repository.

## Quick start

You need Linux and an NVIDIA GPU. The stack is Isaac Sim 6.0.1, Isaac Lab 3.0 (beta) and Python 3.12,
tested on an RTX 5070 Ti. Training 4,096 robots at once needs about 14–16 GB of GPU memory.

```bash
mkdir -p ~/chitrak_ws && cd ~/chitrak_ws
git clone https://github.com/mrmilohd/chitrak-rl-new.git
cd chitrak-rl-new
./install_kratos.sh          # about 20 minutes, no sudo
```

In each new terminal:

```bash
source ~/venvs/isaacsim6/bin/activate
export ISAACLAB_PATH=$HOME/chitrak_ws/IsaacLab3 OMNI_KIT_ACCEPT_EULA=Y
export CHITRAK=$HOME/chitrak_ws/chitrak-rl-new
cd $ISAACLAB_PATH
```

Train, score, then record a video:

```bash
./isaaclab.sh -p $CHITRAK/train_chitrak3.py --task Isaac-Velocity-Flat-Chitrak-Walk-v0 \
  --num_envs 4096 --max_iterations 1000 --viz none

CKPT=$ISAACLAB_PATH/logs/rsl_rl/chitrak_walk/<run>/model_999.pt
./isaaclab.sh -p $CHITRAK/evaluate.py --checkpoint $CKPT --out result.json
./isaaclab.sh -p $CHITRAK/drive_chitrak.py --checkpoint $CKPT --sequence full --single
```

If something fails, [`SETUP.md`](SETUP.md) has step-by-step checks and the known problems.

## The robot

| | |
|---|---|
| Weight | 1.30 kg |
| Joints | 12: hip roll, hip pitch and knee on each leg |
| Motors | 2.5 N·m, 8 rad/s |
| Leg links | 130 mm thigh, 150 mm calf |
| Standing height | 242 mm to the torso origin |

Motor speed is the limit, not torque: standing uses about 9% of the available torque.

## What's next

1. **Repeatable training:** get good results from every random seed.
2. **Robustness:** train with sensor noise, varied friction and mass, and pushes. All are off today.
3. **Onboard speed estimate:** the policy reads body velocity from the simulator, which the real robot must estimate.
4. **Deployment:** run the policy on a Jetson Orin and walk on the physical robot.

## Where things are

| Path | What it holds |
|---|---|
| [`chitrak_isaac/`](chitrak_isaac) | Robot, tasks, rewards and PPO settings |
| [`description/`](description) | URDF, meshes and converted USD model |
| [`mujoco/`](mujoco) | Offline replay and trajectory analysis |
| [`ar_runs/`](ar_runs) | Results and logs of the December experiments |
| [`docs/`](docs) | Source of the product page |
| [`SETUP.md`](SETUP.md) | Full install, training and video guide |
| [`EXPERIMENTS.md`](EXPERIMENTS.md) | Why each setting has its value |
| [`NOTES.md`](NOTES.md) | Running notes on the December experiments |
| [`WORK_LOG.md`](WORK_LOG.md) | Project history up to August |
| [`README_main.md`](README_main.md) | Notes from the earlier Tesla T4 setup |

## Credits

Reinforcement learning: [DSG, IIT Roorkee](https://dsgiitr.in/). Robotics and ROS 2 software:
[MARS, IIT Roorkee](https://github.com/marsiitr/chitrak). Built with
[Isaac Lab](https://github.com/isaac-sim/IsaacLab) and
[RSL-RL](https://github.com/leggedrobotics/rsl_rl). The task began from Isaac Lab's Unitree Go2 setup.
