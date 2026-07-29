"""Bounded Isaac Lab 3.0 GPU-physics test.

Same shape as IsaacLab's create_empty.py tutorial, but steps a FIXED number of
times and exits — the tutorial's `while simulation_app.is_running()` loop never
terminates, so it can only ever end via timeout and proves nothing.
"""

import time

T0 = time.time()


def log(m):
    print(f"[{time.time() - T0:8.3f}s] {m}", flush=True)


log("launching AppLauncher (headless)")
from isaaclab.app import AppLauncher  # noqa: E402

app_launcher = AppLauncher(headless=True)
simulation_app = app_launcher.app
log("AppLauncher up")

import torch  # noqa: E402
from isaaclab.sim import SimulationCfg, SimulationContext  # noqa: E402

log(f"torch {torch.__version__} | device {torch.cuda.get_device_name(0)}")

sim = SimulationContext(SimulationCfg(dt=0.01))
log("SimulationContext constructed")

sim.set_camera_view([2.5, 2.5, 2.5], [0.0, 0.0, 0.0])
log("camera set — calling sim.reset() (this is where 5.1.0 died)")
sim.reset()
log("sim.reset() RETURNED")

N = 200
log(f"stepping {N} times on GPU ...")
t = time.time()
for i in range(1, N + 1):
    sim.step()
    if i % 50 == 0:
        log(f"  step {i}/{N}")
dt = time.time() - t
log(f"{N} steps in {dt:.2f}s  ({N / dt:.0f} steps/s)")

log("closing")
simulation_app.close()
log("closed")
print("LAB3_PROBE: SUCCESS", flush=True)
