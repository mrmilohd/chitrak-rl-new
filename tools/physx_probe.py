"""Isolate WHERE PhysX stalls: pure Isaac Sim, no Isaac Lab.

Prints a timestamped line around every stage so we can see exactly which call
blocks. Usage:  python physx_probe.py [cpu|gpu]
"""
import sys, time

MODE = (sys.argv[1] if len(sys.argv) > 1 else "gpu").lower()
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:8.3f}s] {msg}", flush=True)


log(f"MODE={MODE} — launching SimulationApp (headless)")
from isaacsim import SimulationApp

app = SimulationApp({"headless": True})
log("SimulationApp constructed")

import omni.physx  # noqa: E402
from pxr import Usd, UsdGeom, UsdPhysics, PhysxSchema, Gf  # noqa: E402
import omni.usd  # noqa: E402

log("imports done")

stage = omni.usd.get_context().get_stage()
log("stage acquired")

# --- physics scene -----------------------------------------------------------
scene = UsdPhysics.Scene.Define(stage, "/physicsScene")
scene.CreateGravityDirectionAttr().Set(Gf.Vec3f(0.0, 0.0, -1.0))
scene.CreateGravityMagnitudeAttr().Set(9.81)
api = PhysxSchema.PhysxSceneAPI.Apply(stage.GetPrimAtPath("/physicsScene"))
use_gpu = MODE == "gpu"
api.CreateEnableGPUDynamicsAttr().Set(use_gpu)
api.CreateBroadphaseTypeAttr().Set("GPU" if use_gpu else "MBP")
log(f"physics scene defined (enableGPUDynamics={use_gpu}, broadphase={'GPU' if use_gpu else 'MBP'})")

# --- ground + one falling box ------------------------------------------------
UsdGeom.Xform.Define(stage, "/World")
plane = UsdGeom.Cube.Define(stage, "/World/ground")
plane.CreateSizeAttr(100.0)
UsdGeom.Xformable(plane).AddTranslateOp().Set(Gf.Vec3d(0, 0, -50))
UsdPhysics.CollisionAPI.Apply(plane.GetPrim())

box = UsdGeom.Cube.Define(stage, "/World/box")
box.CreateSizeAttr(1.0)
UsdGeom.Xformable(box).AddTranslateOp().Set(Gf.Vec3d(0, 0, 5))
UsdPhysics.CollisionAPI.Apply(box.GetPrim())
UsdPhysics.RigidBodyAPI.Apply(box.GetPrim())
log("scene populated (ground + rigid box)")

# --- attach + step -----------------------------------------------------------
iface = omni.physx.get_physx_interface()
log("physx interface acquired")

log("calling start_simulation() ...")
iface.start_simulation()
log("start_simulation() RETURNED")

for i in range(1, 11):
    log(f"  -> update_simulation step {i} ...")
    iface.update_simulation(1.0 / 60.0, (i - 1) / 60.0)
    log(f"  <- step {i} done")

log("stepping complete — closing")
app.close()
log("closed cleanly")
print("PROBE_RESULT: SUCCESS", flush=True)
