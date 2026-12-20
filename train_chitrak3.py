"""Isaac Lab 3.0 launcher for the Chitrak tasks.

Replaces main's train_chitrak.py (removed on this branch) for the Isaac Sim 6.0.1 /
Isaac Lab 3.0 stack.

Why a new file:
  * IsaacLab 3.0 deprecates scripts/reinforcement_learning/rsl_rl/train.py (the
    script main's train_chitrak.py delegated to) in favour of train_rsl_rl.py,
    driven by
    `./isaaclab.sh train --rl_library rsl_rl`.
  * train_rsl_rl.py does `from common import (...)`, and common.py lives one
    directory up, so that dir must be on sys.path.
  * Task registration happens at import time, alongside `import isaaclab_tasks`
    (train_rsl_rl.py:35) — so chitrak_isaac must be imported at that same point,
    before the simulation app launches.

Usage:
    python train_chitrak3.py --task Isaac-Velocity-Flat-Chitrak-Walk-v0 \
        --num_envs 4 --max_iterations 3 --viz none
"""

import importlib.util
import os
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parent
_ISAACLAB = Path(os.environ.get("ISAACLAB_PATH") or _REPO.parent / "IsaacLab3")

_rl_dir = _ISAACLAB / "scripts" / "reinforcement_learning"
_train = _rl_dir / "rsl_rl" / "train_rsl_rl.py"
if not _train.is_file():
    raise SystemExit(
        f"Could not find Isaac Lab 3.0's train_rsl_rl.py at {_train}.\n"
        "Set ISAACLAB_PATH to your Isaac Lab 3.0 checkout, e.g.\n"
        "  export ISAACLAB_PATH=$HOME/chitrak_ws/IsaacLab3"
    )

# `common` (imported by train_rsl_rl.py) sits one level above the rsl_rl dir.
sys.path.insert(0, str(_rl_dir))
sys.path.insert(0, str(_train.parent))
# so `import chitrak_isaac` resolves
sys.path.insert(0, str(_REPO))

# Bring the simulation app up BEFORE the Chitrak configs resolve.
#
# train_rsl_rl.py calls resolve_task_config() before launch_simulation(), which
# imports the env cfg (and its USD/robot references) while Isaac Sim's USD
# runtime is not yet initialised. For the Chitrak configs that aborts the process
# inside libusd_tf.so ("free(): invalid pointer", SIGABRT) — the dynamic-linker
# crash sim_launcher.py warns about when conflicting USD namespaces load into one
# process. Launching first is the ordering proven to work: app -> import
# chitrak_isaac -> gym.make -> step all succeeds that way.
if os.environ.get("CHITRAK_PRELAUNCH", "1") == "1":
    from isaaclab.app import AppLauncher  # noqa: E402

    _APP = AppLauncher(headless=True).app

# Register the Chitrak tasks (lazy gym entry points; the cfg modules load later).
import isaaclab_tasks  # noqa: F401,E402
import chitrak_isaac  # noqa: F401,E402

# train_rsl_rl.py has NO `if __name__ == "__main__"` guard — it exposes run(argv)
# and is meant to be imported and called. runpy would merely define its functions
# and exit 0 without training.
_spec = importlib.util.spec_from_file_location("_chitrak_train_rsl_rl", _train)
_mod = importlib.util.module_from_spec(_spec)
sys.modules["_chitrak_train_rsl_rl"] = _mod
_spec.loader.exec_module(_mod)

_mod.run(sys.argv[1:])
