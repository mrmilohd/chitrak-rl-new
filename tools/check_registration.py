"""Verify the Chitrak tasks register against Isaac Lab 3.0. Expects 8 gym ids.

Run via:  ./isaaclab.sh -p tools/check_registration.py

The simulation app is launched FIRST — importing chitrak_isaac and resolving its
configs before Isaac Sim's USD runtime is up aborts the process inside
libusd_tf.so. Same ordering constraint as train_chitrak3.py; see SETUP.md §5.
"""

import sys
from pathlib import Path

from isaaclab.app import AppLauncher

_app = AppLauncher(headless=True).app

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import gymnasium as gym  # noqa: E402

import chitrak_isaac  # noqa: F401,E402

EXPECTED = 8

ids = sorted(k for k in gym.registry if "Chitrak" in k)
for i in ids:
    print("   ", i)
print(f"REGISTERED={len(ids)} (expected {EXPECTED})")

ok = len(ids) == EXPECTED
print("PASS" if ok else "FAIL")

_app.close()
sys.exit(0 if ok else 1)
