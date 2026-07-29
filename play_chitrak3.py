"""Isaac Lab 3.0 play/record launcher for the Chitrak tasks.

Renders a trained checkpoint to mp4 using Isaac Sim's NATIVE RTX renderer.

This replaces the play_log_chitrak.py -> mujoco/replay_to_mp4.py pipeline, which
existed only because the original Tesla T4 has no RT cores: `--video` there loads
rtx.raytracing.plugin and hangs forever compiling ray-tracing shaders. The
RTX 5070 Ti this now runs on HAS RT cores, so native recording works.

Same pre-launch ordering as train_chitrak3.py — the app must come up before the
Chitrak configs resolve, or the process aborts in libusd_tf.so. Here the app is
launched with enable_cameras=True, which native video recording requires.

    python play_chitrak3.py --task Isaac-Velocity-Flat-Chitrak-Walk-Play-v0 \
        --num_envs 1 --video --video_length 400 --viz none

Video lands in <log_dir>/videos/play/.
"""

import importlib.util
import os
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parent
_ISAACLAB = Path(os.environ.get("ISAACLAB_PATH") or _REPO.parent / "IsaacLab3")

_rl_dir = _ISAACLAB / "scripts" / "reinforcement_learning"
_play = _rl_dir / "rsl_rl" / "play_rsl_rl.py"
if not _play.is_file():
    raise SystemExit(f"Could not find Isaac Lab 3.0's play_rsl_rl.py at {_play}")

sys.path.insert(0, str(_rl_dir))
sys.path.insert(0, str(_play.parent))
sys.path.insert(0, str(_REPO))

# Cameras must be enabled at app-launch time for --video to record anything.
_want_video = "--video" in sys.argv
if os.environ.get("CHITRAK_PRELAUNCH", "1") == "1":
    from isaaclab.app import AppLauncher  # noqa: E402

    _APP = AppLauncher(headless=True, enable_cameras=_want_video).app

import isaaclab_tasks  # noqa: F401,E402
import chitrak_isaac  # noqa: F401,E402

_spec = importlib.util.spec_from_file_location("__main__", _play)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
