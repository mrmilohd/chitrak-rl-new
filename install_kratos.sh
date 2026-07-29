#!/usr/bin/env bash
# Chitrak locomotion stack for KRATOS (RTX 5070 Ti / Blackwell, driver 595.x).
#
# This is NOT install.sh. install.sh builds the Isaac Sim 5.1.0 / Isaac Lab 2.3.2
# stack, which CANNOT RUN on this machine -- Isaac Sim 5.1.0 segfaults in its RTX
# renderer on Blackwell with driver 595. See README.md on this branch for the
# evidence. This script builds the Isaac Sim 6.0.1 / Isaac Lab 3.0 stack instead.
#
#   ./install_kratos.sh
#
# Requires no sudo. Takes ~20 min (~29 GB downloaded).
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"
WS="${CHITRAK_WS:-$HOME/chitrak_ws}"
VENV="${CHITRAK_VENV:-$HOME/venvs/isaacsim6}"
ISAACLAB_DIR="$WS/IsaacLab3"
ISAACLAB_TAG="v3.0.0-beta2.patch1"

step() { printf '\n\033[1;36m==> %s\033[0m\n' "$*"; }
die()  { printf '\n\033[1;31mERROR: %s\033[0m\n' "$*" >&2; exit 1; }

step "0/7  Host sanity"
command -v nvidia-smi >/dev/null || die "nvidia-smi not found."
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
DRV=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | cut -d. -f1)
[ "$DRV" -ge 595 ] || printf '\033[1;33mWARNING: driver %s < 595; Isaac Sim 6.0 wants >= 595.58.03\033[0m\n' "$DRV"

step "1/7  Python 3.12 via uv (no sudo)"
# Isaac Sim 6.0.1 requires ==3.12.* (5.1.0 required 3.11 -- this inverted).
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv python install 3.12
# --seed installs pip; uv venv omits it by default and every step below needs it.
uv venv --python 3.12 --seed "$VENV"
# shellcheck disable=SC1091
source "$VENV/bin/activate"
python -V
pip install --upgrade pip -q

step "2/7  Isaac Sim 6.0.1  (pypi.org -- NOT on pypi.nvidia.com)"
# pypi.nvidia.com only serves 5.0.0 and 5.1.0. 6.0.1 is on regular PyPI.
pip install "isaacsim[all,extscache]==6.0.1.0"

step "3/7  torch on cu128 (sm_120 kernels for Blackwell)"
pip install -U torch torchvision --index-url https://download.pytorch.org/whl/cu128

step "4/7  GATE: verify sm_120 kernels actually execute"
# torch.cuda.is_available() is NOT sufficient -- it returns True on an arch with
# no compiled kernel image. Run a real kernel before going further.
python - <<'PY'
import torch
print("torch    ", torch.__version__, "| cuda", torch.version.cuda)
print("device   ", torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
print("arch_list", torch.cuda.get_arch_list())
assert "sm_120" in torch.cuda.get_arch_list(), "sm_120 kernels MISSING -- wrong torch build"
assert abs(torch.zeros(8, device="cuda").add_(1).sum().item() - 8.0) < 1e-6
a = torch.randn(512, 512, device="cuda"); b = torch.randn(512, 512, device="cuda")
_ = (a @ b).sum().item(); torch.cuda.synchronize()
print("sm_120 OK (elementwise + cuBLAS)")
PY

step "5/7  Isaac Lab $ISAACLAB_TAG (all 15 source packages)"
mkdir -p "$WS"
[ -d "$ISAACLAB_DIR/.git" ] || git clone --depth 1 --branch "$ISAACLAB_TAG" \
    https://github.com/isaac-sim/IsaacLab.git "$ISAACLAB_DIR"
# 3.0 ships 15 packages, not 2.3.2's 5. isaaclab_ovphysx / isaaclab_physx /
# isaaclab_newton are required -- omitting them gives ModuleNotFoundError:
# 'isaaclab_ovphysx' when the locomotion velocity env cfg imports.
for p in isaaclab isaaclab_assets isaaclab_mimic isaaclab_rl isaaclab_tasks \
         isaaclab_ov isaaclab_ovphysx isaaclab_physx isaaclab_newton \
         isaaclab_contrib isaaclab_visualizers isaaclab_teleop isaaclab_ppisp \
         isaaclab_experimental isaaclab_tasks_experimental; do
  [ -d "$ISAACLAB_DIR/source/$p" ] && pip install -q -e "$ISAACLAB_DIR/source/$p"
done

step "6/7  RL + project dependencies"
# rsl-rl 5.0.1 is Isaac Lab 3.0's pin (2.3.2 used 3.0.1).
# NOTE: the share_cnn_encoders patch that install.sh applies is NOT needed here --
# that existed only because Isaac Lab 2.3.2 declared a kwarg rsl-rl 3.0.1 rejected.
pip install -q "rsl-rl-lib==5.0.1" "gymnasium==1.2.1" mujoco imageio imageio-ffmpeg scipy
# wandb must stay <=0.26: 0.27+ needs click>=8.2.0 while isaacsim-kernel pins
# click==8.1.7 -> ResolutionImpossible.
pip install -q "wandb==0.26.0" "click==8.1.7"
# isaacsim-kernel pins these; isaaclab_mimic's ipython drags psutil>=7 in.
pip install -q "psutil==5.9.8" "typing_extensions==4.12.2"

step "7/7  Re-verify nothing clobbered the cu128 torch"
python -c "
import torch; assert 'sm_120' in torch.cuda.get_arch_list(), 'torch clobbered: '+torch.__version__
print('  torch still', torch.__version__)"

cat <<EOF

$(printf '\033[1;32mINSTALL COMPLETE\033[0m')

  venv          = $VENV
  ISAACLAB_PATH = $ISAACLAB_DIR

Add to ~/.bashrc:
  export PATH="\$HOME/.local/bin:\$PATH"
  source $VENV/bin/activate
  export ISAACLAB_PATH=$ISAACLAB_DIR
  export OMNI_KIT_ACCEPT_EULA=Y

Verify (see README.md "Verification ladder"), then train:
  cd $ISAACLAB_DIR
  ./isaaclab.sh -p $WS/chitrak-rl-new/train_chitrak3.py \\
    --task Isaac-Velocity-Flat-Chitrak-Walk-v0 --num_envs 4096 --max_iterations 1000 --viz none
EOF
