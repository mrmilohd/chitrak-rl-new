#!/usr/bin/env bash
# Runs ON KRATOS. remote_run.sh <run_id> <iters>   (called by run_exp.sh; agent does not edit)
set -uo pipefail
RID=$1; ITERS=${2:-400}
AR=$HOME/${3:-chitrak_ws/autoresearch}; SEED=${4:-}; OUT=$AR/ar_runs/$RID; mkdir -p "$OUT"
export PATH="$HOME/.local/bin:$PATH" ISAACLAB_PATH=$HOME/chitrak_ws/IsaacLab3 OMNI_KIT_ACCEPT_EULA=Y CHITRAK_REPO=$AR WANDB_MODE=disabled
source $HOME/venvs/isaacsim6/bin/activate
cd $ISAACLAB_PATH
echo running > "$OUT/status"; date +%s > "$OUT/t0"; echo $$ > "$OUT/pid"
trap 'echo "crash: interrupted" > "$OUT/status"; exit 143' INT TERM
# don't collide with other GPU users' memory: wait until >= 9 GB free
for i in $(seq 1 60); do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits|head -1); [ "$f" -ge 9000 ] && break; sleep 30; done
SEED_ARG=(); [ -n "$SEED" ] && SEED_ARG=(--seed "$SEED")
setsid ./isaaclab.sh -p $AR/train_chitrak3.py --task Isaac-Velocity-Flat-Chitrak-Walk-v0 --num_envs 4096 \
  --max_iterations $ITERS ${SEED_ARG[@]+"${SEED_ARG[@]}"} --viz none --run_name ar_$RID > "$OUT/train.log" 2>&1 &
TPID=$!; echo $TPID > "$OUT/train_pid"
# EARLY KILL at iter 500 (human rule, 17 Dec): collapsed/limping runs score <=50.8 at ckpt 500, good ones >=51.5.
# kill if score500 < 50 OR (sym500 < 0.20 AND yaw500 < 0.40). Scored with the frozen evaluate.py (same 128 envs).
EK=${EARLY_KILL:-1}
while kill -0 $TPID 2>/dev/null; do
  sleep 30
  [ "$EK" = 1 ] || continue
  LD=$(ls -dt $ISAACLAB_PATH/logs/rsl_rl/chitrak_walk/*ar_$RID 2>/dev/null | head -1)
  if [ -n "$LD" ] && [ -f "$LD/model_500.pt" ] && [ ! -f "$OUT/early_500.json" ]; then
    sleep 20
    (
      exec 8>"$HOME/chitrak_ws/.early_eval.lock"; flock 8
      f=0
      for i in $(seq 1 20); do
        kill -0 $TPID 2>/dev/null || exit 0
        f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
        [ "${f:-0}" -ge 3500 ] && break
        sleep 30
      done
      if [ "${f:-0}" -ge 3500 ]; then
        ./isaaclab.sh -p $AR/evaluate.py --checkpoint "$LD/model_500.pt" --out "$OUT/early_500.json" > "$OUT/early_eval.log" 2>&1
      else
        echo "skipped early_500 eval: only ${f:-0} MiB GPU free after wait" > "$OUT/early_eval.log"
      fi
    )
    if [ -s "$OUT/early_500.json" ] && python3 -c "import json,sys;r=json.load(open('$OUT/early_500.json'));p=r['parts'];sys.exit(0 if r['score']<50 or (p['sym']<0.20 and p['yaw']<0.40) else 1)"; then
      echo "EARLY KILL at 500: $(cat $OUT/early_500.json | head -c 400)" > "$OUT/early_kill.txt"
      kill -TERM -- -$TPID 2>/dev/null; sleep 20; kill -KILL -- -$TPID 2>/dev/null
    fi
    EK=0
  fi
done
wait $TPID 2>/dev/null
LOGDIR=$(ls -dt $ISAACLAB_PATH/logs/rsl_rl/chitrak_walk/*ar_$RID 2>/dev/null | head -1)
CK=$(ls -v $LOGDIR/model_*.pt 2>/dev/null | tail -1)
if [ -z "$CK" ]; then echo "crash: no checkpoint" > "$OUT/status"; tail -40 "$OUT/train.log" > "$OUT/error.txt"; exit 1; fi
cp "$CK" "$OUT/model.pt"
# ONE Isaac Sim launch scores the final model + progress checkpoints 250/500/750 (same 128 envs, full phases)
CKS="$CK"; OUTS="$OUT/result.json"
for N in 250 500 750; do
  C=$LOGDIR/model_$N.pt; [ -f "$C" ] || C=$(ls -v $LOGDIR/model_*.pt | awk -F_ -v n=$N '{split($NF,a,".");if(a[1]<=n)c=$0} END{print c}')
  [ -n "$C" ] && { CKS="$CKS,$C"; OUTS="$OUTS,$OUT/ckpt_$N.json"; }
done
./isaaclab.sh -p $AR/evaluate.py --checkpoint "$CKS" --out "$OUTS" > "$OUT/eval.log" 2>&1
[ -s "$OUT/result.json" ] || { echo "crash: eval failed" > "$OUT/status"; tail -40 "$OUT/eval.log" > "$OUT/error.txt"; exit 1; }
# replay video + 12-frame contact sheet for the agent to look at
./isaaclab.sh -p $AR/replay.py --checkpoint "$CK" --sequence full --single --phase_steps 100 \
  --out_dir "$OUT" --single_name replay.mp4 > "$OUT/replay.log" 2>&1
if [ -s "$OUT/replay.mp4" ]; then
  python - "$OUT" <<'PY'
# labelled contact sheet: one frame per commanded phase (70% into it), command written on the frame
import sys, json, numpy as np, imageio.v2 as iio
from PIL import Image, ImageDraw
o = sys.argv[1]; r = iio.get_reader(f"{o}/replay.mp4"); n = r.count_frames()
try: ph = json.load(open(f"{o}/replay_phases.json"))
except Exception: ph = [(f"t{i}", int(x), int(x) + 1) for i, x in enumerate(np.linspace(50, n - 1, 12))]
tiles = []
for label, s0, s1 in ph:
    f = Image.fromarray(r.get_data(min(n - 1, int(s0 + 0.7 * (s1 - s0))))).resize((427, 240))
    d = ImageDraw.Draw(f); d.rectangle([0, 0, 427, 22], fill=(0, 0, 0)); d.text((6, 5), label.strip(), fill=(255, 255, 0))
    tiles.append(np.asarray(f))
cols = 7; blank = np.zeros_like(tiles[0])
while len(tiles) % cols: tiles.append(blank)
rows = [np.concatenate(tiles[i:i + cols], 1) for i in range(0, len(tiles), cols)]
iio.imwrite(f"{o}/contact_sheet.jpg", np.concatenate(rows, 0), quality=82)
PY
fi
grep -E "Mean reward|Mean episode length" "$OUT/train.log" | tail -2 > "$OUT/train_tail.txt"
echo $(( $(date +%s) - $(cat $OUT/t0) )) > "$OUT/seconds"
echo done > "$OUT/status"
