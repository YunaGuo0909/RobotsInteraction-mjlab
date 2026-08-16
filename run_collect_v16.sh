#!/usr/bin/env bash
# V17-W1 retry supervisor: rerun the resumable v16 collector until all 600
# shards (300 clips x seeds {0,1}) exist, or MAX attempts are exhausted.
# The collector itself skips existing/valid shards and catches per-shard
# errors; this loop only recovers from process-level crashes (EGL/CUDA/segfault).
set -u
cd /home/gnotuyoug/Desktop/MUJOCO/mjlab
CKPT="logs/rsl_rl/h1_dual_tracking/2026-07-21_16-56-55/model_31999.pt"
OUT="/home/gnotuyoug/Desktop/MUJOCO/mjlab_motions/vla_data_v16"
LOG="/home/gnotuyoug/Desktop/MUJOCO/mjlab_motions/vla_data_v16/collect.log"
MAX=12
mkdir -p "$OUT"
for attempt in $(seq 1 $MAX); do
  n=$(ls "$OUT"/*.npz 2>/dev/null | grep -vc '\.tmp\.npz$')
  echo "=== supervisor attempt $attempt/$MAX ; shards present: $n/600 ===" | tee -a "$LOG"
  if [ "$n" -ge 600 ]; then
    echo "=== all shards present, stopping ===" | tee -a "$LOG"
    break
  fi
  MUJOCO_GL=egl uv run python vla_collect_v16.py collect \
    --checkpoint-file "$CKPT" --seeds 0 1 >>"$LOG" 2>&1
  echo "=== attempt $attempt exited with $? ===" | tee -a "$LOG"
  sleep 3
done
n=$(ls "$OUT"/*.npz 2>/dev/null | grep -vc '\.tmp\.npz$')
echo "=== supervisor finished: $n/600 shards ===" | tee -a "$LOG"
