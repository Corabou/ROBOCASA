#!/usr/bin/env bash
# Resume TQC CloseDrawer from 100K checkpoint, train 1.5M more steps.
# Buffer was lost (SB3 doesn't save it by default) so first ~10K steps refill
# the replay buffer; expect a brief metric dip before resumption.
set -e
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate robocasa
export PYTHONSAFEPATH=1
export MUJOCO_GL=egl
cd /tmp

LOG="$HOME/robotique/openoven_project/runs/tqc_close_drawer_v2.log"
mkdir -p "$(dirname "$LOG")"

python -u "$HOME/robotique/openoven_project/rl/train_tqc.py" \
    --task close_drawer \
    --n_envs 4 \
    --total_steps 1500000 \
    --horizon 500 \
    --run_name tqc_close_drawer_v2 \
    --buffer_size 500000 \
    --batch_size 256 \
    --learning_starts 10000 \
    --gradient_steps 1 \
    --train_freq 1 \
    --top_quantiles_to_drop 2 \
    --ent_coef auto \
    --seed 0 \
    --checkpoint_freq 100000 \
    --resume "$HOME/robotique/openoven_project/models/tqc_close_drawer/tqc_100000_steps.zip" \
    2>&1 | tee "$LOG"

echo "===== EXIT CODE = $? ====="
echo "===== DONE at $(date) ====="
sleep 60
