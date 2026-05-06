#!/usr/bin/env bash
# TQC on CloseDrawer: 2M steps, 4 envs.
# TQC is off-policy and much more sample-efficient than PPO; with the new
# proximity-gated Δprogress reward + one-shot success, this should actually
# converge to a real policy.
set -e
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate robocasa
export PYTHONSAFEPATH=1
export MUJOCO_GL=egl
cd /tmp

LOG="$HOME/robotique/openoven_project/runs/tqc_close_drawer.log"
mkdir -p "$(dirname "$LOG")"

python -u "$HOME/robotique/openoven_project/rl/train_tqc.py" \
    --task close_drawer \
    --n_envs 4 \
    --total_steps 2000000 \
    --horizon 500 \
    --run_name tqc_close_drawer \
    --buffer_size 500000 \
    --batch_size 256 \
    --learning_starts 10000 \
    --gradient_steps 1 \
    --train_freq 1 \
    --top_quantiles_to_drop 2 \
    --ent_coef auto \
    --seed 0 \
    --checkpoint_freq 100000 \
    2>&1 | tee "$LOG"

echo "===== EXIT CODE = $? ====="
echo "===== DONE at $(date) ====="
sleep 60
