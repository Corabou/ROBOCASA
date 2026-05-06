# RoboCasa Project — CloseDrawer (PandaOmron, TQC)

This submission trains the `PandaOmron` robot to solve the `CloseDrawer`
atomic task in RoboCasa using **TQC** (Truncated Quantile Critics) from
`sb3-contrib`.

The trained policy reaches **~70% success rate** during stochastic training
and **53% on a 100-episode deterministic evaluation** (no rendering).

---

## 1. Install


### 1.1 Miniconda + Python 3.12 env

```bash
# Miniconda (no sudo needed)
wget -q https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O /tmp/m.sh
bash /tmp/m.sh -b -p $HOME/miniconda3 && rm /tmp/m.sh
source $HOME/miniconda3/etc/profile.d/conda.sh

# Recent conda needs ToS accept on the default channels
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r

# Create the env (Python 3.12 from conda-forge to avoid the default channels)
conda create -c conda-forge --override-channels -n robocasa python=3.12 -y
conda activate robocasa
```

### 1.2 evdev shim (avoids building evdev from source)

robosuite pulls in `pynput`, which depends on `evdev`. `evdev` needs
`linux/input.h` kernel headers that are not present on a default WSL
install (and require `sudo apt install linux-libc-dev`). We sidestep that
by installing the manylinux wheel `evdev-binary` and faking the
`evdev-1.9.3.dist-info/METADATA` so pip considers `evdev` satisfied.

```bash
pip install evdev-binary
SP=$(python -c 'import site; print(site.getsitepackages()[0])')
mkdir -p "$SP/evdev-1.9.3.dist-info"
printf 'Metadata-Version: 2.1\nName: evdev\nVersion: 1.9.3\n' \
    > "$SP/evdev-1.9.3.dist-info/METADATA"
```

### 1.3 robosuite + robocasa at the pinned commits

```bash
mkdir -p ~/robotique && cd ~/robotique

git clone https://github.com/ARISE-Initiative/robosuite.git
cd robosuite
git checkout aaa8b9b214ce8e77e82926d677b4d61d55e577ab
pip install -e .
cd ..

git clone https://github.com/robocasa/robocasa.git
cd robocasa
git checkout 0f59111531118148b3d9383ab2e3e28f66d324fd
pip install -e .
cd ..

# private macros + asset bundle (~23 GB, only first time)
python ~/robotique/robosuite/robosuite/scripts/setup_macros.py
python -m robocasa.scripts.setup_macros
yes y | python -m robocasa.scripts.download_kitchen_assets
```

### 1.4 PyTorch with CUDA 12.8 (Blackwell sm_120)

The default torch shipped via robocasa is `cu126` and does **not** include
sm_120 kernels. Upgrade:

```bash
pip install --upgrade --index-url https://download.pytorch.org/whl/cu128 \
    torch torchvision torchaudio
```

### 1.5 RL stack

```bash
pip install "stable-baselines3[extra]" sb3-contrib
```

---

## 2. Always set these env vars when running anything

```bash
export PYTHONSAFEPATH=1   # ignore script dir in sys.path; without this the
                          # cloned `robocasa/` folder shadows the installed
                          # package whenever you launch a script from
                          # ~/robotique/
export MUJOCO_GL=egl     # headless GPU rendering (fine on a desktop too)
```

---

## 3. Reproduce the training

The trained model (`models/final.zip`) was produced by **two consecutive
launches** (the second one resumes from a checkpoint of the first):

### 3.1 Phase 1 — TQC from scratch (100 K env steps)

```bash
bash run_tqc_close_drawer.sh
# stops at total_timesteps=100K with the saved checkpoint
# `models/tqc_close_drawer/tqc_100000_steps.zip`
```

(Or call the underlying script directly:)

```bash
PYTHONSAFEPATH=1 MUJOCO_GL=egl python rl/train_tqc.py \
    --task close_drawer --n_envs 4 --total_steps 100000 \
    --horizon 500 --run_name tqc_close_drawer \
    --buffer_size 500000 --batch_size 256 --learning_starts 10000 \
    --gradient_steps 1 --train_freq 1 \
    --top_quantiles_to_drop 2 --ent_coef auto --seed 0
```


### 3.2 Phase 2 — resume + 1.5 M more steps

```bash
bash run_tqc_close_drawer_resume.sh
# Resumes from `models/tqc_close_drawer/tqc_100000_steps.zip`
# and trains 1.5 M new env steps; final at
# `models/tqc_close_drawer_v2/final.zip`
```

Wallclock: ~5h 40 min.

> **Note on the resume.** SB3's TQC saves only the policy, not the replay
> buffer. The first ~10 K steps after resume re-fill the buffer with random
> rollouts (controlled by `--learning_starts 10000`), so success drops to
> ~0 % briefly before the loaded policy takes over again.

---

## 4. Evaluate the trained model (the deliverable)

The final policy lives at `models/final.zip` (= the v2 final.zip).

### 4.1 Quick deterministic eval — 5 episodes, no rendering

```bash
PYTHONSAFEPATH=1 MUJOCO_GL=egl python rl/compare_checkpoints.py \
    --episodes 5 --checkpoints models/final.zip
```

### 4.2 Full deterministic eval — 100 episodes, no rendering

```bash
PYTHONSAFEPATH=1 MUJOCO_GL=egl python rl/compare_checkpoints.py \
    --episodes 100 --checkpoints models/final.zip
```

Expected output (the result reported in `REPORT.md`):

```
checkpoint                                succ/N    max_norm  ret_mean
------------------------------------------------------------------------
  final                                   53/100    0.909     383
```

Wallclock: ~25 min on the same box.

### 4.3 Visualize — 10 four-camera demo videos

```bash
PYTHONSAFEPATH=1 MUJOCO_GL=egl python rl/record_drawer_demo.py \
    --model_path models/final.zip --episodes 10
# outputs MP4s under videos/tqc_close_drawer_v2_final/
```

Each MP4 is a 2×2 mosaic of the four `robot0_*` cameras.

> **Important caveat on the videos.** Recording requires
> `has_offscreen_renderer=True` and registers four cameras. This perturbs
> the MuJoCo simulation enough to reduce the deterministic success rate vs.
> the no-render eval, we observed `4/5 → 1/5` on the same seeds. The 53 %
> figure (no rendering) is the right number to trust.
> policy.

### 4.4 Re-generate the training-curve PNG

```bash
PYTHONSAFEPATH=1 python rl/plot_curves.py \
    --run_name tqc_close_drawer --tb_subdir tb_2 \
    --out curves/training_curves.png
```

(`tb_2` = the resumed Phase-2 events. `tb_1` is the first 100 K steps.)

---

## 5. File layout

```
RoboCasa_CloseDrawer/
├── README.md                 ← this file
├── requirements.txt          ← reference package versions
├── env/
│   ├── __init__.py
│   ├── my_close_drawer.py    ← MyCloseDrawer  ←  the env that solves the deliverable
│   ├── my_close_oven.py      ← intermediate task, kept for context
│   ├── my_open_oven.py
│   └── my_open_oven_curriculum.py
├── rl/
│   ├── train_tqc.py                 ← main training script (TQC)
│   ├── train_ppo.py                 ← alternative (PPO + curriculum hooks)
│   ├── compare_checkpoints.py       ← deterministic eval over multiple checkpoints
│   ├── record_drawer_demo.py        ← 4-camera MP4 dump
│   ├── test_close_drawer_passive.py ← sanity check (zero/random action ≠ success)
│   └── plot_curves.py               ← TB scalars → PNG
├── models/
│   └── final.zip            ← TQC policy after 1.5 M resume-train steps
├── curves/
│   ├── training_curves.png
│   └── eval100.log          ← raw output of the 100-ep deterministic eval
├── run_tqc_close_drawer.sh          ← Phase-1 launcher (from scratch)
└── run_tqc_close_drawer_resume.sh   ← Phase-2 launcher (resume + 1.5 M)
```
