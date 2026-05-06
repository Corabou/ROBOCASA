"""Read TensorBoard event files for a run and emit a PNG with the key curves.

Designed to work even mid-training. Use:
    PYTHONSAFEPATH=1 python rl/plot_curves.py --run_name baseline_shaped_v1
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt

PROJ_ROOT = Path(__file__).resolve().parents[1]


def load_scalars(run_dir: Path) -> dict[str, list[tuple[int, float]]]:
    """Walk the run dir, find all event files, and concat scalar series."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    series: dict[str, list[tuple[int, float]]] = {}
    event_files = sorted(run_dir.rglob("events.out.tfevents.*"))
    if not event_files:
        return series

    for ef in event_files:
        try:
            ea = EventAccumulator(str(ef), size_guidance={"scalars": 0})
            ea.Reload()
        except Exception as exc:  # corrupted / partial event files
            print(f"  skip {ef}: {exc}")
            continue
        for tag in ea.Tags().get("scalars", []):
            for ev in ea.Scalars(tag):
                series.setdefault(tag, []).append((int(ev.step), float(ev.value)))

    for tag in series:
        series[tag] = sorted(series[tag], key=lambda x: x[0])
    return series


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_name", required=True)
    ap.add_argument("--tb_subdir", default=None,
                    help="Restrict to a specific tb_N subdir under the run "
                         "(useful when several --resume runs accidentally "
                         "wrote into the same parent folder).")
    ap.add_argument("--out", default=None)
    ap.add_argument("--smooth", type=int, default=5,
                    help="Moving-average window (0 = off).")
    args = ap.parse_args()

    run_dir = PROJ_ROOT / "runs" / args.run_name
    if args.tb_subdir:
        run_dir = run_dir / args.tb_subdir
    if not run_dir.exists():
        print(f"No such run: {run_dir}", file=sys.stderr)
        sys.exit(1)

    print(f"Reading {run_dir}")
    series = load_scalars(run_dir)
    if not series:
        print("No scalars found yet — has training emitted any logs?")
        sys.exit(2)

    print("Available scalars:", sorted(series.keys()))

    # Pick the curves we care about for the report (PPO + TQC mixed; we keep
    # only those actually present in the events).
    panels = [
        ("rollout/ep_rew_mean", "Mean episode reward"),
        ("rollout/success_rate", "Success rate (last 100 ep)"),
        ("rollout/drawer_closed_fraction_mean", "Drawer closed fraction (last 100 ep)"),
        ("rollout/max_door_open_mean", "Max door-open fraction (last 100 ep)"),
        ("rollout/min_door_open_mean", "Min door-open fraction (last 100 ep)"),
        ("rollout/ep_len_mean", "Mean episode length"),
        ("train/critic_loss", "Critic loss (TQC)"),
        ("train/actor_loss", "Actor loss (TQC)"),
        ("train/ent_coef", "Entropy coefficient (auto)"),
        ("train/value_loss", "Value loss (PPO)"),
        ("train/policy_gradient_loss", "Policy gradient loss (PPO)"),
        ("train/entropy_loss", "Entropy loss (PPO)"),
        ("train/explained_variance", "Explained variance (PPO)"),
    ]
    panels = [(k, t) for k, t in panels if k in series]
    n = len(panels)
    if n == 0:
        print("None of the expected curves are present yet.")
        sys.exit(3)

    cols = 2
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(11, 3.0 * rows))
    axes = axes.flatten() if n > 1 else [axes]

    for ax, (key, title) in zip(axes, panels):
        steps = [s for s, _ in series[key]]
        vals = [v for _, v in series[key]]
        ax.plot(steps, vals, alpha=0.4, label="raw")
        if args.smooth and args.smooth > 1 and len(vals) >= args.smooth:
            import numpy as np
            w = args.smooth
            sm = np.convolve(vals, np.ones(w) / w, mode="valid")
            sx = steps[w - 1:]
            ax.plot(sx, sm, lw=2.0, label=f"MA{w}")
        ax.set_title(title)
        ax.set_xlabel("env steps")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    for ax in axes[n:]:
        ax.axis("off")

    fig.suptitle(f"Training curves — {args.run_name}", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.97])

    out = Path(args.out) if args.out else run_dir / "training_curves.png"
    fig.savefig(out, dpi=130)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
