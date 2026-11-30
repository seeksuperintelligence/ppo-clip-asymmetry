"""Figures for the cross sweep: one bound moves, the other stays at 0.2.

    uv run python -m ppo.cross --runs free=runs/breakout-split matched=runs/breakout-klmatch \
        --out figures/breakout_cross.png --title "breakout"
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ppo.plot import INK, PALETTE, _recessive_axes, load_runs

# (metric, label, share of the run to average over, counted from the end)
ROWS = (
    ("entropy", "final entropy (nats)", 0.1),
    ("episodic_return", "final return", 0.1),
    ("kl", "kl per update (whole run)", 1.0),
)
ARMS = ((0, "clip_low  (clip_high = 0.2)"), (1, "clip_high  (clip_low = 0.2)"))


def per_seed(seed_rows, key, tail):
    # one number per seed, the mean over the last part of the run
    out = []
    for rows in seed_rows:
        vals = [
            r[key]
            for r in rows[-max(1, int(len(rows) * tail)) :]
            if r.get(key) is not None
        ]
        out.append(np.mean(vals) if vals else np.nan)
    return np.array(out)


def arm(cells, moving):
    # the cells on one arm of the cross, sorted by the bound that moves
    return sorted((k[moving], v) for k, v in cells.items() if k[1 - moving] == 0.2)


def cross_figure(conds, out, title):
    fig, axes = plt.subplots(
        len(ROWS), 2, figsize=(9.5, 3.1 * len(ROWS)), dpi=160, squeeze=False
    )
    for i, (key, label, tail) in enumerate(ROWS):
        for j, (moving, name) in enumerate(ARMS):
            ax = axes[i][j]
            for c, (cond, cells) in enumerate(conds.items()):
                pts = [(x, per_seed(rows, key, tail)) for x, rows in arm(cells, moving)]
                pts = [(x, v) for x, v in pts if not np.isnan(v).all()]
                if not pts:
                    continue
                xs = [x for x, _ in pts]
                # every seed as a dot, then the mean with sd bars on top
                for x, v in pts:
                    ax.scatter(
                        [x] * len(v), v, s=10, color=PALETTE[c], alpha=0.3, linewidths=0
                    )
                ax.errorbar(
                    xs,
                    [np.nanmean(v) for _, v in pts],
                    yerr=[np.nanstd(v) for _, v in pts],
                    color=PALETTE[c],
                    marker="o",
                    markersize=5,
                    linewidth=2,
                    capsize=3,
                    label=cond,
                )
            if key == "kl":
                ax.set_yscale("log")
            ax.set_xlabel(name, fontsize=10, color=INK)
            ax.set_ylabel(label, fontsize=10, color=INK)
            _recessive_axes(ax)
    axes[0][0].legend(fontsize=9, frameon=False)
    fig.suptitle(title, fontsize=13, color=INK)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--runs", nargs="+", required=True, help="name=path, one per condition"
    )
    p.add_argument("--out", required=True)
    p.add_argument("--title", default="")
    args = p.parse_args()
    conds = {}
    for item in args.runs:
        name, path = item.split("=", 1)
        conds[name] = load_runs(Path(path))
    cross_figure(conds, args.out, args.title)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
