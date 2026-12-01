"""Figures for the cross sweep: one bound moves, the other stays at 0.2.

    uv run python -m ppo.cross --runs free=runs/breakout-split matched=runs/breakout-klmatch \
        --out figures/breakout_cross.png --title "breakout" --levels 4 8
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ppo.plot import INK, PALETTE, _recessive_axes, load_runs

# name: (label, what to pull out of the seeds of one cell, log axis or not)
ROWS = {
    "entropy": (
        "final entropy (nats)",
        lambda rows: per_seed(rows, "entropy", 0.1),
        False,
    ),
    "return": (
        "final return",
        lambda rows: per_seed(rows, "episodic_return", 0.1),
        False,
    ),
    "kl": ("kl per update (whole run)", lambda rows: per_seed(rows, "kl", 1.0), True),
}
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


def smooth(x, w=15):
    # mean of the last w points, None counts as missing
    x = np.array([np.nan if v is None else v for v in x], float)
    return np.array([np.nanmean(x[max(0, i - w + 1) : i + 1]) for i in range(len(x))])


def at_return(seed_rows, level):
    # entropy of each seed at the first update where its return gets to level
    # a tight clip can look low on entropy only because it learned more
    # so compare cells at the same return, seeds that never get there are nan
    out = []
    for rows in seed_rows:
        ret = smooth([r["episodic_return"] for r in rows])
        ent = smooth([r["entropy"] for r in rows])
        hit = np.where(ret >= level)[0]
        out.append(ent[hit[0]] if len(hit) else np.nan)
    return np.array(out)


def arm(cells, moving):
    # the cells on one arm of the cross, sorted by the bound that moves
    return sorted((k[moving], v) for k, v in cells.items() if k[1 - moving] == 0.2)


def cross_figure(conds, out, title, levels=(), rows=tuple(ROWS), ramp=False):
    # one row of panels per level, then the end of run rows that were asked for
    rows_ = tuple(
        (f"entropy at return {lv:g}", lambda rows, lv=lv: at_return(rows, lv), False)
        for lv in levels
    )
    rows_ += tuple(ROWS[r] for r in rows)
    # ramp is for conditions that have an order, like learning rates, light to dark
    colors = plt.cm.Blues(np.linspace(0.35, 1, len(conds))) if ramp else PALETTE
    fig, axes = plt.subplots(
        len(rows_), 2, figsize=(9.5, 3.1 * len(rows_)), dpi=160, squeeze=False
    )
    for i, (label, pick, log) in enumerate(rows_):
        for j, (moving, name) in enumerate(ARMS):
            ax = axes[i][j]
            for c, (cond, cells) in enumerate(conds.items()):
                pts = [(x, pick(rows)) for x, rows in arm(cells, moving)]
                pts = [(x, v) for x, v in pts if not np.isnan(v).all()]
                if not pts:
                    continue
                xs = [x for x, _ in pts]
                # every seed as a dot, then the mean with sd bars on top
                for x, v in pts:
                    ax.scatter(
                        [x] * len(v), v, s=10, color=colors[c], alpha=0.3, linewidths=0
                    )
                ax.errorbar(
                    xs,
                    [np.nanmean(v) for _, v in pts],
                    yerr=[np.nanstd(v) for _, v in pts],
                    color=colors[c],
                    marker="o",
                    markersize=5,
                    linewidth=2,
                    capsize=3,
                    label=cond,
                )
            if log:
                ax.set_yscale("log")
            ax.set_xlabel(name, fontsize=10, color=INK)
            ax.set_ylabel(label, fontsize=10, color=INK)
            _recessive_axes(ax)
    fig.suptitle(title, fontsize=13, color=INK)
    if len(conds) > 2:
        # too many lines to fit a legend inside a panel, put it in a row on top
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        fig.legend(
            *axes[0][0].get_legend_handles_labels(),
            ncols=len(conds),
            fontsize=9,
            frameon=False,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.95),
        )
    else:
        axes[0][0].legend(fontsize=9, frameon=False)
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
    p.add_argument(
        "--levels", type=float, nargs="*", default=[], help="returns to compare at"
    )
    p.add_argument(
        "--rows",
        nargs="*",
        default=list(ROWS),
        choices=list(ROWS),
        help="end of run rows",
    )
    p.add_argument("--ramp", action="store_true", help="one hue, light to dark")
    args = p.parse_args()
    conds = {}
    for item in args.runs:
        name, path = item.split("=", 1)
        conds[name] = load_runs(Path(path))
    cross_figure(conds, args.out, args.title, args.levels, args.rows, args.ramp)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
