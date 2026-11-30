# ppo-clip-asymmetry

[![tests](https://github.com/krrpranav/ppo-clip-asymmetry/actions/workflows/tests.yml/badge.svg)](https://github.com/krrpranav/ppo-clip-asymmetry/actions/workflows/tests.yml)

PPO keeps each update small by clipping the probability ratio to a range
around 1, usually 0.8 to 1.2. In 2025, [Park et al.](https://arxiv.org/abs/2509.26114)
showed that in RL for language models the two ends of that range do different
jobs: a tighter lower bound raises policy entropy and a tighter upper bound
lowers it. [DAPO](https://arxiv.org/abs/2503.14476) uses this to train
reasoning models. Both papers work with about 100,000 possible actions.

I wanted to know if the same thing shows up in small classic RL, which is
where PPO came from. This repo is PPO written from scratch with the two bounds
as separate knobs, no entropy bonus, and a grid of runs on MinAtar, where
there are six actions.

$$L(\theta) = \mathbb{E}\left[ \min\!\big( r_t A_t,\ \mathrm{clip}(r_t,\ 1-\epsilon_{low},\ 1+\epsilon_{high})\, A_t \big) \right]$$

## What I found

1. The clip bounds do move entropy with six actions. In three of four games,
   a tighter `clip_low` or a looser `clip_high` ends training with a more
   spread-out policy.
2. That comparison has a confound. The bounds also set how far each update
   moves the policy: on Breakout, KL per update differs by 3.5× between
   settings, and smaller steps alone would keep entropy higher.
3. So I held the update size equal. The bounds still change entropy early in
   training, but 40 to 50% of the raw effect goes away.

## The grid

A 4×4 grid of (`clip_low`, `clip_high`), 5 seeds, 3M steps, four games: 320
runs. Below, the two runs share a seed and differ only in their clip bounds.

![entropy comparison](figures/entropy_comparison.gif)

| game | entropy vs clip bounds | more entropy, more return? |
|---|---|---|
| breakout | monotone on both axes (0.30 to 1.23 nats) | yes |
| space_invaders | monotone within the seed bands | no effect |
| asterix | monotone except two dips at the tight bounds | less return |
| freeway | no pattern, seeds split into two groups | unstable |

Freeway is the only game with sparse reward, and the pattern is gone there. My
guess is that useful advantages are too rare for the clip to act on, but I
have not tested that. Return does not follow entropy in any consistent way
across games.

![breakout heatmap](figures/breakout_heatmap.png)

## The control

The clip switches a sample's gradient off only when the ratio is out of range
and the advantage would push it further out. Fewer live samples means a
smaller update, so a tight bound could be keeping entropy high just by slowing
the policy down.

To separate the two, I gave the policy and the value function their own
networks. After each PPO update I shrink the policy step along its own
direction until the exact KL from the old policy is 0.003. The clip still
picks the direction, and every setting moves the same distance.

![breakout, plain ppo against kl matched](figures/breakout_matched.png)

The top row is entropy at the moment each run first reaches a return of 4, so
settings are compared at the same amount of learning. The bottom row shows
plain PPO's KL changing with the clip while the matched runs sit on the target.

- A tighter bound on either side keeps entropy higher, with or without
  matching.
- Matching removes about 40% of the spread along `clip_low` (0.22 to 0.13
  nats) and about 50% along `clip_high` (0.18 to 0.09).
- At equal update size, a tighter `clip_low` also learned Breakout faster:
  final return 17.2 at 0.05 against 8.7 at 0.3.

One thing I can't explain yet. Early in training a tight `clip_high` has more
entropy, but in the grid it finishes with less. The grid's own runs show the
same flip when I read them at return 4, so the sign of the `clip_high` effect
changes during training.

This is one game with 5 seeds. Treat it as a first result.

## Run it

```bash
uv sync
uv run python -m pytest

# one run
uv run python -m ppo.train --env minatar/breakout --clip-low 0.05 --clip-high 0.5

# the grid (overnight on a laptop, safe to stop and restart)
uv run python -m ppo.sweep --env minatar/breakout --out runs/breakout-grid
uv run python -m ppo.plot --runs runs/breakout-grid --out figures --prefix breakout

# the control (a few hours each)
uv run python -m ppo.sweep --env minatar/breakout --cross --split-nets --no-anneal-lr \
    --out runs/breakout-split
uv run python -m ppo.sweep --env minatar/breakout --cross --split-nets --no-anneal-lr \
    --kl-target 0.003 --out runs/breakout-klmatch
uv run python -m ppo.cross --runs free=runs/breakout-split matched=runs/breakout-klmatch \
    --out figures/breakout_cross.png --levels 4
```

## Files

| file | what it is |
|---|---|
| `ppo/core.py` | the whole algorithm: GAE, rollout, the split-clip update, the KL pull-back |
| `ppo/envs.py` | small vectorized wrapper for classic control and MinAtar |
| `ppo/train.py`, `ppo/sweep.py` | one run, and many runs in parallel |
| `ppo/plot.py`, `ppo/cross.py`, `ppo/render.py` | heatmaps, the control figure, the GIF |
| `walkthrough.ipynb` | the objective drawn step by step, with small live runs |
| `tests/` | GAE against hand-computed values, which samples the clip kills, the pull-back landing on its target, determinism |

## Choices that matter

- `ent_coef = 0` everywhere, so no entropy difference can come from a bonus.
- The clip has to fire. With the usual 4 epochs and lr 2.5e-4, under 0.3% of
  samples leave the clip range on MinAtar and the bounds do nothing. I use 8
  epochs and lr 1e-3, which clips about 2% per side and also learns faster.
- Time-limit endings bootstrap from the value of the last state. They are not
  treated as terminal.

## Limits

- The control covers one game and 5 seeds so far.
- The control runs use separate networks and a constant learning rate. The
  grid used a shared trunk and a decaying rate. In the control setup, entropy
  at the end of training is too noisy to rank settings, and I don't know yet
  which of the two changes is responsible.
- MinAtar's entropy ceiling is ln 6, about 1.79 nats. Everything here happens
  under that.
- One environment family and one training regime.
- This is my own reimplementation.

## References

Park et al., *Clip-Low Increases Entropy and Clip-High Decreases Entropy in RL of LLMs*, [2509.26114](https://arxiv.org/abs/2509.26114) ·
DAPO, [2503.14476](https://arxiv.org/abs/2503.14476) ·
DPPO, [2602.04879](https://arxiv.org/abs/2602.04879) ·
PPO, [1707.06347](https://arxiv.org/abs/1707.06347) ·
GAE, [1506.02438](https://arxiv.org/abs/1506.02438) ·
Engstrom et al., [2005.12729](https://arxiv.org/abs/2005.12729) ·
Andrychowicz et al., [2006.05990](https://arxiv.org/abs/2006.05990) ·
MinAtar, [1903.03176](https://arxiv.org/abs/1903.03176)
