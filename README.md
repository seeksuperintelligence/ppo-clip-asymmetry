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
   moves the policy: KL per update differs by 3.5× between settings on
   Breakout and 2.6× on Asterix, and smaller steps alone would keep entropy
   higher.
3. So I held the update size equal. The effect is still there in both games.
4. The direction depends on step size. With a small learning rate both games
   follow the rule from the LLM papers from the start. With a large one,
   neither follows it on both bounds.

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
![asterix, plain ppo against kl matched](figures/asterix_matched.png)

The top row is entropy at the moment each run first reaches a fixed return (4
on Breakout, 6 on Asterix), so settings are compared at the same amount of
learning. The bottom row shows plain PPO's KL changing with the clip while the
matched runs sit on the target (0.003 on Breakout, 0.01 on Asterix, each a bit
under half of what the tightest setting does unmatched).

What holds in both games:

- The effect survives matching. On Breakout matching removes 40 to 50% of the
  spread between settings. On Asterix the spread is about as large with
  matching as without.
- A tighter `clip_high` keeps entropy higher.

What does not:

- `clip_low` goes opposite ways. Tighter means more entropy on Breakout and
  less on Asterix (0.19 nats at 0.05 against 0.53 at 0.3 at the end of the
  matched runs).

So in these runs neither game follows the LLM rule on both bounds. Each game
has 5 seeds here. Treat it as a first result.

## Step size decides

The grid does follow the LLM rule in both games, but only at the end of
training. The grid used a decaying learning rate and the control uses a
constant 1e-3. I checked three things.

1. I ran the control setup with the decaying rate. It ends the way the grid
   did, with the same ordering and close numbers. As the rate drops, entropy
   climbs again where `clip_low` is tight or `clip_high` is loose.
2. I looked at the mechanism sample by sample. For every gradient the clip
   kills, `entblock_low` and `entblock_high` record which way it would have
   pushed entropy. I guessed that with six actions the sign would come out
   flipped, and wrote that in the commit before running. I was wrong. Cutting
   each of 42 runs into ten pieces, the low clip removed pushes that lower
   entropy in all 420, and the high clip removed pushes that raise entropy in
   418. The mechanism from the LLM paper is there at six actions.
3. Then I predicted that a small constant learning rate would follow the rule
   from the start, and ran 2e-4. It does, in both games.

| final entropy, lr 2e-4 | `clip_low` 0.05 | 0.1 | 0.2 | 0.3 |
|---|---|---|---|---|
| breakout | 1.28 | 1.11 | 0.64 | 0.28 |
| asterix | 1.35 | 1.22 | 0.36 | 0.09 |

| final entropy, lr 2e-4 | `clip_high` 0.1 | 0.2 | 0.3 | 0.5 |
|---|---|---|---|---|
| breakout | 0.33 | 0.64 | 1.04 | 1.08 |
| asterix | 0.21 | 0.36 | 0.82 | 1.09 |

Nats, 3 seeds, the other bound held at 0.2. The ordering is already visible in
the first fifth of training.

The picture I have now: what the clip does to each sample is the same
everywhere. With small steps that adds up and you get the LLM rule. With large
steps the clip is also the thing limiting the update, a tighter bound on
either side mostly slows the policy down, and the rule is hidden or reversed.
LLM fine-tuning uses very small steps, which may be why the rule looks general
there. That last part is my reading. I have not run a language model.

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

- The control covers two games and 5 seeds each.
- The step size checks have 3 seeds per setting and no KL matching. At 2e-4
  a loose `clip_high` has the largest KL and the most entropy, so update size
  cannot explain that side. The `clip_low` side is still confounded there.
  These runs also learn slowly, with final returns between 4 and 12.
- On Breakout, entropy at the end of the control runs is too noisy to rank
  settings. Asterix is clean.
- `entblock_low` and `entblock_high` are first order and measured on the
  logits. They give a sign and a rough size.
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
