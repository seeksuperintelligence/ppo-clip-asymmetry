# ppo-clip-asymmetry

[![tests](https://github.com/seeksuperintelligence/ppo-clip-asymmetry/actions/workflows/tests.yml/badge.svg)](https://github.com/seeksuperintelligence/ppo-clip-asymmetry/actions/workflows/tests.yml)

PPO keeps each update small by clipping the probability ratio to a range
around 1, usually 0.8 to 1.2. In 2025, [Park et al.](https://arxiv.org/abs/2509.26114)
showed that in RL for language models the two ends of that range do different
jobs: a tighter lower bound raises policy entropy and a tighter upper bound
lowers it. [DAPO](https://arxiv.org/abs/2503.14476) uses separate lower and
upper bounds to train reasoning models. Both papers work with about 100,000
possible actions.

I wanted to know if the same thing shows up in small classic RL, which is
where PPO came from. This repo is PPO written from scratch with the two bounds
as separate knobs, no entropy bonus, and about 1,200 runs on MinAtar, where
there are six actions.

$$L(\theta) = \mathbb{E}\left[ \min\!\big( r_t A_t,\ \mathrm{clip}(r_t,\ 1-\epsilon_{low},\ 1+\epsilon_{high})\, A_t \big) \right]$$

## What I found

1. The clip bounds do move entropy with six actions.
2. Comparing clip settings directly has a confound. The bounds also set how
   far each update moves the policy. KL per update differs by 2.2× to 4.9×
   between settings, depending on the game, and smaller steps alone keep
   entropy higher.
3. So I held the update size equal. The bounds still move entropy in all
   four games.
4. Which way it goes depends on the learning rate. At 1e-4 and 2e-4 the two
   games I swept follow the rule from the LLM papers on both bounds. At 1e-3 a
   tighter `clip_low` ends with less entropy in three of four games, which is
   the opposite.
5. Sample by sample, the mechanism from the LLM paper is there at six
   actions. I can't yet explain why the trained policy goes the other way at
   the larger learning rates.

## The grid

A 4×4 grid of (`clip_low`, `clip_high`), 5 seeds, 3M steps, four games: 320
runs with a learning rate that decays to zero. In the GIF below, the two runs
share a seed and differ only in their clip bounds.

![entropy comparison](figures/entropy_comparison.gif)

![breakout heatmap](figures/breakout_heatmap.png)

At the end of training a tighter `clip_low` or a looser `clip_high` has more
entropy on Breakout, Space Invaders and Asterix, which is the LLM rule. Freeway
shows no pattern. Return does not follow entropy in any consistent way: more
entropy helps on Breakout, hurts on Asterix and changes nothing on Space
Invaders.

The third panel of the heatmap shows the problem. KL per update changes across
the grid too.

## The control

The clip switches a sample's gradient off only when the ratio is out of range
and the advantage would push it further out. Fewer live samples means a
smaller update, so a tight bound could be keeping entropy high just by slowing
the policy down.

To separate the two, I gave the policy and the value function their own
networks and kept the learning rate at 1e-3. After each PPO update I shrink
the policy step along its own direction until the exact KL from the old policy
hits a target. The clip still picks the direction, and every setting moves the
same distance. I vary one bound at a time and leave the other at 0.2.

![breakout, plain ppo against kl matched](figures/breakout_matched.png)

The top row is entropy at the moment each run first reaches return 4, so
settings are compared at the same amount of learning. The bottom row shows
plain PPO's KL changing with the clip while the matched runs sit on the
target. On Breakout matching removes about 40% of the spread between settings
and the rest stays. The same figure for
[Asterix](figures/asterix_cross.png),
[Space Invaders](figures/space_invaders_cross.png) and
[Freeway](figures/freeway_cross.png).

Final entropy in nats with KL matched:

| | `clip_low` 0.05 | 0.1 | 0.2 | 0.3 | `clip_high` 0.1 | 0.2 | 0.3 | 0.5 |
|---|---|---|---|---|---|---|---|---|
| breakout | 0.57 | 0.72 | 1.00 | 0.66 | 0.94 | 1.00 | 0.98 | 1.02 |
| asterix | 0.20 | 0.31 | 0.46 | 0.53 | 0.73 | 0.46 | 0.42 | 0.44 |
| space_invaders | 0.10 | 0.18 | 0.31 | 0.42 | 0.48 | 0.31 | 0.35 | 0.44 |
| freeway | 0.06 | 0.22 | 0.54 | 0.70 | 0.88 | 0.54 | 0.43 | 0.40 |

On Asterix, Space Invaders and Freeway a tighter `clip_low` ends with less
entropy. That is the reverse of the LLM rule, and it is there with or without
matching.
A tighter `clip_high` ends with more entropy on Asterix and Freeway, also the
reverse. On Breakout, at equal return a tighter bound on either side has more
entropy, and by the end its settings have learned very different amounts
(returns from 8 to 17), so its row is hard to read.

## The learning rate decides

The grid followed the LLM rule and the control mostly does the opposite. The
grid's learning rate decays and the control's stays at 1e-3, so I swept the
learning rate: plain PPO, constant rate, same seven clip settings.

![asterix learning rate sweep](figures/asterix_lr.png)
![breakout learning rate sweep](figures/breakout_lr.png)

Light lines are small learning rates. At 1e-4 and 2e-4 both games follow the
LLM rule on both bounds. Asterix is nearly flat at 5e-4 and reversed from 1e-3
up. Breakout drifts the same way but later: `clip_low` is mixed at 1e-3 and
reversed at 2e-3, and `clip_high` never reverses.

Three more checks:

- I repeated 2e-4 with KL matched. Both games still follow the rule on both
  bounds, at the end of training and at equal return.

  | KL matched, lr 2e-4 | `clip_low` 0.05 | 0.1 | 0.2 | 0.3 | `clip_high` 0.1 | 0.2 | 0.3 | 0.5 |
  |---|---|---|---|---|---|---|---|---|
  | breakout | 1.25 | 1.17 | 1.00 | 0.23 | 0.22 | 1.00 | 1.13 | 1.19 |
  | asterix | 1.39 | 1.27 | 0.65 | 0.29 | 0.26 | 0.65 | 1.00 | 1.25 |

- I ran the control setup with the decaying rate. It ends the way the grid
  did, with the same ordering and close numbers.
- I looked at the mechanism sample by sample. For every gradient the clip
  kills, `entblock_low` and `entblock_high` record which way it would have
  pushed entropy. I guessed that with six actions the sign would come out
  flipped, and wrote that in the commit before running. I was wrong. I cut
  each of 42 runs into ten pieces. In all 420 the low clip removed pushes that
  lower entropy, and in 418 the high clip removed pushes that raise entropy.

That last measurement was taken at 1e-3, where the trained policy goes the
other way. So what the clip does to one update and what it does over a whole
run are different things when the learning rate is large, and I don't know
the reason yet. LLM fine-tuning uses very small steps, which may be why the
rule looks general there, but that is a guess and I have not run a language
model.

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
uv run python -m ppo.cross --runs "plain ppo=runs/breakout-split" \
    "kl matched=runs/breakout-klmatch" --out figures/breakout_cross.png --levels 4
```

For another learning rate add `--lr 0.0002` to the sweep.

## Files

| file | what it is |
|---|---|
| `ppo/core.py` | the whole algorithm: GAE, rollout, the split-clip update, the KL pull-back |
| `ppo/envs.py` | small vectorized wrapper for classic control and MinAtar |
| `ppo/train.py`, `ppo/sweep.py` | one run, and many runs in parallel |
| `ppo/plot.py`, `ppo/cross.py`, `ppo/render.py` | heatmaps, the control figures, the GIF |
| `walkthrough.ipynb` | the objective drawn step by step, with small live runs |
| `tests/` | GAE against hand-computed values, which samples the clip kills, the pull-back landing on its target, determinism |

## Choices that matter

- `ent_coef = 0` everywhere, so no entropy difference can come from a bonus.
- The clip has to fire. With the usual 4 epochs and lr 2.5e-4, under 0.3% of
  samples leave the clip range on MinAtar and the bounds do nothing. I use 8
  epochs.
- Each KL target is a bit under half the KL per update of the tightest
  setting without matching: 0.003 on Breakout, 0.01 on Asterix, 0.0071 on Space Invaders,
  0.0045 on Freeway, and about 0.001 at lr 2e-4.
- Time-limit endings bootstrap from the value of the last state. They are not
  treated as terminal.

## Limits

- Seeds: 10 for the Breakout and Asterix control, 5 for everything else, 3 for
  the decaying-rate and sample-by-sample checks.
- The learning rate sweep is plain PPO, so update size varies inside it. Only
  2e-4 has a KL matched version.
- Small learning rates learn less in 3M steps. Breakout ends near return 5 at
  1e-4 and between 16 and 23 at 2e-3.
- `entblock_low` and `entblock_high` are first order and measured on the
  logits. They give a sign and a rough size.
- MinAtar only, six actions. The entropy ceiling is ln 6, about 1.79 nats.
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
