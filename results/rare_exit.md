# Does sharing lock agents onto the first, worse solution when good rewards are rare?

**Short answer: no more than plain PPO does.** PPO itself locks in: an agent that doesn't stumble on the
better exit in its first few hundred steps settles on the worse one and stays there. The current sharing
rule changed nothing measurable. The older, uncapped rule did the opposite of locking in: once any agent
found the better exit, it spread to the whole population. When the better exit was rare enough, no
method ever learned it, because nobody found it early enough.

## The maze

`envs/rare_exit`: a short exit worth 1.0 at the end of a bridge one cell wide over a drop, and a long
exit worth 0.4 along the whole bottom wall of a safe room. A wrong step on the bridge ends the episode
with nothing. The bridge's length sets how rare the good exit is for a random walker:

| Maze | Short exit (1.0) found by random play | Long exit (0.4) |
|---|---|---|
| bridge2 | 1 in 15 episodes | 1 in 5 |
| bridge3 | 1 in 56 | 1 in 5 |
| bridge4 | 1 in 215 | 1 in 5 |

## What was compared

Four agents per run, each with its own network and its own copy of the maze, 30,720 steps each, a PPO
update and a meeting every 256 steps, openness 0.2 (as in `scripts/train.py`), 10 seeds per cell. Seeds
are paired across arms, so each seed's agents are identical until the first meeting.

- `ppo`: no sharing.
- `share`: the current rule. Steps rated `max(0, return - V(s))`, the baseline filter on, 32 steps
  drawn in proportion to the rating for each of 8 imitation steps, openness scaling the step size.
- `share-old`: the earlier rule. The 32 moments with the largest absolute TD error, good or bad,
  reused for all 8 imitation steps, cloned through the PPO optimizer with openness on the loss.

"Settled" means the agent's greedy policy at the end of training.

## Results

| Maze | Arm | Agents settled on short exit (of 40) | Found short at least once | Of those, settled short | Final return |
|---|---|---|---|---|---|
| bridge2 | ppo | 21 | 34 | 21 | 0.72 |
| bridge2 | share | 24 | 35 | 24 | 0.76 |
| bridge2 | share-old | **40** | 40 | 40 | 0.95 |
| bridge3 | ppo | 4 | 11 | 4 | 0.46 |
| bridge3 | share | 5 | 13 | 5 | 0.48 |
| bridge3 | share-old | **20** | 23 | 20 | 0.68 |
| bridge4 | ppo | 0 | 6 | 0 | 0.40 |
| bridge4 | share | 0 | 6 | 0 | 0.40 |
| bridge4 | share-old | 0 | 6 | 0 | 0.40 |

Agents on the short exit, per seed (of 4):

| Maze | ppo | share | share-old |
|---|---|---|---|
| bridge2 | 2 2 2 3 2 1 3 0 3 3 | 2 2 2 4 2 0 4 0 4 4 | 4 4 4 4 4 4 4 4 4 4 |
| bridge3 | 0 1 0 1 0 1 0 0 1 0 | 0 1 0 1 0 2 0 0 1 0 | 0 4 0 4 0 4 4 0 4 0 |

Paired sign-flip tests over the 10 seeds (agents on the short exit per seed):

| Maze | share vs ppo | share-old vs ppo | share-old vs share |
|---|---|---|---|
| bridge2 | +0.3, p = 0.38 | +1.9, p = 0.002 | +1.6, p = 0.03 |
| bridge3 | +0.1, p = 1.0 | +1.6, p = 0.06 | +1.5, p = 0.06 |

- **Finding the good exit early is what decides it.** Under PPO, every agent that settled on the short
  exit had found it within its first 540 steps, about two updates in, and only about half of those early
  finders kept it. No agent that first found it later switched to it.
- **The current rule neither hurts nor helps.** It matched PPO within noise in both mazes where anyone
  learned the short exit.
- **The old rule spreads a find.** In every bridge3 seed where any agent found the short exit early, all
  four ended on it. It can't make finds happen: in the five bridge3 seeds with no early find, and in all of
  bridge4, everyone stayed on the long exit, as under PPO.

## Caveats

- One small maze, four agents, one openness and one training length.
- `share` and `share-old` differ in four ways (rating, how steps are drawn, reuse, and the optimizer with
  openness on the loss or the step size). This test can't say which one makes the old rule spread the
  good exit. The optimizer change is a likely suspect: [fix_ablation.md](fix_ablation.md) found that it
  slows copying at low openness.
- The old rule would spread a worse solution just as readily if that were what looked surprising. Here the
  short exit was always the bigger surprise once found.

    python experiments/rare_exit.py --seeds 10 --out results/rare_exit.json
