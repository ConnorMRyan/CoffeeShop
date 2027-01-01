# Which sharing fix did the work?

[sharing_checks.md](sharing_checks.md) changed several things at once, and blind agents went from 0%
to 98% in the needle maze. This page switches each change on and off by itself.

**Short answer: how steps are picked, and nothing else.** The new picking rule alone takes success
from 0% to 98%. Counting age in eviction made no difference here. The optimizer fix made openness a real
dial, which *slows* learning at low openness. Neither helped without the new picking.

Inside the new rule, the score is what matters. It can work through which steps are drawn or through
which steps a full buffer keeps. Either one is enough, as long as the draw isn't always the top 32.

## What was compared

One scripted agent (the oracle) always plays the right moves and never learns. Three blind agents
start from scratch, each with its own network of the same size in every arm. None could find the
exit alone.

| Fix | Before | After |
|---|---|---|
| Picking | The 32 most surprising moments (largest absolute TD error), reused 8 times | 32 steps drawn in proportion to the new score, redrawn for each imitation step |
| Optimizer | Openness scales the imitation loss, stepped through PPO's Adam | A separate Adam, with openness scaling its learning rate |
| Eviction | A full buffer drops the lowest original priority | Age counts too |

**The new score** of a step is `max(0, G - V(s))`. `G` is the discounted reward (0.99 per step) the
agent collected from that step to the end of its episode. `V(s)` is what the mediator's critic
expected from there. So it is a one-sided Monte Carlo advantage, not an episode-success mask. If a
batch or time limit cuts an episode short, the critic's estimate fills in the rest. Drawing also
discounts a score by its age. What gets shared is still single steps, not whole routes.

*Results on this page use a copying rate of 0.001. The default is now 0.004, which takes openness 0.2
from 2% to 98%: see [openness.md](openness.md).*

**Openness** sets how strongly an agent copies. After the optimizer fix it multiplies the learning
rate of each imitation step (0.001 at openness 1).

Every arm has the same 10 seeds, 10,240 steps per agent, 40 meetings and 320 imitation steps per agent.
Each imitation step uses 32 examples, except under the old picking with everyone's steps shared,
which uses 128, because it shares all four agents' moves at a moment together.

Success is the exact chance of a blind agent reaching the exit, averaged over the three. `oracle`
shares only the oracle's steps, and `all` shares everyone's.

## 1. Each fix on and off

| Fixes on | oracle, 0.8 | all, 0.8 | oracle, 0.2 | all, 0.2 |
|---|---|---|---|---|
| None | 0% | 0% | 0% | 0% |
| Eviction | 0% | 0% | 0% | 0% |
| Optimizer | 0% | 0% | 0% | 0% |
| Optimizer and eviction | 0% | 0% | 0% | 0% |
| **Picking** | **98.5%** | **98.5%** | **97.9%** | **98.0%** |
| Picking and eviction | 98.5% | 98.6% | 98.0% | 97.9% |
| Picking and optimizer | 98.0% | 97.6% | 5.3% | 0.4% |
| All three (today's code) | 98.0% | 97.9% | 3.8% | 1.9% |

The column heads give whose steps are shared, and the openness. At 0.8 with the new picking, every
seed landed between 96% and 99%. At 0.2 with the optimizer fix, most seeds were still near 0%, and the
best reached 33%.

Without the optimizer fix, openness 0.2 and 0.8 give almost the same result. That is the Adam problem
showing up in training: the setting did very little.

This tests only whether *age* counts in eviction, and it may still matter in a world that changes. Here
an old correct move is as good as a new one. Evicting by *score* is another matter: see section 2.

## 2. Three ways to pick, all else equal

Eviction and optimizer fixed, openness 0.8, 32 examples per step:

| Everyone's steps shared | Mean | Each seed |
|---|---|---|
| Most surprising | 0% | 0 0 0 0 0 0 0 0 0 0 |
| Random | 69% | 63 77 53 84 74 60 78 90 67 47 |
| New rule | 98% | 98 98 98 98 98 97 98 98 98 98 |

| Only the oracle's steps shared | Mean | Each seed |
|---|---|---|
| Most surprising | 0% | 0 0 0 0 0 0 0 0 0 0 |
| Random | 98% | 98 98 98 98 98 93 98 98 98 98 |
| New rule | 98% | 98 98 98 98 98 98 98 98 97 98 |

The first round's 56% for random came from the older code and 3 seeds. Use 69% next to the 98%.

With only the oracle's steps, random does as well as the new rule, so this case shows only that
"most surprising" was a bad choice. All 32 of its picks were copies of the exit step. The new rule
earns its place when there are bad steps to avoid.

### What inside the new rule matters

| Score | 32 drawn | oracle | all |
|---|---|---|---|
| Surprise | Top 32 | 0% | 0% |
| Surprise | In proportion | 96% | 0% |
| New score | Top 32 | 30% (0% to 87%) | 0% |
| New score | In proportion | 98% | 98% (97% to 98%) |
| New score | Uniformly at random | 98% | 96% (85% to 98%) |
| New score, same 32 reused 8 times | In proportion | 98% | 98% |

- **The score is essential once bad steps are in the pool.** Surprise can't tell good news from bad.
  With everyone sharing, only about two thirds of what it copied in the last meeting was right,
  against all of it for the new score.
- **Drawing in proportion isn't essential.** Uniform draws did nearly as well, though two of ten seeds
  lagged (85% and 92%).
- **Always taking the top 32 fails,** whatever the score. It gives too little variety.
- Redrawing for each imitation step made no difference.

### Why uniform draws work: the buffer filters too

With uniform draws, the score still decides what a full buffer throws away. The buffer holds 5,000
steps and everyone together adds about 41,000, so mostly good steps are left. To check, these runs
raise the capacity so that nothing is evicted. Everyone's steps are shared:

| New score used for | 15 steps | 30 steps |
|---|---|---|
| Keeping and drawing (today's code) | 98% | 94% |
| Drawing only, nothing evicted | 98% | 93% |
| Keeping only, uniform draws | 96% | 94% |
| Keeping only, uniform draws, age ignored in eviction | 98% | 93% |
| Neither: uniform draws, nothing evicted | 19% (10% to 25%) | 0% (0% to 4%) |

The score has to act somewhere, and either place is enough. Whether eviction counts age still makes
no difference. Filtering through the buffer needs the buffer to fill up, so drawing by score is the
safer of the two. The 30-step column uses ten random paths, as in section 3.

"Random" in the first tables of this section and in section 3 uses no score at all: uniform draws from
the newest 5,000 steps.

*Corrected: an earlier version said drawing in proportion was essential, and left out the
uniform-draw row, which had been run.*

## 3. Other mazes

Ten random paths for each length, on an 8x8 grid, everyone's steps shared, openness 0.8:

| Path length | Old code | Random | New picking only | All three fixes |
|---|---|---|---|---|
| 8 | 8% (0 to 47) | 99% (97 to 99) | 99% | 99% |
| 15 | 0% | 74% (45 to 92) | 99% | 98% (95 to 99) |
| 30 | 0% | 1% (0 to 4) | 96% | 94% (87 to 96) |

The result isn't special to one path, and the new rule's lead over random grows with length. On short
paths the old code sometimes got partway: 42% on average with only the oracle's steps.

## 4. When a wrong step doesn't end the episode

Here a wrong step moves the agent back one cell, and the episode ends after 120 steps. Winning
episodes can now contain mistakes, and the new score may give those some credit.

| Everyone's steps shared | Reaches the exit | Without a single mistake |
|---|---|---|
| 15 steps, most surprising | 3% (0 to 27) | 0% |
| 15 steps, random | 100% | 90% |
| 15 steps, new rule | 100% | 96% |
| 30 steps, random | 97% (73 to 100) | 12% (1 to 39) |
| 30 steps, new rule | 100% | 88% (85 to 93) |

The new rule still works, so it doesn't depend on mistakes ending the episode. Its lead over random is
smaller if only reaching the exit counts. It gets there sooner: agents passed 50% after about 2,500
steps against 5,000 for random on the 15-step path.

## 5. The Adam problem on its own

`experiments/adam_openness.py` shows it with a linear classifier and nothing from CoffeeShop.
Distance the weights moved, for a weight of 0.05 and of 1 on the loss:

| | Steps | 0.05 | 1 | Ratio |
|---|---|---|---|---|
| SGD, weight on the loss | 1 | 0.00001 | 0.00029 | 20 |
| Adam, weight on the loss | 1 | 0.00632 | 0.00632 | 1 |
| Adam, weight on the loss | 500 | 1.23022 | 1.23022 | 1 |
| Adam, weight on the learning rate | 1 | 0.00032 | 0.00632 | 20 |

Adam divides each step by the recent size of the gradient, so a constant factor cancels. This is
expected from how Adam works. It is complete only when the weighted loss is all the optimizer sees.
With a second, unweighted loss sharing the optimizer, the weight still does something: at 0.05 the
copied loss fell about 40% to 50% as far as at 1, where a true dial would give far less.

It doesn't explain the jump from 0% to 98%. Section 1 shows that comes from picking.

## Limits

- This is a diagnosis of one bug in toy mazes, not a general result about surprise-based replay.
  Prioritized replay normally draws in proportion too, rather than always taking the top.
- Blind agents learn from a scripted expert hidden in the shared pool. At first this is filtering out
  other agents' noise, not peers teaching each other. Once they improve, their own good steps get
  shared too: about half of what was copied over a run came from the blind agents.
- Rewards are honest and the moves that work never change.

## Run it

```bash
A="python experiments/fix_ablation.py"
$A --study fixes --omegas 0.8 0.2                 # 320 runs, about 25 minutes on 4 cores
$A --study picking                                # 180 runs, about 15 minutes
$A --study layouts                                # 300 runs, about 26 minutes
$A --study rules --on-mistake back                # 80 runs, about 7 minutes
$A --study rules --omegas 0.2                     # 80 runs, about 7 minutes
$A --study layouts --lengths 30 --scenarios all --on-mistake back \
   --arms none random picking+optimizer+eviction  # 30 runs, about 3 minutes
$A --study buffer --scenarios all                 # 60 runs, about 6 minutes
$A --study buffer --scenarios all --lengths 30    # 60 runs, about 6 minutes
python experiments/adam_openness.py               # seconds
```

With no fixes and with all three, the first two seeds match the two earlier rounds exactly. Every run is in
[fix_ablation.json](fix_ablation.json).
