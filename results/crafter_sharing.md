# Does sharing help in Crafter?

**No. It hurt.** Four agents that shared scored 3.71 over a million steps each, against 4.87 for agents that made
the same extra updates from their own experience, and 5.05 for agents that did neither. All five sharing runs
scored lower than all ten others.

![Crafter score during training](crafter_sharing.png)

## Setup

Each run has four agents, and each agent plays its own Crafter worlds for a million steps with its own PPO network.
There are five seeds of three groups:

- **sharing** copies the best-rated steps of everyone's experience, with CoffeeShop's defaults: openness 0.2, and 8 copying updates per meeting.
- **own** makes the same number of updates, with steps picked the same way, but only from the agent's own experience.
- **none** makes no extra updates.

The score is [Crafter's own](https://arxiv.org/abs/2109.06780), which is the geometric mean of how often each of the 22
achievements is unlocked per episode. The main measure, the score over the whole run with all four agents
together, and the main comparison, sharing against own, were written into the script before the first run. The
paper reports 1.6 for random play and 4.6 for PPO after a million steps, so the agents that didn't share did about as
well as a standard PPO agent.

## Results

**Whole run (main measure), Crafter score**

| Group | Each seed | Mean |
|---|---|---|
| sharing | 3.65, 3.82, 3.62, 3.72, 3.75 | 3.71 |
| own | 4.72, 5.19, 4.93, 4.67, 4.82 | 4.87 |
| none | 4.99, 5.33, 5.01, 4.96, 4.94 | 5.05 |

| Comparison | Difference | 95% interval | p |
|---|---|---|---|
| sharing minus own | -1.15 | -1.34 to -0.99 | 0.008 |
| sharing minus none | -1.34 | -1.49 to -1.22 | 0.008 |
| own minus none | -0.18 | -0.39 to +0.02 | 0.159 |

**First quarter, Crafter score**

| Group | Each seed | Mean |
|---|---|---|
| sharing | 3.40, 3.19, 3.39, 3.44, 3.43 | 3.37 |
| own | 3.44, 3.38, 3.33, 3.29, 3.19 | 3.33 |
| none | 3.32, 3.48, 3.41, 3.66, 3.30 | 3.43 |

| Comparison | Difference | 95% interval | p |
|---|---|---|---|
| sharing minus own | +0.04 | -0.07 to +0.15 | 0.468 |
| sharing minus none | -0.06 | -0.22 to +0.07 | 0.484 |
| own minus none | -0.11 | -0.25 to +0.02 | 0.222 |

**Last 10%, Crafter score**

| Group | Each seed | Mean |
|---|---|---|
| sharing | 4.02, 4.14, 4.13, 3.88, 4.08 | 4.05 |
| own | 5.69, 6.47, 6.18, 5.77, 5.60 | 5.94 |
| none | 6.30, 6.55, 5.97, 5.89, 5.96 | 6.14 |

| Comparison | Difference | 95% interval | p |
|---|---|---|---|
| sharing minus own | -1.89 | -2.20 to -1.61 | 0.008 |
| sharing minus none | -2.08 | -2.34 to -1.86 | 0.008 |
| own minus none | -0.19 | -0.55 to +0.18 | 0.381 |

**How often each achievement was unlocked in the last 10%**

| Achievement | sharing | own | none |
|---|---|---|---|
| collect coal | 0.2% | 0.5% | 0.5% |
| collect diamond | 0.0% | 0.0% | 0.0% |
| collect drink | 31.9% | 29.4% | 28.0% |
| collect iron | 0.0% | 0.0% | 0.0% |
| collect sapling | 85.6% | 84.0% | 75.7% |
| collect stone | 1.4% | 3.7% | 4.5% |
| collect wood | 70.2% | 84.1% | 86.8% |
| defeat skeleton | 0.3% | 1.5% | 1.3% |
| defeat zombie | 2.8% | 11.4% | 11.5% |
| eat cow | 8.3% | 42.7% | 44.5% |
| eat plant | 0.0% | 0.0% | 0.0% |
| make iron pickaxe | 0.0% | 0.0% | 0.0% |
| make iron sword | 0.0% | 0.0% | 0.0% |
| make stone pickaxe | 0.0% | 0.1% | 0.1% |
| make stone sword | 0.0% | 0.1% | 0.1% |
| make wood pickaxe | 10.8% | 25.4% | 29.5% |
| make wood sword | 10.3% | 26.6% | 29.5% |
| place furnace | 0.1% | 0.2% | 0.2% |
| place plant | 82.0% | 82.0% | 75.2% |
| place stone | 0.9% | 2.2% | 3.1% |
| place table | 47.2% | 70.6% | 74.2% |
| wake up | 92.5% | 90.6% | 93.6% |

With five runs against five, 0.008 is the smallest p value this test can give. The p values aren't adjusted for the number of comparisons.

The groups were level in the first quarter. After that, agents that shared barely improved, while the others kept
going. At the end, agents that shared ate a cow in 8% of episodes, against 43 to 45% for the others. They were no worse at
collecting saplings or drinking.

## Why, as far as we can tell

These checks were chosen after seeing the scores. All four agents of each finished run were shown the same
screens, and asked what they would do. Entropy says how undecided an agent is, where 2.83 would be picking any of the 17
actions at random. Disagreement is the average distance between two agents' choices, from 0 to 1. The copying
loss says how unlikely an agent found the actions it was told to copy.

| Group | Entropy | Disagreement | Copying loss, last quarter |
|---|---|---|---|
| sharing | 2.49 (2.39 to 2.57) | 0.28 (0.27 to 0.29) | 2.62 |
| own | 1.61 (1.56 to 1.65) | 0.65 (0.64 to 0.66) | 1.36 |
| none | 1.96 (1.95 to 1.99) | 0.57 (0.55 to 0.58) | - |

Agents that shared ended up more alike, and close to choosing at random. That fits the averaging seen in the
[two-route study](two_routes.md): when four agents act differently on similar screens, copying all of them teaches a
blur of four habits. Copying their own steps had the opposite effect and made agents more decided. These checks don't
prove that averaging caused the lower scores.

## Limits

- This tests one setting of sharing: one openness, one copying rate, four agents, a million steps. The default copying rate was tuned in a small maze, and a lower one might do less harm.
- Agents that share draw on four agents' steps, and the control on one agent's. So this doesn't separate the size of the pool from whose steps they are.
- Earned trust, where an agent copies one teacher at a time, avoided averaging in the two-route study. It was [tried here later](crafter_gate.md), and undid the harm.
- Agents never meet in Crafter, so it says nothing about tasks that need cooperation, where sharing did help in one Overcooked kitchen.
- The runs used commit [`439fafc`](https://github.com/ConnorMRyan/CoffeeShop/commit/439fafc), which spaced meetings unevenly in the first fifth of training. One gap reached 22,545 steps. That has since been fixed. Both groups that copy had the same meetings, 244 per run against the 242 intended, so their comparison stands.
- Every agent played a million steps, so the groups are equal per agent, but each run used four million steps in all.

## Run it again

The 15 runs took between 1.8 and 3.7 hours each on GitHub's free machines: [runs](https://github.com/ConnorMRyan/CoffeeShop/actions/runs/53205676548).
Start the "Crafter sharing study" workflow to repeat them, or train one with:

```bash
uv sync --extra crafter
uv run python experiments/crafter_sharing.py train --group sharing --seed 0
```

Data: [`crafter_sharing.json`](crafter_sharing.json). Crafter isn't exactly repeatable, so scores will differ slightly.
