# Earned trust and the gate in Crafter

[Copying everyone hurt in Crafter](crafter_sharing.md). Here are two ways to be choosier, in the same test.

**Short answer**

1. **Earned trust undid the harm.** Its agents scored 5.18, against 4.98 for agents that only reuse their own
   experience and 3.71 for copying everyone in the earlier runs.
2. **It isn't shown to beat own experience.** The gain of 0.20 is small, and the test can't rule out chance (p = 0.10).
3. **[The gate](gate.md) still hurt.** It scored 4.71, which is 0.27 below own experience (p = 0.016).
4. **One rule was to blame.** The gate counted one lucky success as being ahead, so it almost never closed. Without
   that rule it scored 5.03, which is better than before (p = 0.016) and level with own experience (p = 0.60).
5. **So choosing carefully removes the harm, but no way of sharing is shown to beat own experience here.**

![Crafter score during training](crafter_gate.png)

## Setup

The setup is that of the [first study](crafter_sharing.md): four agents, a million steps each, openness 0.2, 8 copying
updates per meeting and five seeds.

- **own** copies the best-rated steps of the agent's own experience.
- **trust** copies one peer at a time, and only a peer that earns more (`mediator.earned_trust=true`).
- **gate** copies a peer only at an achievement where that peer is ahead (`mediator.skill_gate=true`).
- **sure** is the gate without the rule about lucky successes (`mediator.gate_first_success=false` as well). It was added
  after the other results, to test why the gate had hurt.

The own runs are new, since the training code changed after the first study. They scored 4.98, against 4.87 then. Copying
everyone wasn't run again, so comparisons with its 3.71 are across two versions of the code.

The main measure is Crafter's score over the whole run. The main comparisons, each of trust, gate and sure against own, were
written into the script before each group's first run, and so was the second comparison for sure, against gate.

## Results

**Whole run (main measure), Crafter score**

| Group | Each seed | Mean |
|---|---|---|
| own | 5.03, 5.13, 5.00, 4.76, 4.97 | 4.98 |
| trust | 5.14, 4.90, 5.46, 5.19, 5.21 | 5.18 |
| gate | 4.68, 4.66, 4.69, 4.97, 4.54 | 4.71 |
| sure | 5.06, 5.08, 5.23, 4.79, 4.98 | 5.03 |

| Comparison | Difference | 95% interval | p |
|---|---|---|---|
| trust minus own | +0.20 | +0.02 to +0.40 | 0.103 |
| gate minus own | -0.27 | -0.42 to -0.10 | 0.016 |
| gate minus trust | -0.47 | -0.67 to -0.27 | 0.016 |
| sure minus own | +0.05 | -0.11 to +0.22 | 0.595 |
| sure minus gate | +0.32 | +0.13 to +0.48 | 0.016 |
| sure minus trust | -0.15 | -0.35 to +0.05 | 0.222 |

**First quarter**

| Group | Each seed | Mean |
|---|---|---|
| own | 3.41, 3.21, 3.55, 3.32, 3.34 | 3.36 |
| trust | 3.34, 3.45, 3.50, 3.45, 3.44 | 3.44 |
| gate | 3.37, 3.37, 3.38, 3.69, 3.37 | 3.44 |
| sure | 3.36, 3.55, 3.57, 3.17, 3.41 | 3.41 |

| Comparison | Difference | 95% interval | p |
|---|---|---|---|
| trust minus own | +0.07 | -0.04 to +0.18 | 0.278 |
| gate minus own | +0.07 | -0.07 to +0.23 | 0.437 |
| gate minus trust | -0.00 | -0.10 to +0.13 | 1.000 |
| sure minus own | +0.05 | -0.12 to +0.20 | 0.595 |
| sure minus gate | -0.03 | -0.21 to +0.12 | 0.794 |
| sure minus trust | -0.03 | -0.17 to +0.10 | 0.778 |

**Last 10%**

| Group | Each seed | Mean |
|---|---|---|
| own | 6.10, 6.19, 6.53, 6.10, 6.04 | 6.19 |
| trust | 6.50, 5.79, 6.85, 6.03, 6.30 | 6.29 |
| gate | 5.34, 5.23, 5.67, 5.81, 5.28 | 5.47 |
| sure | 6.25, 5.72, 6.19, 6.05, 5.71 | 5.98 |

| Comparison | Difference | 95% interval | p |
|---|---|---|---|
| trust minus own | +0.10 | -0.25 to +0.46 | 0.659 |
| gate minus own | -0.73 | -0.99 to -0.48 | 0.008 |
| gate minus trust | -0.83 | -1.20 to -0.45 | 0.016 |
| sure minus own | -0.21 | -0.47 to +0.03 | 0.230 |
| sure minus gate | +0.52 | +0.23 to +0.79 | 0.032 |
| sure minus trust | -0.31 | -0.69 to +0.06 | 0.190 |

The interval is a bootstrap and p comes from a permutation test. With five runs a side they can disagree, as they do
for trust against own, so that gain is unproven. The p values aren't adjusted for the number of comparisons.

**How often each achievement was unlocked in the last 10%**

| Achievement | own | trust | gate | sure |
|---|---|---|---|---|
| collect coal | 0.9% | 0.8% | 0.4% | 0.5% |
| collect diamond | 0.0% | 0.0% | 0.0% | 0.0% |
| collect drink | 29.7% | 29.9% | 27.4% | 28.0% |
| collect iron | 0.0% | 0.0% | 0.0% | 0.0% |
| collect sapling | 80.0% | 82.3% | 81.3% | 81.8% |
| collect stone | 5.0% | 4.7% | 3.2% | 3.6% |
| collect wood | 85.8% | 85.4% | 82.5% | 84.6% |
| defeat skeleton | 1.3% | 1.0% | 0.9% | 1.2% |
| defeat zombie | 9.2% | 12.5% | 6.6% | 14.8% |
| eat cow | 44.6% | 44.7% | 36.3% | 41.4% |
| eat plant | 0.0% | 0.0% | 0.0% | 0.0% |
| make iron pickaxe | 0.0% | 0.0% | 0.0% | 0.0% |
| make iron sword | 0.0% | 0.0% | 0.0% | 0.0% |
| make stone pickaxe | 0.1% | 0.1% | 0.1% | 0.1% |
| make stone sword | 0.1% | 0.1% | 0.0% | 0.1% |
| make wood pickaxe | 31.4% | 30.4% | 25.0% | 27.3% |
| make wood sword | 26.4% | 32.3% | 23.8% | 28.5% |
| place furnace | 0.3% | 0.2% | 0.1% | 0.2% |
| place plant | 78.4% | 80.8% | 79.1% | 80.3% |
| place stone | 3.0% | 3.6% | 1.9% | 2.2% |
| place table | 73.4% | 72.8% | 67.3% | 70.8% |
| wake up | 91.6% | 92.6% | 93.9% | 93.9% |

## Why the gate stayed open

These checks were chosen after seeing the scores. Entropy and disagreement are explained in the
[first study](crafter_sharing.md).

| Group | Share of copying updates made | Entropy | Disagreement |
|---|---|---|---|
| own | 100% | 1.73 | 0.61 |
| trust | 50% | 2.12 | 0.40 |
| gate | 40% | 2.23 | 0.42 |
| sure | 27% | 2.05 | 0.44 |

The gate copied less often than earned trust, yet did worse, so how much is copied isn't the whole story.

The gate counts a peer as ahead in two cases: its success rate is clearly higher, or it did something in its last 100
episodes that the learner didn't. We replayed both rules over the finished runs' episodes. Each agent had 2.3
lessons open at a typical meeting. **Only 0.4 came from a clearly higher rate, and 2.0 from the second rule**, mostly for
defeating a skeleton, collecting coal, and placing stone or a furnace. Those happen in 0 to 5% of episodes, so a peer that did
one and a learner that didn't are often just lucky and unlucky.

The second rule was added because it helped in the small trap maze, where a first success is precious. Crafter has 22 things
to succeed at, and some agent is always first at one of them. We then ran the gate again without that rule.

**The rule was the problem.** Agents had about 0.4 lessons open instead of about 2.3, made 27% of the possible copying updates,
and scored 5.03 instead of 4.71 (+0.32, 95% interval +0.13 to +0.48, p = 0.016). The scores overlap with own experience and with
earned trust, and its last tenth, 5.98, is no better than theirs.

The rule stays on by default in the gate for now, because in the [small worlds](gate.md) dropping it cost 8 points in the trap maze and
5 in steering from nothing. In a world with many things to succeed at, turn it off.

## What changed because of this

Earned trust is now the default (`mediator.earned_trust=auto`) where each agent plays its own episodes, as in Crafter. It stays off where
agents share one reward, as in Overcooked: everyone looks equally good there, so nobody would be copied, and copying everyone
[helped in one kitchen](../experiments/sharing_comparison/RESULTS.md). In the trap maze earned trust did worse than copying everyone
(42% against 57%, [gate.md](gate.md)), so `mediator.earned_trust=false` is worth a try where good routes are hard to copy.

## Limits

- Five seeds can show large differences only.
- Earned trust has only been compared with copying everyone across code versions. The own group, run in both, moved by 0.11.
- Agents never meet in Crafter, so this says nothing about tasks that need cooperation.

## Run it again

Runs: [earned trust and own experience](https://github.com/ConnorMRyan/CoffeeShop/actions/runs/53234242425), the
[gate](https://github.com/ConnorMRyan/CoffeeShop/actions/runs/53238532972) and the [gate without the rule](https://github.com/ConnorMRyan/CoffeeShop/actions/runs/53262432714). Start the "Crafter sharing study" workflow with groups
`["trust", "own", "gate", "sure"]` to repeat them. Data: [`crafter_gate.json`](crafter_gate.json).
