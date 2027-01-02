# Who to copy, in Isaac-RL

Isaac-RL is a fast top-down dungeon simulator, inspired by The Binding of Isaac. In this study, four agents each learn to
clear single rooms of enemies. They never meet, but they can copy each other.

**Short answer, from three seeds**

1. **Earned trust led on the main measure.** Its agents cleared 49.6% of rooms, against 40.5% for agents that only reuse
   their own experience. It was ahead in all three seeds, by 12, 9 and 6 points.
2. **Three seeds can't confirm that.** The smallest p value they can give is 0.25, and that is what this comparison got.
3. **The second measure disagrees.** When agents always play their likeliest action, own experience leads, 32.8% to 23.4%.
4. **Trust lifted the weakest agent.** The worst of the four agents cleared 39% of rooms with trust and 19% with self, while
   the best did about equally well. We looked at this after seeing the scores, so it needs new seeds too.
5. **Copying everyone was last on both measures,** as in [Crafter](crafter_sharing.md). That isn't confirmed either.

![Rooms cleared by each group](isaac_sharing.png)

## Setup

Four agents train for 100,000 steps each, with openness 0.2 and up to 8 copying updates per meeting. The five groups use the same
seeds and the same number of steps, which the report confirms (400,000 per run).

- **trust** copies one peer at a time, and only a peer that earns more.
- **gate** copies a peer only at a skill where that peer is ahead. This is its first version, which counts one lucky
  success as being ahead.
- **self** makes the same kind of updates from the agent's own experience.
- **none** makes no copying updates.
- **fixed** copies everyone.

Each trained agent then plays 64 episodes in rooms kept out of training (the `dev` set), so each run is scored on 256. The main
measure, fixed in the study script beforehand, lets agents pick actions at random according to their policy, as in training. The second always takes
the likeliest action. A third set of rooms (`test`) is still locked.

## Results

**Rooms cleared, main measure (%)**

| Group | Each seed | Mean |
|---|---|---|
| trust | 53.9, 49.2, 45.7 | 49.6 |
| gate | 40.6, 46.5, 48.4 | 45.2 |
| self | 41.8, 39.8, 39.8 | 40.5 |
| none | 36.7, 44.1, 35.2 | 38.7 |
| fixed | 37.9, 36.7, 36.7 | 37.1 |

| Comparison | Difference in points | p |
|---|---|---|
| gate minus none | +6.5 | 0.25 |
| gate minus self | +4.7 | 0.50 |
| gate minus fixed | +8.1 | 0.25 |
| gate minus trust | -4.4 | 0.75 |
| trust minus none | +10.9 | 0.25 |
| trust minus self | +9.1 | 0.25 |
| fixed minus none | -1.6 | 1.00 |
| fixed minus self | -3.4 | 0.25 |
| self minus none | +1.8 | 0.50 |

**Rooms cleared, always the likeliest action (%)**

| Group | Each seed | Mean |
|---|---|---|
| trust | 30.9, 28.1, 11.3 | 23.4 |
| gate | 10.5, 22.7, 29.3 | 20.8 |
| self | 35.5, 27.0, 35.9 | 32.8 |
| none | 13.3, 32.4, 25.4 | 23.7 |
| fixed | 19.9, 15.2, 20.3 | 18.5 |

| Comparison | Difference in points | p |
|---|---|---|
| gate minus none | -2.9 | 0.75 |
| gate minus self | -12.0 | 0.25 |
| gate minus fixed | +2.3 | 1.00 |
| gate minus trust | -2.6 | 0.75 |
| trust minus none | -0.3 | 1.00 |
| trust minus self | -9.4 | 0.50 |
| fixed minus none | -5.2 | 0.75 |
| fixed minus self | -14.3 | 0.25 |
| self minus none | +9.1 | 0.50 |

p comes from an exact sign-flip test on matched seeds. With three seeds it can only be 0.25 or more, so no comparison here can count as
confirmed. The report also holds bootstrap intervals. They are left out here because three differences are too few to
make them reliable.

**Milestones, main measure (share of episodes)**

| Milestone | trust | gate | self | none | fixed |
|---|---|---|---|---|---|
| first hit | 92% | 89% | 86% | 85% | 89% |
| first kill | 76% | 73% | 70% | 71% | 69% |
| multi kill | 22% | 20% | 19% | 16% | 15% |
| room clear | 50% | 45% | 40% | 39% | 37% |
| clean clear | 7% | 7% | 10% | 10% | 4% |

A clean clear is one without taking damage. Trust cleared more rooms, but fewer of them cleanly than self or none did.

**Copying updates made, all four agents together**

| Group | Each seed |
|---|---|
| trust | 1,192, 1,176, 1,160 |
| gate | 306, 428, 96 |
| self | 1,600, 1,592, 1,600 |
| none | 0, 0, 0 |
| fixed | 1,600, 1,600, 1,600 |

## Who gains from trust

Each run has four agents, and they end up far apart. This shows the worst and the best of the four, by main measure, averaged over
the three seeds.

| Group | Worst agent | Best agent |
|---|---|---|
| trust | 39% | 58% |
| gate | 32% | 55% |
| self | 19% | 55% |
| none | 20% | 55% |
| fixed | 29% | 45% |

With trust, the worst agent cleared 34% or more in every seed, and with self never more than 23%. That fits what trust is meant to do: an
agent that is behind copies one that is ahead. Copying everyone also lifted the worst agent, but pulled the best one down.

## Reading the two measures

Every group clears fewer rooms when it always takes the likeliest action, so these agents still rely on some randomness after this short
training. That measure also varies much more between seeds: trust ranges from 11% to 31%. Single agents can
collapse there: in one trust run, three of the four cleared 2% or less. We don't know why trust loses more than self does. One possibility is that copying a peer leaves an agent less settled on its actions, as happened in
[Crafter](crafter_gate.md), but this study didn't record that.

## Limits

- Three seeds, so treat the order of the groups as a lead to test and not as a finding.
- The same seed doesn't repeat on another machine. We ran trust with seed 0 again elsewhere and got 46.5% instead of 53.9%, so single runs
  move by several points for no reason of interest.
- 100,000 steps per agent is short. The groups may order differently after longer training.
- The rooms used for scoring here will also be used to choose what to try next, so a final claim needs the locked `test` rooms.
- Trust against self is the comparison to confirm. It stands out here partly because there were nine to look at, so new seeds should be judged
  by themselves before they are pooled with these.

## Next: eight new seeds

[`experiments/isaac_more_seeds.sh`](../experiments/isaac_more_seeds.sh) runs trust and self with seeds 3 to 10, and stops if the code or
settings differ from the first study. How it will be judged is fixed here, before it starts:

- **Main:** trust minus self on the main measure, on the eight new seeds alone. Trust is confirmed if it leads with p below 0.05.
- **Second:** the same test on each run's worst agent.
- **Reported either way:** the likeliest-action measure, and all eleven seeds together.

## Run it again

The study ran on a PC, on commit eda5998, with [`experiments/isaac_sharing.py`](../experiments/isaac_sharing.py), which needs the separate `isaac_rl` package. Its docstring lists the
commands. Each study freezes its seeds, settings and source code in a protocol file, so more seeds need a new protocol, made
from the same version of the code if the results are to be pooled. Data:
[`isaac_sharing.json`](isaac_sharing.json), the report as the script wrote it. We checked it against the protocol and the
15 per-run files, and recomputing it gave the same numbers.
