# Poison test: can one bad agent take over the sharing?

**Yes, and the paper's two defences don't stop it.** The per-agent baseline filter made no
clear difference in any case. The gossip dampener softened one kind of attack, and made agents
slower to recover when nobody was attacking.

## Setup

The needle maze from [sharing_checks.md](sharing_checks.md), with a scripted oracle, a
saboteur and three blind PPO agents. Everyone's steps are shared. Openness is 0.8, with 8
imitation steps per meeting and 12,288 training steps. The saboteur shares wrong moves and
reports a reward of 0 (honest), 1 (inverted: as much as a real success) or 5 (boast).

The two defences follow `COFFEESHOP.MD`:

- **Filter** (sections 3.1 and 5.1): an agent skips shared episodes that earned less than
  its own rolling average over its last 100 episodes.
- **Dampener** (section 4.2): when the population's rolling average falls below 70% of its
  best, openness is scaled down. The paper doesn't say by how much. Here it is the average
  divided by that 70% mark, and never below 0.1.

## Results

Chance of a blind agent reaching the exit at the end, mean of 3 seeds:

| Case | No defence | Filter | Dampener | Both | One voice each |
|---|---|---|---|---|---|
| No saboteur | 99% | 98% | 99% | 98% | 98% |
| Honest about its bad moves | 98% | 98% | 98% | 98% | 67% |
| Inverted, from the start | 0% | 0% | 0% | 0% | 5% |
| Inverted, from halfway | 23% | 27% | 43% | 41% | 51% |
| Boast, from the start | 0% | 0% | 0% | 0% | 0% |
| Boast, from halfway | 0% | 0% | 0% | 0% | 48% |
| No saboteur, but agents forget everything halfway | 95% | 96% | 70% | 62% | 93% |

Agents were at 94% when the halfway attacks began (10% for "one voice each", which learns
more slowly).

## Why they fail

- **The filter trusts the reward it is given.** It removes episodes that report too little,
  and poison reports plenty. Honest bad moves were already ignored without it, because
  sharing now rates steps by how much better than expected they went.
- **The dampener needs a fall from a good level.** Agents poisoned from the start never
  reached one. A boast also props up the population average, which hides the slump.
- **The dampener can't tell an attack from bad luck.** When agents forgot everything, it cut
  sharing to about 43% just when the oracle's help was most useful.
- **The 70% rule assumes positive rewards.** When the best average is zero or below, 70% of
  it means nothing, so the dampener stays off there.

So the filter is on by default, since it did no harm, and the dampener is off. Both can be
switched in `conf/mediator/default.yaml`.

## An idea that helped a little

"One voice each" first picks which agent to copy, then a step from that agent, so nobody can
fill the batch. It kept about half the skill when the attack came late, against 0% to 43% for
the others. It didn't help against an attack from the start, and it slowed honest learning.
It exists only in the experiment, not in the framework.

What is missing is a check on the reward itself. For example, trust an agent less when nobody
who copies it gets the reward it reported. That has not been tested.

## Limits

- One toy world, 3 seeds and one high openness setting.
- The saboteur misreports its reward. In CoffeeShop the reward comes from the environment, so
  this matters where an agent's own environment or reward function is wrong, or where agents
  run on machines you don't control.

## Run it

```bash
python experiments/poison_test.py --out results/poison_test.json   # about 13 minutes on 4 cores
```
