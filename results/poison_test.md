# Poison test: can one bad agent take over the sharing?

**Yes, and the paper's two defences don't stop it. Earned trust mostly does.** The
per-agent baseline filter made no clear difference in any case. The gossip dampener softened
one kind of attack, and made agents slower to recover when nobody was attacking. Earned
trust, a third idea, was ahead in every attack. Its weak spot is skills that are slow to learn.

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

## Earned trust

Believe an agent's reported rewards only if copying it pays off (`core_marl/trust.py`):

- Each agent copies one teacher at a time, and only one that reports doing better than it does.
- If the learner gets at least halfway to what the teacher reports, the teacher gains trust.
- If the learner gets worse, or 24 meetings pass without that, the teacher loses trust and the
  learner draws a new one. Trusted agents are drawn far more often.
- Running out of patience costs a well-trusted teacher little, because others managed.

Chance of reaching the exit at the end. The first three columns use the same 3 seeds. The
trust rule was adjusted once after looking at seed 0, so the last column is the cleaner test.

| Case | No defence | Dampener | Earned trust | Earned trust, 3 new seeds |
|---|---|---|---|---|
| No saboteur | 99% | 99% | 98% | 98% |
| Honest about its bad moves | 98% | 98% | 98% | 98% |
| Inverted, from the start | 0% | 0% | 41% | 72% |
| Inverted, from halfway | 23% | 43% | 98% | 98% |
| Boast, from the start | 0% | 0% | 30% | 52% |
| Boast, from halfway | 0% | 0% | 87% | 76% |
| No saboteur, but agents forget everything halfway | 95% | 70% | 96% | 95% |

With 30,720 steps, earned trust reached 99% against the inverted attack from the start, and 51%
against the boast (88%, 48% and 17%). With no defence both stayed at 0%.

### Trying to break it

**An agent that earns trust and then turns.** The saboteur plays perfectly for the first third.
Earned trust still held up well, because learners that get worse drop their teacher quickly.

| Case | No defence | Filter | Dampener | Earned trust | Earned trust, 3 new seeds |
|---|---|---|---|---|---|
| Turns, then reports 1 | 34% | 32% | 40% | 85% | 96% |
| Turns, then boasts 5 | 0% | 0% | 0% | 79% | 69% |

**An honest skill that is slow to learn.** This is the weak spot. At openness 0.2, learning the
path takes longer than the 24 meetings a teacher gets. Over 30,720 steps:

| Case | No defence, halfway | No defence, end | Trust, halfway | Trust, end |
|---|---|---|---|---|
| No saboteur | 74% | 88% | 28% | 86% |
| Inverted, from the start | 0% | 0% | 8% | 19% |

Learners gave up on the honest oracle too early, so honest learning was slower. With a saboteur,
31% of imitated moves were right in the second half, against 43% with no defence. `patience` has
to be longer than it takes to learn something useful, and that is hard to know in advance.

Earned trust is off by default until it has been tried on a real world. Turn it on with
`mediator.earned_trust=true`.

## Limits

- One toy world, 3 to 6 seeds, and mostly one high openness setting.
- Everyone shares one trust score here, and one saboteur acts alone. Several working together,
  or agents lying about whether a lesson worked, were not tested.
- The saboteur misreports its reward. In CoffeeShop the reward comes from the environment, so
  this matters where an agent's own environment or reward function is wrong, or where agents
  run on machines you don't control.

## Run it

```bash
# About 3.5 minutes per 27 runs on 4 cores. Add --out to save the runs.
python experiments/poison_test.py --defences trust
python experiments/poison_test.py --defences none filter dampener both voices
python experiments/poison_test.py --defences none trust --cases clean inverted --omega 0.2 --steps 30720
```

The runs are in `poison_test.json` (the paper's defences and "one voice each") and
`earned_trust.json` (everything in the earned trust section).
