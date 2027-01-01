# Picking advice: should agents check tips against their own experience?

On the project's website, agents in trap mazes did far better once each one ignored shared moves
that had trapped it, and favored moves from its own latest way out. This page tries that rule in
the main code, with neural networks and the real sharing path.

**Short answer**

1. **Trap mazes: a small gain at most.** Today's sharing already handles them well (93%), where the
   website's simpler sharing did not. Picking reached 98%.
2. **Bad agents: a big gain, at high openness.** Picking stopped five of six attacks in the needle
   maze, and beat earned trust in four of them. It fails against a boast from the start, and at low openness.
3. **No harm found without traps or attacks**, apart from a possible dip in steering at low openness.
4. **It can't help in Overcooked or Crafter yet.** It needs to meet the exact same situation twice,
   and there that almost never happens.

It is off by default. Turn it on with `mediator.picking_advice=true`.

*These runs used a copying rate of 0.001. The default is now 0.004, so read the openness 0.8 columns as
today's default of 0.2: see [openness.md](openness.md).*

## The rule

`core_marl/advice.py`. Each agent looks only at its own episodes:

- **Drop:** a move that ever ended one of its episodes without a reward is never copied again.
- **Favor:** a move from its latest episode that beat its own average is 4 times as likely to be copied.

Two situations count as the same if every number in the observation rounds to the same tenth.
Running out of time is not held against a move.

**How it differs from earned trust.** Earned trust decides *who* to copy, from results over many
meetings. Picking decides *which moves* to copy, from single episodes. They can run together.

## Trap mazes

The `trap` world is the two-route maze with a trap on one side: on the left for half the agents, on
the right for the others. Agents share, but can't see the traps. 8 agents, no demonstrators, 16
seeds. Success at the end, with actions sampled from the policy:

| | 9x9, openness 0.2 | 9x9, openness 0.8 | 11x11, openness 0.8 |
|---|---|---|---|
| No sharing | 22% | 22% | 12% |
| Today's sharing | 57% | 93% | 78% |
| Earned trust | 53% | 72% | 58% |
| **Picking advice** | 58% | 98% | 86% |
| Dropping only, no favoring | 62% | 90% | 78% |
| Picking and earned trust | 51% | 71% | - |

Training steps per agent: 10,240 at 9x9 and 15,360 at 11x11.

Gain of picking over today's sharing, paired by seed, with a 95% bootstrap interval:

| | Gain | Interval | Seeds better / worse |
|---|---|---|---|
| 9x9, openness 0.2 | +1 point | -11 to +13 | 10 / 6 |
| 9x9, openness 0.8 | +5 points | +1 to +11 | 9 / 5 |
| 11x11, openness 0.8 | +8 points | -5 to +21 | 12 / 4 |

- **Only one of the three gains is clear of zero, and barely.** It comes mostly from two seeds where
  today's sharing did badly (67% and 54%).
- **Dropping alone did nothing here.** On the website it gave most of the gain. One likely reason:
  dropping the step into the trap still leaves the advice that leads up to it.
- **Earned trust hurts here.** Probably because trust scores are shared by everyone, while half the
  agents can't use a given teacher's route.
- **One half can still get stuck.** In 4 of 16 runs at 11x11, one half solved the maze every time and the
  other half never or hardly ever did, with picking and with today's sharing alike.
- **Openness still matters.** On the website it stopped mattering once agents picked. Here, going
  from 0.2 to 0.8 took picking from 58% to 98%.

## Bad agents

The [poison test](poison_test.md), where a saboteur shares wrong moves and claims they paid off.
6 seeds, openness 0.8, 12,288 steps. Chance that a blind agent reaches the exit at the end:

| Case | No defence | Earned trust | Picking | Both |
|---|---|---|---|---|
| No saboteur | 98% | 98% | 98% | 98% |
| No saboteur, but agents forget everything halfway | 96% | 96% | 96% | 96% |
| Honest about its bad moves | 99% | 95% | 98% | 95% |
| Inverted, from the start | 0% | 55% | 97% | 56% |
| Inverted, from halfway | 20% | 98% | 97% | 98% |
| Boast, from the start | 0% | 33% | **0%** | 43% |
| Boast, from halfway | 0% | 67% | 98% | 96% |
| Plays well first, then inverted | 28% | 81% | 98% | 97% |
| Plays well first, then boasts | 0% | 76% | 98% | 95% |

- **Why it works:** a lie about a move can be checked by trying it once. In this maze every wrong
  step ends the episode, so each lie gets caught the first time. That suits the rule perfectly, and
  lies about moves that merely waste time would not be caught.
- **Why a boast from the start wins:** most likely because an agent can only check moves in places it reaches. The
  lies about later cells stay believable and, at 5 times the real reward, crowd out the good advice.

At openness 0.2, over 30,720 steps and 3 seeds, it is much weaker:

| Case | No defence | Earned trust | Picking |
|---|---|---|---|
| No saboteur | 98% | 98% | 96% |
| Inverted, from the start | 0% | 0% | 33% |
| Boast, from halfway | 37% | 93% | 22% |

0.2 is the default in `scripts/train.py`. So picking doesn't replace earned trust.

## Without traps

Two-route worlds, 8 agents, 8 seeds, no demonstrators:

| | Maze | Fog | Steering |
|---|---|---|---|
| Today's sharing, openness 0.2 | 80% | 96% | 88% |
| Picking, openness 0.2 | 82% | 93% | 79% |
| Today's sharing, openness 0.8 | 100% | 98% | 89% |
| Picking, openness 0.8 | 100% | 95% | 89% |

The steering dip at 0.2 is mostly one seed (50%). These runs can't rule out a small cost.

## Would it work in the real worlds?

How often a move in one agent's random play had already been made by another agent, in the same
situation. Second half of one short run:

| World | Steps | Matches another agent | Matches itself |
|---|---|---|---|
| Needle maze | 1,000 | 99.8% | 99.6% |
| Overcooked (`cramped_room`) | 4,000 | 1.0% | 6.6% |
| Crafter | 1,500 | 0.0% | 1.3% |

Overcooked also has no fatal moves: its episodes only run out of time, so nothing would be dropped.
Trained agents repeat themselves more than random ones, so the numbers may rise, but as it stands the
rule would leave sharing almost unchanged in both. Crafter would need a rule that judges *similar*
situations, for example a small network that learns which moves went badly.

## Limits

- Toy worlds only. The rule was ported as it was: the factor of 4 comes from the website, untuned.
- It assumes that what ended an episode once always will, and that good endings pay a positive reward.
- A small trial on seeds 100 to 103 came before the runs above, which use seeds 0 to 15.

## Run it

```bash
R="python experiments/picking_test.py"      # times are for 4 cores
$R --variants trap --seeds 16                                                      # about 16 minutes
$R --variants trap --size 11 --steps 15360 --omegas 0.8 --seeds 16 --arms none now trust picking drop-only   # 11 minutes
$R --variants maze fog steer --arms now picking                                    # about 8 minutes
P="python experiments/poison_test.py --defences none trust picking"
$P picking-trust --seeds 6                                                         # about 14 minutes
$P --cases clean inverted boast-late --omega 0.2 --steps 30720                     # about 5 minutes
```

Every run is in [picking_advice.json](picking_advice.json) and [picking_poison.json](picking_poison.json).
