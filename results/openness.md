# Making the default openness strong enough

At the default openness of 0.2, blind agents reached the needle maze's exit only 2% of the time
([fix_ablation.md](fix_ablation.md)). The cause was the speed of copying, not openness as an idea.

**What changed:** the copying learning rate at openness 1 (`agent.bc_lr`) goes from 0.001 to 0.004.
Default openness stays 0.2. The same test now gives **98%**.

**The catch:** agents that copy faster also pick up bad habits faster. Turn on
`mediator.earned_trust` if any agent might misreport its rewards.

## Why change the rate and not openness

Each copying step uses a learning rate of `openness x bc_lr`, so raising either one does the same
thing: openness 0.2 at the new rate trains like 0.8 at the old one. Raising the rate keeps the middle
of the dial useful and leaves room above it.

| Openness, new rate | Reaches the exit | Each seed |
|---|---|---|
| 0.05 | 1% | 10 0 0 0 0 0 0 0 0 0 |
| **0.2 (default)** | **98%** | 98 98 98 98 98 97 98 98 98 98 |
| 0.75 | 99% | 100 100 100 99 99 100 100 100 100 100 |

10 seeds, 10,240 steps, everyone's steps shared. With the same settings at 0.2, picking at random gives
72% and picking by surprise 0%.

Other ways to copy more also work. Four times as many copying steps per meeting gave 99% in the small
setup, but each one costs compute. Training longer works too: three times the steps reached 99% before.

## At the real training sizes

The maze tests use small networks (64 wide) that meet every 256 steps. `conf/` uses 512 and meets every
1,000 steps, rising to 5,000. These runs copy those sizes, at openness 0.2 for 40,000 steps, 4 seeds:

| Meetings every | Copying rate | Steps to pass 50% | Average over the last quarter |
|---|---|---|---|
| 1,000 | 0.001 (old) | 14,000 to 18,000 | 93% |
| 1,000 | 0.002 | 8,000 | 95% |
| 1,000 | **0.004 (new)** | 4,000 | 90% |
| 1,000 | 0.008 | 2,000 to 3,000 | 96% |
| 5,000 | 0.001 (old) | never | 3% |
| 5,000 | **0.004 (new)** | 20,000 | 74% |

- The old default did learn at these sizes when meetings were frequent, only about four times slower.
  The 2% belongs to the small setup.
- With meetings 5,000 steps apart, as in a long run, it learned almost nothing in the time given.
- Success wobbles at these sizes, at every rate, so small gaps in the last column mean little.

## In the other toy worlds

[picking_advice.md](picking_advice.md) already tried openness 0.8 at the old rate, which trains the same as
today's default. Success with today's sharing, 8 agents:

| | Old default | Same strength as the new default |
|---|---|---|
| Trap maze | 57% | 93% |
| Two-route maze | 80% | 100% |
| Two-route fog | 96% | 98% |
| Two-route steering | 88% | 89% |

So stronger copying helped or made no difference in all four, including the trap maze, where a route
that works for one agent fails for another.

## With a bad agent

Small setup, 12,288 steps, 5 seeds, openness 0.2. Each cell is "no defence / earned trust":

| Case | 0.001 (old) | 0.002 | **0.004 (new)** | 0.008 |
|---|---|---|---|---|
| No bad agent | 37% / 13% | 96% / 96% | **99% / 98%** | 99% / 98% |
| Everyone forgets halfway | 0% / 0% | 43% / 28% | **96% / 95%** | 98% / 97% |
| Misreports from the start | 0% / 1% | 0% / 16% | **0% / 60%** | 0% / 95% |
| Misreports from halfway | 0% / 0% | 44% / 27% | **18% / 98%** | 0% / 98% |
| Boasts from halfway | 0% / 0% | 24% / 44% | **0% / 81%** | 0% / 75% |
| Plays well first, then turns | 0% / 0% | 13% / 43% | **30% / 89%** | 0% / 77% |

At the real sizes, 40,000 steps, 3 seeds:

| Case | 0.001 (old) | **0.004 (new)** |
|---|---|---|
| Misreports from halfway | 75% / 74% | **0% / 72%** |
| Everyone forgets halfway | 87% / 84% | **80% / 99%** |

- **Without a defence, faster copying does more harm.** At the real sizes, a late attack took agents to
  0% at the new rate, against 75% at the old one.
- **Earned trust makes up for it,** and needs fast copying to work. It gives a teacher 24 meetings to
  prove useful, and at the old rate in the small setup that was too short.
- **0.008 isn't clearly better.** It learns sooner, but with no defence it lost everything in every
  attack, and with trust it was worse in two of four.

Earned trust stays off by default, because it has not been tried outside toy mazes.

## Limits

- One maze and a scripted teacher. Another world may need a different rate, so treat 0.004 as a starting
  point and check it there.
- Rates were compared on the same few seeds that picked the winner, with only 3 or 4 at the real sizes.
- Earlier write-ups used 0.001. Their scripts keep that value, so they still reproduce.

## Run it

```bash
P="python experiments/poison_test.py --omega 0.2"
$P --bc-lr 4e-3 --seeds 5 --defences none trust \
   --cases clean relapse inverted inverted-late boast-late turncoat            # about 7 minutes on 4 cores
$P --bc-lr 4e-3 --setup train --steps 40000 --seeds 4 --defences none --cases clean          # about 3 minutes
$P --bc-lr 4e-3 --setup train --steps 40000 --seeds 4 --defences none --cases clean --meeting 5000
$P --bc-lr 4e-3 --setup train --steps 40000 --seeds 3 --defences none trust --cases inverted-late relapse  # 11 minutes
python experiments/fix_ablation.py --study rules --omegas 0.05 0.2 0.75 --bc-lr 4e-3 --scenarios all
```

Every run is in [openness.json](openness.json).
