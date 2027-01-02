# A gate on copying

In [Crafter](crafter_sharing.md), copying everyone made four agents more alike and worse. Nothing could
turn the copying down there: openness was fixed at 0.2 and earned trust was off. This page tests a gate
that can: **copy a peer only at something it is measurably better at, and only while that pays off.**

![Results in eight small worlds](gate.png)

**Short answer**

1. **The gate turns itself off when nobody is ahead.** In that world, copying everyone scored 68% and the
   gate 89%, close to agents that don't copy at all (94%).
2. **It still spreads what one agent knows,** as well as copying everyone does (61% each).
3. **Comparing skill by skill matters when agents lead at different things.** There the gate scored 74%,
   and the same gate looking only at reward scored 26%.
4. **It is no cure-all.** Averaged over the eight worlds it ties with earned trust (53% against 54%). It fails
   against a bad agent that is there from the start (4% against 36%), and copying everyone beats it in
   the trap maze (57% against 44%).
5. **Fading and watching for clones did not help.** See "Which parts matter".

These are toy worlds. In Crafter the gate [did worse than earned trust](crafter_gate.md), and than agents that only reuse their own experience.

## How it works

`core_marl/gate.py`, switched on with `mediator.skill_gate=true`, off by default. At each meeting:

- **Ahead at what?** Skills are whatever the environment reports as `unlocked`, such as Crafter's
  achievements. Without those, the only skill is the episode's reward. A peer is ahead if its rate over the
  last 100 episodes is more than 3 standard errors higher, or if it has done something lately that the
  learner hasn't.
- **One teacher per skill,** and only the steps that led up to that skill are copied.
- **Fading.** If 16 meetings of copying don't close a tenth of the gap, the strength halves. If the learner's
  reward clearly drops, it goes to zero.
- **Recovery.** Strength comes back by 0.05 per meeting without a lesson, so a dropped teacher gets another,
  cautious, try.

## Results

Success averaged over the whole run (the main measure, fixed in the script beforehand), mean of 16 seeds.

| World | No copying | Own experience | Everyone | Earned trust | Gate | Gate minus everyone |
|---|---|---|---|---|---|---|
| One agent is ahead | 0% | 0% | 61% | 62% | 61% | 0 (-1 to 2) |
| The same, and the rest forget halfway | 0% | 0% | 28% | 28% | 25% | -2 (-4 to -1) |
| Each agent is ahead at something else | 25% | 27% | 78% | 65% | 74% | -4 (-5 to -3) |
| Nobody is ahead, and ways differ | 94% | 90% | 68% | 86% | 89% | **+21** (17 to 25) |
| Steering, everyone starts from nothing | 42% | 41% | 60% | 71% | 70% | **+10** (1 to 24) |
| A route that works for half traps the rest | 29% | 39% | 57% | 42% | 44% | -13 (-19 to -7) |
| A bad agent joins halfway | 0% | 0% | 19% | 45% | 54% | **+35** (33 to 36) |
| A bad agent from the start | 0% | 0% | 0% | 36% | 4% | +4 (2 to 5) |

The last column is in points, with a 95% bootstrap interval, paired by seed. In the last tenth of training,
"nobody is ahead" is level at 93% to 95% for every way to share, so copying everyone slowed those agents and
did not ruin them for good. The late bad agent did: 0% for copying everyone, 60% for earned trust and 89% for the gate.

When nobody was ahead, the gate used 7% of its possible copying in the last tenth, and two agents differed on
51% of moves. They differed on 11% when everyone was copied, and on 63% without copying.

## Which parts matter

The same gate with one part changed, averaged over the run:

| Change | Effect |
|---|---|
| Compare on reward, not skill by skill | 26% instead of 74% when each agent leads at something else. No clear change in the others |
| A peer's first lucky success doesn't count | 36% instead of 44% in the trap maze, 65% instead of 70% in steering from nothing |
| Never fade without progress | No change beyond 1 point, except 40% instead of 44% in the trap maze |
| Also copy less as two agents become alike | Worse or level everywhere, and 18% instead of 25% when the others have to relearn |
| With nobody to copy, copy yourself | 83% instead of 89% when nobody is ahead; mixed elsewhere |

Becoming alike is what learning from a better agent looks like, so braking on it also slows good lessons. Asking who is
ahead dealt with clones better than measuring likeness did.

## Limits

- **A bad agent from the start.** Each learner keeps its own record and a blind one has nothing to lose, so
  nothing warns it. Earned trust does better because its agents share what they learn about a teacher.
- The gate believes the skills and rewards that agents report.
- The gate's settings were tried on seeds 100 to 104, and the rule about first successes was added after the
  trap maze failed there. The results above use seeds 0 to 15 and were run once.
- In six worlds some agents start out knowing a way, taught from
  scripted demonstrations.

```bash
python experiments/gate_test.py --seeds 16 --out results/gate.json   # 1,280 runs, about 2.5 hours on 4 cores
uv run --with matplotlib python experiments/plot_gate.py
```
