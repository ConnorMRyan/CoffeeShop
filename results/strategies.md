# Keeping two strategies apart

The [two-route study](two_routes.md) left two problems. Cloning two good solutions at once
averages them. Strategy labels fix that, but once agents also learn from reward (PPO), they
settle on one route and ignore the label. This page tests three ways round that.

**Short answer**

1. **One teacher at a time avoids averaging, without labels.** This works only if each teacher
   sticks to one strategy. Earned trust did no better than picking a teacher at random.
2. **Paying agents to follow their label doesn't work on its own.** Most had already settled on
   one route.
3. **Order matters most.** Teach agents to follow labels first, then switch PPO on, and the
   strategies survive. The reward then helps them last once sharing stops.

Same three worlds as before: `maze`, `fog` and `steer`. Each result is 8 seeds of 4 agents, with
10,240 training steps per agent and openness 0.1, unless it says otherwise. Success is with
actions sampled from the policy.

## 1. One teacher at a time, no labels

Two scripted demonstrators, one per route. Steering is the world where averaging hurts most:

| Steering, success | Copying only | Copying plus PPO |
|---|---|---|
| Everyone's episodes mixed, no label | 30% | 56% |
| One random teacher, kept for good | 68% | 69% |
| Earned trust picks the teacher | 57% | 69% |
| Earned trust, but the one demonstrator plays both routes | 29% | 58% |
| Strategy labels | 72% | 42% |

- Earned trust beat mixed episodes in 8 of 8 seeds, both with and without PPO.
- The gain comes from having one teacher, not from trust. Copying only, a random fixed teacher
  did better than earned trust in 7 of 8 seeds, which fits trust's habit of changing teachers
  when a skill is slow to learn.
- With a demonstrator who plays both routes, the averaging comes straight back.
- It doesn't keep variety. Each agent learns one route. With PPO, both routes were still in use in
  15 of 24 populations under earned trust, 18 with random teachers and 14 with mixed episodes.
  Copying only, in steering, trust is shared, and all 8 populations ended up on a single route.

In fog, copying only, it took success from 87% to 99%. With PPO every sharing method here reached
100% in the maze and fog, so those worlds can't tell them apart.

## 2. A reward for following the label

A win on the labelled route pays 1 extra, doubling the reward. "Obeys" counts agents that mostly
go left when told left and right when told right, out of 96 (32 per world).

| | Obeys | Maze | Fog | Steering |
|---|---|---|---|---|
| Labels only | 3 | 100% | 100% | 42% |
| Labels, wins shared under the route really taken | 16 | 100% | 100% | 36% |
| Reward | 3 | 98% | 99% | 39% |
| Reward and relabelled wins | 20 | 97% | 97% | 38% |
| The same, with a learned judge | 19 | 97% | 100% | 38% |

The reward alone changed nothing. The likely reason is that an agent that always goes left never
tries going right, so it never finds the bonus.

Stronger copying helps it. At openness 0.5, 34 agents obeyed with labels only, 46 with the reward,
and 65 with the reward and relabelled wins, which also did best in steering (69%).

The learned judge is a small classifier trained on the demonstrations. It agreed with the true
route on more than 99% of wins, so the reward doesn't need a hand-written definition of "route".
These routes are easy to tell apart, though.

## 3. Labels first, PPO second

This was added after seeing part 2. Agents only copy for 10,240 steps, until they follow their
labels. Then PPO starts, and sharing carries on.

| | Obeys | Maze | Fog | Steering |
|---|---|---|---|---|
| Both from the start, labels only | 3 | 100% | 100% | 42% |
| Labels first, then PPO | 87 | 100% | 100% | 89% |
| Labels first, then PPO with the reward | 93 | 98% | 100% | 91% |
| Mixed episodes first, then PPO, no labels | - | 100% | 100% | 75% |

Steering went from 42% to 89%, better in 8 of 8 seeds. These agents train for twice as many steps
in total, but the extra half is copying only.

### Does it last without sharing?

The same start, then sharing is switched off and PPO runs for 30,720 steps:

| | Obeys | Maze | Fog | Steering | Success in maze / fog / steering |
|---|---|---|---|---|---|
| Labels only | 53 | 3 of 32 | 19 of 32 | 31 of 32 | 100% / 100% / 94% |
| With the reward | 81 | 23 of 32 | 26 of 32 | 32 of 32 | 99% / 100% / 96% |

Here the reward earns its place. Without it, PPO slowly wears the labels away, fastest in the
maze. With it, most agents keep both strategies, at almost no cost in success.

## Suggested recipe

1. Seed the pool with a few labelled examples of each strategy.
2. Copy only, until agents follow their labels.
3. Then start PPO, with a bonus for following the label, and keep sharing.

Without labels, copy one teacher at a time, and expect each agent to end up with one strategy.

## Limits

- Toy worlds with exactly two known strategies, seeded by perfect demonstrations. Nothing here
  finds a first success, or discovers a new strategy.
- One bonus size (1.0) and one warmup length were tried. Neither was tuned.
- Part 3 was designed after seeing part 2, on the same 8 seeds.
- "Obeys" only asks for the labelled route most of the time.

## Run it

```bash
R="python experiments/two_routes.py --seeds 8"
$R --clone-only --arms one-teacher trust trust-mixed                 # about 3 minutes on 4 cores
$R --arms one-teacher trust trust-mixed                              # about 8 minutes
$R --arms relabel reward reward-relabel learned                      # about 10 minutes
$R --arms reward reward-relabel --omega 0.5                          # about 5 minutes
$R --arms tagged reward reward-relabel episodes --warmup 10240       # about 12 minutes
$R --arms tagged reward --warmup 10240 --seed-only --steps 30720     # about 15 minutes
```

The new runs are in [strategies.json](strategies.json). The "mixed episodes" and "labels only" rows
without a warmup come from [two_routes.json](two_routes.json).
