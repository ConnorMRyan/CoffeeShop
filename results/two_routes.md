# Two equally good routes: does sharing get confused?

Cloning several good solutions at once can average them into a bad one: one
agent goes left round an obstacle, another goes right, and the average goes
straight into it. This experiment checks whether that happens in CoffeeShop, and
whether labelling shared episodes by strategy fixes it.

**Short answer:** it happens when agents only copy, and labels fix it. Once agents
also learn from reward, they settle on one route by themselves and the label
stops helping. In both mazes, sharing whole successful episodes did better than
today's sharing, with or without a label.

![Success by world and kind of sharing](two_routes.png)

*"Today's sharing" on this page means the sharing before the fixes in
[sharing_checks.md](sharing_checks.md).*

## Setup

Three small worlds, each with a left and a right route of equal length. The only
reward is +1 at the goal.

| World | What the agent sees | Can two plans be confused? |
|---|---|---|
| `maze` | The exact cell it is in | Only on the first step. After that, its position shows which route it is on |
| `fog` | Its row and the walls next to it | Yes. Cells along the bottom (and top) look the same but need opposite moves |
| `steer` | Its position; picks one continuous sideways speed | Yes. The average of left and right is straight into the block |

Four kinds of sharing, with 4 agents per population, each with its own network:

- **No sharing.** Gets no demonstrations either.
- **Today's sharing** (`steps`). The method in `scripts/train.py`: the 32
  highest-scoring steps from `SharedExperienceBuffer`, cloned by everyone.
- **Whole episodes, no label** (`episodes`). Successful episodes only.
- **Whole episodes, labelled** (`tagged`). The same pool, but the policy also
  sees a strategy label and keeps one label for a whole episode.

The last two differ only in the label, so comparing them isolates what it does.
Every sharing arm starts with 4 scripted demonstrations of each route.

## Results

Success rate, mean ± standard deviation over 8 seeds, 10,240 training steps per
agent, openness 0.1. Actions are sampled from the policy, as in training.

| | Maze | Fog | Steering |
|---|---|---|---|
| **Copying only** | | | |
| Today's sharing | 40% ± 27 | 85% ± 24 | 24% ± 26 |
| Whole episodes, no label | 100% ± 0 | 87% ± 3 | 30% ± 4 |
| Whole episodes, labelled | 100% ± 0 | 100% ± 0 | 72% ± 5 |
| **Copying plus PPO** | | | |
| No sharing | 39% ± 29 | 44% ± 24 | 58% ± 25 |
| Today's sharing | 81% ± 24 | 73% ± 26 | 44% ± 28 |
| Whole episodes, no label | 100% ± 0 | 100% ± 0 | 56% ± 9 |
| Whole episodes, labelled | 100% ± 0 | 100% ± 0 | 42% ± 13 |

### 1. Averaging is real when agents only copy

- **Steering:** the label lifts success from 30% to 72%. Taking the policy's
  preferred action instead of sampling, it goes from 21% to 99%.
- **Fog:** unlabelled agents usually arrive, but wander: 40 steps on average
  against 17 with the label. The shortest route is 16.
- **Maze:** no difference. An even split at the first step is harmless, because
  every later cell belongs to one route only.

So two good solutions are not enough to cause trouble. The agent also has to be
unable to tell which plan it is on, or be choosing a continuous action.

### 2. Reward learning removes the label's advantage

With PPO running, most unlabelled agents stop mixing routes. In fog and steering, all
64 settled on one route each; in the plain maze, where mixing is harmless, 9 of 32
still used both. In both mazes the two whole-episode arms tie at 100%. In steering, the
labelled arm did worse than the unlabelled one in all 8 seeds.

Labelled agents also stop following the label. After copying only, 96 of 96 agents
took the left route when told left and the right route when told right. With PPO
added, 3 of 96 did. Nothing in the reward asks an agent to obey its label, so PPO
drops the variety that the labels were meant to keep.

Raising openness to 0.5 keeps more of it (34 of 96), and in steering the labelled
arm then averages higher (47% against 34%), but the seeds disagree: 6 better, 2 worse.

### 3. Today's sharing trails whole episodes in the mazes

With PPO it reached 81% and 73%, against 100% for whole episodes. This experiment
does not show why. Two differences could explain it: today's sharing ranks steps by
surprise, not by whether the episode succeeded, and it passes on every agent's
action at that moment, including agents that are failing.

## Limits

- These are toy worlds with one network size and one learning rate, and nothing was
  tuned per arm. They say nothing yet about Crafter, NetHack or Overcooked.
- "No sharing" has no demonstrations, so its gap to the others mixes the value of
  sharing with the value of the demonstrations.
- Sharing here does 8 cloning steps per meeting, where `scripts/train.py` does 1.
- `scripts/train.py` gives all its agents one shared network. This experiment gives
  each its own, as `COFFEESHOP.MD` describes.
- Openness is a weak dial here: the optimizer cancels much of it (see
  [sharing_checks.md](sharing_checks.md)).
- An agent's own successes are labelled with the label it was given, even if it
  took the other route.

## What to try next

Done: see [strategies.md](strategies.md). Teaching the labels before PPO starts keeps both strategies.

## Run it

```bash
python experiments/two_routes.py --seeds 8 --steps 10240 --clone-only   # about 1 minute on 4 cores
python experiments/two_routes.py --seeds 8 --steps 10240                # about 10 minutes
python experiments/two_routes.py --seeds 8 --steps 10240 --omega 0.5 --arms steps episodes tagged
```

Every run is in [two_routes.json](two_routes.json).
