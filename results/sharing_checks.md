# Sanity checks for the sharing path

Quick CPU checks to run before spending GPU time on Crafter or Overcooked.

**Verdict: not ready for a big run.** Blind agents almost never learn the way out from
today's sharing, at any openness. The plumbing itself works: with the same buffer
and the same imitation step, they reach the exit 98% of the time once shared steps
are picked at random instead of by surprise.

| Check | Result |
|---|---|
| A breakthrough outlives 1,000 noise memories | Pass |
| An old breakthrough stops being picked | Pass |
| Fresh experience can enter a buffer full of stale memories | **Fail** |
| One imitation step at openness 0.05 stays small | Pass |
| Openness 1.0 moves the policy further than 0.05 | **Fail** |
| Learned openness can rise as well as fall | **Fail** |
| Needle maze: 0% at openness 0 | Pass |
| Needle maze: success jumps above openness 0 | **Fail** (passes with random picking) |
| Teacher and student: imitation loss falls steadily | **Fail** (passes with random picking) |
| No NaN or runaway values when mixed with PPO | Pass, in all 108 runs |
| Poison drags down today's sharing | Confirmed |
| Filtering or dampening limits the poison | Not run: neither exists in the code yet |

The failing checks that are unit tests are in `tests/test_sharing_plumbing.py`,
marked as known gaps. The suite will fail when one is fixed, as a reminder to
remove its mark.

## What is broken

**1. Only the last step of a success gets shared.** `sample_top` picks the 32 most
surprising steps. The step that earns the reward is always the most surprising, so
with a perfect oracle all 32 picks were copies of that one step: 1 of the 15 cells on
the path. Blind agents learn what to do at the exit and nothing about getting there.

**2. Openness barely works as a dial.** It scales the imitation loss, but the Adam
optimizer then rescales every gradient to a similar size. On a new agent, openness
0.05 and 1.0 produce the same step. It does have some effect once PPO is running,
because both share one optimizer's running averages.

**3. Learned openness can only fall.** Its gradient always points down, whatever is
shared, because lowering openness always lowers the loss. It is off by default.

**4. The buffer fills with stale surprises.** Age counts when picking memories but
not when evicting them. Once full, a buffer of old high-surprise memories turns away
fresh ones, even when the old ones have decayed to almost nothing.

## Needle maze

A 6x6 grid with one hidden 15-step path. Any wrong step ends the episode, so random
play succeeds about once in a billion tries. One scripted oracle and three blind PPO
agents, each with its own network.

Chance of a blind agent reaching the exit after 10,240 steps, mean of 3 seeds, with 8
imitation steps per meeting:

| What is shared | Picked by | Openness 0 | 0.2 | 0.8 |
|---|---|---|---|---|
| Oracle's steps | Surprise (today) | 0% | 0% | 0% |
| Oracle's steps | Random (control) | 0% | 98% | 99% |
| Everyone's steps, as in `train.py` | Surprise (today) | 0% | 0% | 1% |
| Everyone's steps, as in `train.py` | Random (control) | 0% | 27% | 56% |
| Oracle's steps plus poison | Surprise (today) | 0% | 0% | 0% |
| Oracle's steps plus poison | Random (control) | 0% | 82% | 66% |

`scripts/train.py` does 1 imitation step per meeting, not 8. At 1, surprise picking
still gives 0% everywhere. Random picking of the oracle's steps gives 0% at 0.2 and
51% at 0.8, so that is too few steps to rely on.

## Teacher and student

The oracle is the teacher. With random picking at openness 0.8 (8 steps), the
students' imitation loss fell from 1.32 to 0.00 and their policies became identical
(diversity 0.18 without sharing, 0.00 with). That is the expected collapse. With
surprise picking the loss rose, from 1.33 to 1.82.

## Poison

Each meeting a saboteur adds 15 steps, one wrong move per cell with a claimed reward
of 5, next to the oracle's 256 good ones. Surprise picking chose only the saboteur's
steps: 0% of the imitated moves were right, and the students' loss on the correct path
went from 1.37 to 7.22. Under random picking about 10% of the picks were bad, and success
fell from 99% to 66% at openness 0.8.

## Limits

- One toy world and 3 seeds. The failures come from how the code picks and scales, so
  they should carry over, but that has not been measured elsewhere.
- Random picking is a control, not a recommended fix. It works here because the
  oracle never makes a mistake.
- Each agent has its own network here. `scripts/train.py` gives all agents one shared
  network, so nothing in it can show one agent learning from another.

## Run it

```bash
pytest tests/test_sharing_plumbing.py                                            # about 20 seconds
python experiments/sharing_checks.py --scenarios oracle --clone-steps 8 --seeds 1  # about 30 seconds
python experiments/sharing_checks.py --out results/sharing_checks.json           # about 10 minutes
```
