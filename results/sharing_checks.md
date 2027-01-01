# Sanity checks for the sharing path

Quick CPU checks to run before spending GPU time on Crafter or Overcooked.

**Verdict: clean sharing now works; poisoned sharing does not.** The first round of
checks found that blind agents almost never learned from shared experience. After the
fixes below, they go from 0% to 98% in a maze they can't solve by chance. One bad
agent can still take over what everyone learns, so treat that as open before any run
where agents may share misleading rewards.

The copying rate has since gone up four times, so the default openness of 0.2 now reaches 98%:
see [openness.md](openness.md).

Later runs switched each fix on and off: the new picking rule does all the work in this maze.
See [fix_ablation.md](fix_ablation.md).

## After the fixes

Chance of a blind agent reaching the exit after 10,240 steps, mean of 3 seeds, with 8
imitation steps per meeting:

| What is shared | Openness 0 | 0.2 | 0.8 |
|---|---|---|---|
| Oracle's steps, before | 0% | 0% | 0% |
| Oracle's steps, now | 0% | 9% | 98% |
| Everyone's steps, before | 0% | 0% | 1% |
| Everyone's steps, now | 0% | 6% | 98% |
| Oracle's steps plus poison, now | 0% | 0% | 0% |

- **Picking.** A step is now rated by how much better things went from there on than
  the critic expected, and drawn in proportion to that (`rate_experience` and
  `SharedExperienceBuffer.sample`). The whole way to a success gets credit, and steps
  that led to a letdown get none. With everyone's steps shared, every move imitated in
  the last meeting was a correct one.
- **Openness.** It now sets the size of the imitation step, through an optimizer of its
  own. At 0 nothing moves. Lower openness is slower, not stuck: with 30,720 steps, 0.2
  reached 99% on both of 2 seeds. 0.1 reached 33% on one and 0% on the other, so the
  default is now 0.2.
- **Eviction.** A full buffer now drops the memory worth least today, age included.
- **Separate networks.** `scripts/train.py` gives each agent its own network. Older
  checkpoints still load: every agent starts from the saved one.
- **Imitation steps.** `scripts/train.py` now does 8 per meeting (`run.imitation_steps`),
  up from 1. One step per meeting stayed at 0% in this maze.

Still open:

- **Poison.** A saboteur's claimed reward of 5 beats the real reward of 1, so nearly all
  imitated moves are bad. The reward filter and gossip dampener have since been built and
  don't stop it: see [poison_test.md](poison_test.md).
- **Learned openness** can still only fall. It needs a rule for when to rise, such as the
  uncertainty rule in `COFFEESHOP.MD`. It is off by default.
- **Before the first success,** small errors in the critic's estimates still get shared
  as if they were good news.

The rest of this page is the first round, which describes the code before the fixes.

## First round: what the checks found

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
| Poison drags down sharing | Confirmed |
| Filtering or dampening limits the poison | Not run in this round: see [poison_test.md](poison_test.md) |

The unit checks are in `tests/test_sharing_plumbing.py`. Only learned openness still
fails there, marked as an expected failure.

## What was broken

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
| Oracle's steps | Surprise | 0% | 0% | 0% |
| Oracle's steps | Random (control) | 0% | 98% | 99% |
| Everyone's steps, as in `train.py` | Surprise | 0% | 0% | 1% |
| Everyone's steps, as in `train.py` | Random (control) | 0% | 27% | 56% |
| Oracle's steps plus poison | Surprise | 0% | 0% | 0% |
| Oracle's steps plus poison | Random (control) | 0% | 82% | 66% |

`scripts/train.py` did 1 imitation step per meeting, not 8. At 1, surprise picking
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

## Run it

```bash
pytest tests/test_sharing_plumbing.py                         # under a minute
python experiments/sharing_checks.py --picks better --out results/sharing_checks_fixed.json   # about 5 minutes
python scripts/train.py env=needle run.steps=5000             # the real training script, on CPU
```

`sharing_checks_fixed.json` holds the runs after the fixes, `sharing_checks.json` the
first round. `--picks top random` runs the old ways of sharing, but to reproduce the
first round exactly, use the commit that added it: eviction has changed since.
