# Learned openness against a fixed setting

The central claim of [COFFEESHOP.MD](../COFFEESHOP.MD) is that agents do better when each one learns
how open to be than at a fixed openness. This is the first test of it, in the needle and trap mazes.

It was run twice, because the default copying rate (`agent.bc_lr`) rose from 0.001 to 0.004 during
the work (see [openness.md](openness.md)). That makes the same openness four times as strong. **The
second run uses today's rate, so read that one first.**

**Short answer, at today's rate**

1. **The paper's rule, as written, does not beat a fixed setting.** Averaged over training it scored
   53%, against 60% for the best fixed setting. It moves too slowly to change much.
2. **Moving 10 times faster, it does:** 65% over training, and 88% at the end against 61%.
3. **All of that comes from late attacks.** Agents close up once they are good, so a saboteur who
   arrives later does far less damage. Without a saboteur a fixed setting did as well or better, and
   in the trap maze clearly better (93% against 65% at the end).
4. **A timetable does much of the same job.** Lowering everyone's openness on a schedule protects
   just as well. Learning added something only when agents had to start over.
5. **The rule needs tuning.** The version that won at the old rate, `high`, lost at today's.

## The rule

`core_marl/openness.py`, brought over from the original implementation (commit `ca9e548`). At each
meeting an agent looks at the spread (variance) of its own value estimates since the last one:

- Above 0.05: openness goes up, by less if the mediator's critic is doing badly.
- Otherwise: openness goes down.
- No reward at all and almost no spread: back to the start.

| | Starts at | Limits | Step per meeting (logits) |
|---|---|---|---|
| `paper` | 0.5 | 0.05 to 0.75 | 0.01 |
| `fast` | 0.5 | 0.05 to 0.75 | 0.1 |
| `high` | 0.9 | 0.05 to 0.95 | 0.1 |

Runs have 40 to 48 meetings, so `paper` can move by at most about 0.1. `fast` and `high` were set
after one trial run on seed 100 at the old rate, before any of the runs below.

## Results at today's rate (0.004)

16 seeds, 720 runs. The measures, and how the best fixed setting is picked, were fixed in the script
before the first runs. "Late" saboteurs start halfway. "Forgets" means the blind agents are reset halfway.

**Main measure: success averaged over training**

| | No saboteur | Forgets | Late, inverted | Late, boasts | Trap maze | All five |
|---|---|---|---|---|---|---|
| Fixed 0.05 | 1% | 0% | 0% | 0% | 31% | 6% |
| Fixed 0.1 | 35% | 4% | 16% | 9% | 35% | 20% |
| Fixed 0.2 (default) | 65% | 39% | 33% | 21% | 48% | 41% |
| Fixed 0.35 | 78% | 60% | 34% | 30% | 47% | 50% |
| Fixed 0.5 | 83% | 70% | 38% | 35% | 43% | 54% |
| Fixed 1.0 | 91% | 84% | 43% | 41% | 42% | 60% |
| Learned, `paper` | 83% | 69% | 38% | 35% | 39% | 53% |
| **Learned, `fast`** | 82% | 49% | 80% | 76% | 36% | **65%** |
| Learned, `high` | 90% | 76% | 49% | 42% | 43% | 60% |

**Success at the end**

| | No saboteur | Forgets | Late, inverted | Late, boasts | Trap maze | All five |
|---|---|---|---|---|---|---|
| Fixed 0.05 | 13% | 0% | 0% | 0% | 56% | 14% |
| Fixed 0.1 | 95% | 38% | 43% | 23% | 71% | 54% |
| Fixed 0.2 (default) | 98% | 95% | 18% | 0% | 93% | 61% |
| Fixed 0.35 | 99% | 97% | 0% | 0% | 86% | 56% |
| Fixed 0.5 | 99% | 98% | 0% | 0% | 77% | 55% |
| Fixed 1.0 | 100% | 97% | 0% | 0% | 68% | 53% |
| Learned, `paper` | 99% | 98% | 0% | 0% | 65% | 53% |
| **Learned, `fast`** | 99% | 94% | 93% | 90% | 65% | **88%** |
| Learned, `high` | 99% | 97% | 17% | 0% | 72% | 57% |

**Against the best fixed setting.** The best fixed setting is picked on seeds 0 to 7 and compared on
seeds 8 to 15. In points, with 95% bootstrap intervals, paired by seed:

| | `paper`, over training | `fast`, over training | `fast`, at the end |
|---|---|---|---|
| No saboteur | -8 (-9 to -8) | -9 (-10 to -9) | -1 (-1 to -1) |
| Forgets halfway | -15 (-16 to -14) | -34 (-37 to -32) | 0 (-5 to +9) |
| Late, inverted | -5 (-6 to -5) | +36 (+35 to +36) | +59 (+43 to +74) |
| Late, boasts | -6 (-7 to -6) | +34 (+33 to +35) | +73 (+62 to +84) |
| Trap maze | -7 (-13 to -1) | -13 (-21 to -5) | -33 (-40 to -25) |
| **One setting for all five** | **-8 (-11 to -4)** | **+3 (+1 to +6)** | **+26 (+25 to +28)** |

The first five rows let the fixed setting be different in each world, which nobody could know in advance.

## Is it learning, or just closing over time?

**Timed** replaces learning with something that can't react: everyone follows the average openness,
meeting by meeting, that the rule had when nothing went wrong. It was added after seeing the first
results at the old rate. 16 seeds:

| Success at the end | `fast` | `fast`, timed | `high` | `high`, timed |
|---|---|---|---|---|
| No saboteur | 99% | 99% | 99% | 99% |
| Forgets halfway | **94%** | 48% | 97% | 96% |
| Late, inverted | 93% | 94% | 17% | **78%** |
| Late, boasts | 90% | 90% | 0% | 0% |
| Trap maze | 65% | 72% | 72% | 75% |
| All five | **88%** | 81% | 57% | **70%** |

- **Against late attacks the timetable protects just as well.** What helps is being closed by then.
- **Learning helps when agents start over.** `fast` opens again after they forget. The timetable has closed.
- **Learning can also backfire.** `high` is still about half open when the saboteur arrives. Once bad advice
  stops agents from scoring, the rule takes them for stuck and resets openness to its start: back to 0.9
  against boasts, and about 0.5 against the other saboteur. That lets in more bad advice.
- The timetables were copied from learning runs. Without those, someone has to guess when to close.

## Results at the old rate (0.001)

16 seeds, 960 runs, same five worlds. Average over all five:

| | Over training | At the end |
|---|---|---|
| Fixed 0.2 | 6% | 13% |
| Fixed 0.35 | 15% | 41% |
| Fixed 0.5 | 28% | 68% |
| Fixed 0.75 | 39% | 61% |
| Fixed 0.9 | 42% | 58% |
| Fixed 1.0 | 44% | 56% |
| Learned, `paper` | 30% | 72% |
| Learned, `fast` | 36% | 88% |
| Learned, `high` | 50% | 88% |

- **Same verdict on the paper's rule:** 16 points behind the best fixed setting over training (12 to 20).
- **A different winner:** `high` beat the best fixed setting by 5 points (4 to 7), while `fast` was 10
  behind. With slow copying, agents need to start very open.
- **Changing over time matters.** Fixed at its own average openness, `high` lost 12 points over training
  and 25 at the end; `fast` lost 17 and 30.
- `high` and its timetable were level (0 points over training, -1 at the end).

## Did the 0.75 cap matter?

Not for the paper's rule. No agent went above 0.51 at the old rate or 0.56 at today's. In these mazes the
spread is rarely above 0.05, so openness mostly falls. `fast` did touch the cap in the trap maze.

## Limits

- **No setting survives a saboteur who is there from the start.** Learned or fixed, all scored 0%
  (8 seeds, both rates). Openness can't tell good advice from bad. Earned trust and picking advice can,
  partly (see [picking_advice.md](picking_advice.md)).
- **The average depends on which worlds are in it.** Two of five have a late saboteur. Without those
  two, a fixed setting wins at today's rate.
- **`fast` was one of three rules tried.** It was not tuned for today's rate, but it was not singled out
  in advance either.
- **The 0.05 threshold depends on the size of rewards**, and rewards here are 0 or 1. In Overcooked a
  delivery pays 20, so the spread is far larger, and the first runs there had openness at about 0.65 to
  0.75. The rule would probably not close there without rescaling.
- Toy worlds, small networks, and a saboteur who arrives exactly halfway.
- Fixed settings stop at 1.0, which was the best of them on average over training.
- Sharing with its reward filter, and without earned trust or picking advice.

## Run it

```bash
R="python experiments/openness_test.py"      # times are for 4 cores
D=results/learned_openness
$R --bc-lr 4e-3 --out ${D}_fast_copying.json                                                  # about 55 minutes
$R --bc-lr 4e-3 --timed ${D}_fast_copying.json --out ${D}_fast_copying_timed.json             # about 18 minutes
$R --out $D.json                                                                              # old rate, about 70 minutes
$R --timed $D.json --out ${D}_timed.json                                                      # about 20 minutes
$R --out ${D}_fast_copying.json --report-only                                                 # tables only
```

The rule is not wired into `scripts/train.py`, which still uses a fixed `run.openness`.
