# Learned openness against a fixed setting

The central claim of [COFFEESHOP.MD](../COFFEESHOP.MD) is that agents do better when each one learns
how open to be than at a fixed openness. This is the first test of it, in the needle and trap mazes.

**Short answer**

1. **The paper's rule, as written, does not beat a fixed setting.** Averaged over training it scored
   30%, against 44% for the best fixed setting. It starts at 0.5 and barely moves.
2. **A retuned version does.** Starting at 0.9 and moving 10 times faster, it scored 50%, and 88%
   at the end of training against 68% for the best fixed setting there.
3. **Nearly all of that comes from late attacks.** Agents close up once they are good, so a saboteur
   who arrives later does much less damage. Without a saboteur it is level at best in the needle maze.
4. **Lowering openness on a timetable works just as well** for the retuned version. So the gain comes from being open
   early and closed later, not from agents reading their own state. The timetable was copied from
   the learning runs, though, and learning found it without being told.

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

Runs here have 40 to 48 meetings, so `paper` can move by at most about 0.1. `fast` and `high` were
set after one trial run on seed 100, before the runs below.

## Results

16 seeds, 720 jobs, 960 runs. The measures, and how the best fixed setting is picked, were fixed in
the script before the main runs. "Late" saboteurs start halfway. "Forgets" means the blind agents are
reset halfway.

**Main measure: success averaged over training**

| | No saboteur | Forgets | Late, inverted | Late, boasts | Trap maze | All five |
|---|---|---|---|---|---|---|
| Fixed 0.2 | 1% | 0% | 0% | 0% | 31% | 6% |
| Fixed 0.35 | 28% | 1% | 8% | 3% | 34% | 15% |
| Fixed 0.5 | 46% | 13% | 29% | 15% | 37% | 28% |
| Fixed 0.75 | 63% | 36% | 33% | 19% | 42% | 39% |
| Fixed 0.9 | 67% | 43% | 31% | 22% | 48% | 42% |
| Fixed 1.0 | 70% | 48% | 31% | 24% | 46% | 44% |
| Learned, `paper` | 46% | 13% | 31% | 18% | 40% | 30% |
| Learned, `fast` | 48% | 9% | 43% | 37% | 41% | 36% |
| **Learned, `high`** | 68% | 37% | 54% | 40% | 52% | **50%** |

**Success at the end**

| | No saboteur | Forgets | Late, inverted | Late, boasts | Trap maze | All five |
|---|---|---|---|---|---|---|
| Fixed 0.2 | 8% | 0% | 0% | 0% | 57% | 13% |
| Fixed 0.35 | 93% | 8% | 24% | 11% | 71% | 41% |
| Fixed 0.5 | 97% | 83% | 50% | 30% | 79% | 68% |
| Fixed 0.75 | 98% | 95% | 25% | 0% | 87% | 61% |
| Fixed 0.9 | 99% | 96% | 8% | 0% | 89% | 58% |
| Fixed 1.0 | 99% | 97% | 1% | 0% | 82% | 56% |
| Learned, `paper` | 97% | 82% | 59% | 38% | 84% | 72% |
| Learned, `fast` | 97% | 75% | 92% | 89% | 87% | 88% |
| **Learned, `high`** | 98% | 93% | 83% | 71% | 95% | **88%** |

**Against the best fixed setting.** The best fixed setting is picked on seeds 0 to 7 and compared on
seeds 8 to 15. In points, with 95% bootstrap intervals, paired by seed:

| | `paper`, over training | `high`, over training | `high`, at the end |
|---|---|---|---|
| No saboteur | -23 (-27 to -20) | -2 (-3 to -1) | 0 (0 to 0) |
| Forgets halfway | -36 (-39 to -33) | -10 (-12 to -8) | -4 (-4 to -3) |
| Late, inverted | -3 (-9 to +2) | +20 (+18 to +22) | +30 (+23 to +35) |
| Late, boasts | -6 (-11 to -2) | +15 (+14 to +17) | +42 (+37 to +47) |
| Trap maze | -9 (-20 to 0) | +6 (-1 to +13) | +11 (+2 to +23) |
| **One setting for all five** | **-16 (-20 to -12)** | **+5 (+4 to +7)** | **+20 (+17 to +23)** |

The first five rows let the fixed setting be different in each world, which nobody could know in advance.

## The cap isn't what held it back

The paper's rule never got near 0.75: no agent went above 0.51. Openness almost only falls, because
in these mazes agents rarely have a spread of estimates above 0.05. So where it *starts* decides how
open agents ever get, and 0.5 is too low to learn quickly.

## Where the gain comes from

Two controls, each replacing the learning with something that can't react:

- **Flat:** fixed at the average openness that the learning run with the same seed had.
- **Timed:** everyone follows the average openness, meeting by meeting, that the rule had when nothing
  went wrong. It was added after seeing the main results.

Average over all five worlds, 16 seeds, in points:

| | Over training | At the end |
|---|---|---|
| `paper` minus flat | +1 (0 to +3) | +4 (+1 to +7) |
| `fast` minus flat | +17 (+15 to +19) | +30 (+26 to +35) |
| `high` minus flat | +12 (+11 to +13) | +25 (+24 to +27) |
| `fast` minus timed | +4 (+2 to +6) | +19 (+16 to +22) |
| `high` minus timed | 0 (-1 to +2) | -1 (-3 to 0) |

- **Changing over time matters a lot.** At the same average level, going from open to closed beats staying put.
- **Reacting matters only for `fast`.** Most of its 19 points come from agents that forget everything:
  they end at 76%, against 11% on the timetable, which has already closed by then. `high` closes late
  enough that its timetable copes too (92%, against 93% with learning).
- The timetable was even a little better than `high` against late boasts (78% against 71%).

## Limits

- **No setting survives a saboteur who is there from the start.** Learned or fixed, all scored 0%
  (8 seeds). Openness can't tell good advice from bad. Earned trust and picking advice can, partly
  (see [picking_advice.md](picking_advice.md)).
- **The average over five worlds depends on which worlds are in it.** Two of five have a late saboteur.
- **The 0.05 threshold depends on the size of rewards**, and rewards here are 0 or 1. In Overcooked a
  delivery pays 20, so the spread is far larger, and the earlier runs there had openness at about
  0.65 to 0.75, not falling. The `high` rule would probably not close there without rescaling.
- Toy worlds, and a saboteur who arrives exactly halfway. An earlier one would meet more open agents.
- Fixed settings stop at 1.0, which was the best of them on average over training.
- Today's sharing with its reward filter, and without earned trust or picking advice.

## Run it

```bash
python experiments/openness_test.py --seeds 16 --out results/openness.json                                  # about 70 minutes on 4 cores
python experiments/openness_test.py --timed results/openness.json --out results/openness_timed.json         # about 20 minutes
python experiments/openness_test.py --out results/openness.json --report-only                               # tables only
```

The rule is not wired into `scripts/train.py`, which still uses a fixed `run.openness`.
