# Results: Overcooked cramped_room, 2M steps, 5 seeds each way

Run on GitHub Actions on 2026-12-31: [runs](https://github.com/ConnorMRyan/CoffeeShop/actions/runs/53055658180),
[curves](https://github.com/ConnorMRyan/CoffeeShop/actions/runs/53078138755).
Score is soup-delivery reward per episode for a kitchen, averaged over two environments.

| Seed | Sharing, whole run | No sharing, whole run | Sharing, last 10% | No sharing, last 10% |
|---|---|---|---|---|
| 0 | 47.3 | 59.4 | 42.6 | 67.5 |
| 1 | 60.4 | 63.1 | 40.4 | 78.2 |
| 2 | 76.3 | 51.2 | 102.6 | 49.2 |
| 3 | 47.7 | 72.7 | 52.2 | 107.0 |
| 4 | 50.5 | 47.8 | 55.4 | 52.0 |
| **Mean** | **56.4** | **58.8** | **58.7** | **70.8** |

| Period | Sharing minus no sharing | 95% bootstrap interval | Permutation p |
|---|---|---|---|
| First quarter | -3.5 | -14.3 to +8.1 | 0.60 |
| Whole run | -2.4 | -14.0 to +10.7 | 0.77 |
| Last 10% | -12.1 | -38.3 to +15.9 | 0.44 |

No benefit from sharing was detected. Five seeds cannot rule out a moderate
effect either way.

Sharing was active but weak. In the second half of training the
behaviour-cloning loss averaged 0.0015 to 0.05 and was multiplied by about 0.1
(openness about 0.65 to 0.75, times a quality gate stuck at 0.135).

# Second test: corrected sharing, 10 seeds each way

Finished 2027-01-01: [runs and curves](https://github.com/ConnorMRyan/CoffeeShop/actions/runs/53078698347).
Same setup, with `mediator.sharing_fixes=true` (see the README). Baseline seeds
0 to 4 come from the first test. The main measure, chosen beforehand, is the whole-run mean.

| Seed | Corrected sharing, whole run | No sharing, whole run | Corrected sharing, last 10% | No sharing, last 10% |
|---|---|---|---|---|
| 0 | 54.7 | 59.4 | 78.4 | 67.5 |
| 1 | 58.8 | 63.1 | 72.7 | 78.2 |
| 2 | 68.4 | 51.2 | 81.6 | 49.2 |
| 3 | 28.6 | 72.7 | 66.0 | 107.0 |
| 4 | 74.2 | 47.8 | 82.9 | 52.0 |
| 5 | 48.1 | 48.5 | 83.7 | 69.2 |
| 6 | 44.5 | 53.9 | 68.7 | 63.4 |
| 7 | 50.9 | 56.1 | 63.7 | 63.7 |
| 8 | 34.4 | 56.0 | 38.8 | 66.6 |
| 9 | 59.6 | 61.8 | 80.5 | 69.4 |
| **Mean** | **52.2** | **57.0** | **71.7** | **68.6** |

| Period | Corrected sharing minus no sharing | 95% bootstrap interval | Permutation p |
|---|---|---|---|
| First quarter | -12.3 | -20.8 to -3.9 | 0.014 |
| **Whole run (main measure)** | **-4.8** | **-14.6 to +4.3** | **0.35** |
| Last 10% | +3.1 | -10.3 to +14.4 | 0.66 |

No overall benefit was detected. Corrected sharing appears to slow early
learning. That p value is not adjusted for looking at three periods; with a
Bonferroni correction it is about 0.04.

The fix did make sharing stronger: the quality gate stayed between about 0.62
and 0.75 in every run, against 0.135 in the second half of the first test.
