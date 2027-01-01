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

# Third test: a harder kitchen, and sharing whole routes, 10 seeds each way

Finished 2027-01-01: [runs and curves](https://github.com/ConnorMRyan/CoffeeShop/actions/runs/53099298911).
The README gives the arms and the measures chosen beforehand. The `cramped_room`
baseline is reused from the earlier tests. `fixed` in `cramped_room` is the second test above.

| Kitchen and arm | Measure | Period | Arm | No sharing | Difference | 95% bootstrap interval | Permutation p |
|---|---|---|---|---|---|---|---|
| forced_cooperation, `fixed` | soup score | first quarter | 6.1 | 5.5 | +0.6 | -3.5 to +4.7 | 0.785 |
| forced_cooperation, `fixed` | soup score | whole run | 34.5 | 31.4 | +3.1 | -5.8 to +12.9 | 0.561 |
| forced_cooperation, `fixed` | soup score | last 10% | 45.4 | 46.1 | -0.8 | -13.2 to +13.9 | 0.923 |
| forced_cooperation, `fixed` | training return | first quarter | 25.1 | 22.2 | +2.9 | -5.3 to +11.2 | 0.524 |
| forced_cooperation, `fixed` | training return | whole run | 81.7 | 72.2 | +9.6 | +1.1 to +19.0 | 0.058 |
| forced_cooperation, `fixed` | training return | last 10% | 101.9 | 98.4 | +3.5 | -13.9 to +22.1 | 0.727 |
| forced_cooperation, `paths` | soup score | first quarter | 1.9 | 5.5 | -3.6 | -6.9 to -0.7 | 0.035 |
| forced_cooperation, `paths` | soup score | whole run | 58.6 | 31.4 | +27.2 | +20.8 to +35.5 | <0.001 |
| forced_cooperation, `paths` | soup score | last 10% | 109.1 | 46.1 | +62.9 | +52.7 to +75.6 | <0.001 |
| forced_cooperation, `paths` | training return | first quarter | 23.5 | 22.2 | +1.3 | -5.6 to +7.8 | 0.718 |
| forced_cooperation, `paths` | training return | whole run | 124.1 | 72.2 | +52.0 | +44.0 to +60.8 | <0.001 |
| forced_cooperation, `paths` | training return | last 10% | 210.9 | 98.4 | +112.5 | +97.5 to +128.8 | <0.001 |
| cramped_room, `paths` | soup score | first quarter | 2.8 | 34.6 | -31.7 | -36.6 to -26.9 | <0.001 |
| cramped_room, `paths` | soup score | whole run | 65.7 | 57.0 | +8.6 | +1.3 to +15.3 | 0.036 |
| cramped_room, `paths` | soup score | last 10% | 151.9 | 68.6 | +83.3 | +71.9 to +93.2 | <0.001 |

Whole-run soup score by seed:

| Seed | forced, `fixed` | forced, `paths` | forced, no sharing | cramped, `paths` | cramped, no sharing |
|---|---|---|---|---|---|
| 0 | 42.4 | 62.2 | 41.3 | 70.2 | 59.4 |
| 1 | 42.4 | 57.5 | 36.1 | 45.6 | 63.1 |
| 2 | 48.3 | 64.3 | 36.5 | 68.6 | 51.2 |
| 3 | 32.8 | 51.9 | 36.7 | 55 | 72.7 |
| 4 | 13.8 | 64.5 | 28.7 | 67 | 47.8 |
| 5 | 38.3 | 50.4 | 37.7 | 63.8 | 48.5 |
| 6 | 19.6 | 55.5 | 35.5 | 73.8 | 53.9 |
| 7 | 33.2 | 62 | 34.1 | 71 | 56.1 |
| 8 | 34.7 | 58.6 | 27.2 | 75.8 | 56 |
| 9 | 39.7 | 58.8 | 0 | 65.8 | 61.8 |
| **Mean** | **34.5** | **58.6** | **31.4** | **65.7** | **57.0** |

`paths` beat no sharing on the main measure in both kitchens, by a wide margin at
the end of training, after a slower start. `fixed` again showed no clear benefit in soup score.

Limits:

- `paths` also gives each agent extra imitation updates with their own optimizer,
  which the baseline lacks. This test cannot tell whether the gain comes from other
  agents' experience or from those updates. The `own` arm tests that.
- `fixed` mostly copied steps that were already rewarded (81% in the second half of a
  10k-step check), so the first two tests do not speak to sharing whole routes.
- p values are not adjusted for the number of comparisons.

# Fourth test: is it the sharing? 10 seeds each way

Finished 2027-01-01: [runs and curves](https://github.com/ConnorMRyan/CoffeeShop/actions/runs/53146272608).
`own` makes the same number of imitation updates as `paths`, from the agent's own steps only.
The main measure, chosen beforehand, is whole-run soup score, `paths` against `own`.

| Kitchen | Comparison | Period | First | Second | Difference | 95% bootstrap interval | Permutation p |
|---|---|---|---|---|---|---|---|
| forced_cooperation | `paths` minus `own` | first quarter | 1.9 | 2.5 | -0.6 | -3.6 to +1.9 | 0.708 |
| forced_cooperation | `paths` minus `own` | whole run | 58.6 | 33.4 | +25.2 | +17.5 to +34.0 | <0.001 |
| forced_cooperation | `paths` minus `own` | last 10% | 109.1 | 57.5 | +51.5 | +42.0 to +65.1 | <0.001 |
| forced_cooperation | `own` minus `baseline` | first quarter | 2.5 | 5.5 | -3.0 | -7.2 to +1.4 | 0.197 |
| forced_cooperation | `own` minus `baseline` | whole run | 33.4 | 31.4 | +2.0 | -8.4 to +12.7 | 0.713 |
| forced_cooperation | `own` minus `baseline` | last 10% | 57.5 | 46.1 | +11.4 | -4.8 to +27.2 | 0.230 |
| cramped_room | `paths` minus `own` | first quarter | 2.8 | 72.5 | -69.7 | -83.7 to -53.7 | <0.001 |
| cramped_room | `paths` minus `own` | whole run | 65.7 | 135.2 | -69.5 | -79.4 to -58.8 | <0.001 |
| cramped_room | `paths` minus `own` | last 10% | 151.9 | 163.8 | -11.9 | -20.6 to -2.4 | 0.027 |
| cramped_room | `own` minus `baseline` | first quarter | 72.5 | 34.6 | +37.9 | +21.2 to +52.8 | 0.001 |
| cramped_room | `own` minus `baseline` | whole run | 135.2 | 57.0 | +78.2 | +67.8 to +87.1 | <0.001 |
| cramped_room | `own` minus `baseline` | last 10% | 163.8 | 68.6 | +95.2 | +82.6 to +105.9 | <0.001 |

Whole-run soup score of `own` by seed (the other arms are above):

| Seed | forced_cooperation | cramped_room |
|---|---|---|
| 0 | 30.7 | 144 |
| 1 | 37.7 | 128.2 |
| 2 | 25 | 146.3 |
| 3 | 48.1 | 114 |
| 4 | 46.5 | 142.5 |
| 5 | 30.3 | 105 |
| 6 | 46 | 137.2 |
| 7 | 36.8 | 148.5 |
| 8 | 2.3 | 145.7 |
| 9 | 30.6 | 140.7 |
| **Mean** | **33.4** | **135.2** |

The answer depends on the kitchen:

- `forced_cooperation`: sharing beat learning from own steps, and own steps alone gave
  no clear benefit over the baseline. The extra updates do not explain the gain there.
- `cramped_room`: the reverse. Own steps beat sharing throughout, so the gain of `paths`
  over the baseline in the third test is not evidence for sharing.

Limits: two kitchens and one setting of each method. The `own` pool holds one agent's
rollouts and the `paths` pool three, so pool size differs along with whose steps they are.
Why the kitchens differ was not tested. p values are not adjusted for the number of comparisons.
