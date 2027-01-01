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
