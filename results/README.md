# CoffeeShop — Experiment Results

All runs use the configs in `configs/experiments/`. Metrics are episode reward
(mean over last 100 episodes) unless otherwise noted.

## Two routes (toy world)

Does sharing get confused by two equally good solutions? See [two_routes.md](two_routes.md).
How to keep both solutions alive once agents learn from reward: [strategies.md](strategies.md).

## Sharing sanity checks

Does the sharing path work, before spending GPU time on it? See [sharing_checks.md](sharing_checks.md).
Which of the fixes mattered, switched on one at a time: [fix_ablation.md](fix_ablation.md).
Why copying is now four times faster at the default openness: [openness.md](openness.md).

## Poison test

Can one bad agent take over the sharing, and do the defences help? See [poison_test.md](poison_test.md).

## Picking advice

Should each agent check shared moves against its own experience? See [picking_advice.md](picking_advice.md).

## Learned openness

Does learning how open to be beat a fixed setting, as the paper claims? See [learned_openness.md](learned_openness.md).

## Crafter

| Run | Config | Seed | Steps | Mean Reward | Notes |
|-----|--------|------|-------|-------------|-------|
| VanillaCrafter | `baseline_vanilla_ppo_crafter.yaml` | 0 | 1M | TODO | Baseline |
| CoffeeShop_Crafter | `coffeeshop_crafter_comparison.yaml` | 0 | 1M | TODO | Social enabled |

## Overcooked — cramped_room

| Run | Config | Seed | Steps | Mean Reward | Notes |
|-----|--------|------|-------|-------------|-------|
| CoffeeShop_Overcooked_Cramped | `coffeeshop_overcooked_cramped.yaml` | 42 | 2M | TODO | Social enabled |

## Notes

- All runs on Connor-PC (local GPU)
- TensorBoard logs in `checkpoints/{run_name}/tb/`
- To view: `tensorboard --logdir checkpoints/`
