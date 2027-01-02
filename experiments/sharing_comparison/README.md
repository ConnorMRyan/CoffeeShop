# Does experience sharing help?

A fair rerun of the April 2026 Overcooked comparison. This folder is a
self-contained copy of the full sharing code from commit `ca9e548` (separate
agents, learned openness, Gossip Factor, baseline filtering), so it does not
depend on the code in the rest of the repository.

Changes from `ca9e548`:

- The no-sharing baseline keeps the configured number of environments. It was
  forced to 1 while sharing runs used 2.
- The baseline also gets team-averaged rewards, as sharing runs did, so
  sharing is the only difference.
- Reward averaging picks the environment from the agent ID. Before an agent's
  first push it averaged over all environments.
- `trainer.checkpoint_interval` is configurable, and the environment configs
  that `.gitignore` hid are included.

The results are in [RESULTS.md](RESULTS.md). The runs used Python 3.11 and
PyTorch 2.2.0 on GitHub's CPU machines.

```bash
pip install -r requirements.txt
python run.py --steps 2000000 --seeds 0 1 2 3 4 --jobs 4
python analyze.py runs/overcooked_2000000
```

Known limits of the sharing method, left as they were:

- `_last_critic_loss` in `agents/ppo.py` is never updated from 1.0, so the
  critic-quality gate does not react to the critic.
- Few memories are shared: in 15k-step checks, each broadcast passed on about
  6 single transitions, mostly the same high-reward ones each time.

## Second test: corrected sharing

`mediator.sharing_fixes=true` (the `fixed` arm) changes four things. Turning it
off gives the first test's behaviour.

- The quality gate follows the critic's loss relative to the variance of its
  targets. It was stuck at its starting value.
- Each transition is pushed once. Before, most were pushed several times.
- Memories older than 100,000 pushes expire.
- Memories are sampled in proportion to priority and weighted equally, rather
  than always taking the top 16.

Main measure, chosen before the runs: mean score over the whole run, `fixed`
against `baseline`, seeds 0 to 9. Baseline seeds 0 to 4 come from the first test.

```bash
python run.py --arms fixed baseline --seeds 0 1 2 3 4 5 6 7 8 9 --jobs 4
python analyze.py runs/overcooked_2000000 fixed baseline
```

## Third test: a harder kitchen, and sharing whole routes

[PR 20](https://github.com/ConnorMRyan/CoffeeShop/pull/20) found that sharing copied only the final, rewarded step of a success. The
`fixed` arm has the same problem: in a 10k-step check on `cramped_room`, 81% of
the steps copied in the second half were themselves rewarded.

The `paths` arm (`mediator.sharing_paths=true`) follows PR 20's approach. Steps
are rated by how much better things went from there on than the sender
expected, and imitation has its own optimizer, with openness setting its step
size. Unlike PR 20, it uses the sender's own value estimate and a learned
openness. Sabbaticals are off in this arm, because each one lasts 500k steps.

Chosen before the runs:

- Kitchens: `forced_cooperation` (`baseline`, `fixed`, `paths`) and
  `cramped_room` (`paths`; the other arms are reused from the earlier tests).
- Seeds 0 to 9, 2M steps, other settings unchanged.
- Main measure: whole-run soup score, each sharing arm against `baseline`.
- `forced_cooperation` may have few deliveries, so the training return
  (`ep_return_env`, which includes partial credit) is the second measure there.

## Fourth test: is it the sharing?

`paths` adds imitation updates that the baseline does not have. The `own` arm
(`mediator.sharing_own_only=true`) makes the same number of updates, picked the
same way, but only from the agent's own steps. Its pool is smaller: one agent's
recent rollouts instead of three.

Chosen before the runs: `own` in both kitchens, seeds 0 to 9, 2M steps. Main
measure: whole-run soup score, `paths` against `own`. If they are level, the
gain comes from the extra updates and not from sharing.

## Fifth test: a judge for picking advice

[Picking advice](../../results/picking_advice.md) lets each agent check shared steps against its
own experience, but only where it has met the exact same situation, which hardly ever happens in
Overcooked. The `judge` arm (`mediator.judge=learned`, see `core_marl/judge.py`) is `paths` plus a
panel of eight small networks per agent that carries those checks over to similar situations:

- It learns from the agent's own last 10 rollouts, whose steps are ranked from worst to best by how
  much better things went than the agent expected.
- It judges the move, not the situation. A first version didn't separate the two, and nearly all it
  knew in practice runs was which situations tend to turn out well, whatever the agent does.
- It is also shown the steps others shared, with the answer "don't know", so that it stays near
  neutral where the agent has no experience.
- A shared step's chance of being copied is multiplied by 0 if the panel is sure it would go badly,
  by 4 if it is sure it would go well, and by 1 if it doesn't know, with a smooth curve between.
  These are the weights that picking advice uses.

The `shuffled` arm is a control: the same verdicts, dealt out at random among the steps worth copying.

Chosen before the runs: `forced_cooperation`, seeds 0 to 9, 2M steps. Main measure: whole-run soup
score, `judge` against `paths` (reused from the third test). If `judge` is ahead, it should also beat
`shuffled`, or the gain isn't due to what the judge knows. Practice runs use seeds 100 and up.
