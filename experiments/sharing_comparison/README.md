# Does experience sharing help?

A fair rerun of the April 2026 Overcooked comparison. This folder is a
self-contained copy of the full sharing code from commit `ca9e548` (separate
agents, learned openness, Gossip Factor, baseline filtering), so it does not
depend on the unfinished refactor in the rest of this branch.

Changes from `ca9e548`:

- The no-sharing baseline keeps the configured number of environments. It was
  forced to 1 while sharing runs used 2.
- The baseline also gets team-averaged rewards, as sharing runs did, so
  sharing is the only difference.
- Reward averaging picks the environment from the agent ID. Before an agent's
  first push it averaged over all environments.
- `trainer.checkpoint_interval` is configurable, and the environment configs
  that `.gitignore` hid are included.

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
