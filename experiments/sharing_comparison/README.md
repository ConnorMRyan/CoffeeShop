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
