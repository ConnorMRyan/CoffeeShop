# CoffeeShop

[![Tests](https://github.com/ConnorMRyan/CoffeeShop/actions/workflows/ci.yml/badge.svg)](https://github.com/ConnorMRyan/CoffeeShop/actions/workflows/ci.yml)

CoffeeShop is an experimental framework for reinforcement learning agents that learn from each other. Each agent trains on its own with PPO and shares its experience through a central Mediator, which scores the steps that are worth copying. The experiments here ask when sharing helps, when it hurts, and what happens when one agent lies.

**[Try the live demo](https://connorryan.dev/coffeeshop/)** in your browser, or read the story behind the main result in [The teacher who only shared the finish line](https://connorryan.dev/notes/finish-line/).

![Two groups of eight agents in the same maze. The agents on their own have learned almost nothing, and the sharing agents have all learned the way to the exit.](docs/mazes.png)

*From the browser demo, a simpler version of the idea that doesn't run this repository's code. Yellow marks the path each agent has learned.*

## What the experiments found

All of these results except those from Overcooked, Crafter and Isaac-RL come from small toy worlds, mostly mazes, so they don't show that sharing works in larger environments.

**Picking the right steps to share took success from 0% to 98%.** In a maze with one hidden 15-step path, three blind agents learned from a pool that included an expert's steps. Only the way steps were picked from the pool changed:

| How steps were picked | Agents reaching the exit |
| --- | --- |
| The most surprising steps | 0% |
| At random | 69% |
| By how much better things went than expected | 98% |

Picking by surprise failed because nearly every pick was the same step, the last one before the exit. These are means of 10 seeds at openness 0.8, where openness sets how strongly agents copy. Lower openness learns much more slowly. [Full results](results/fix_ablation.md)

**One lying agent can undo the learning.** When a saboteur began claiming false rewards halfway through training, success ended at 23% with no defense. It was 98% with earned trust (means of 3 seeds), where an agent copies one teacher at a time and drops it if copying doesn't pay off. Earned trust is weaker against a liar who is there from the start or exaggerates more, and it's slow with skills that take long to learn. [Full results](results/poison_test.md)

**Copying two good solutions can average them into a bad one.** Labeling each strategy, and teaching the labels before reward learning starts, kept both alive. [Full results](results/strategies.md)

**In Overcooked, sharing helped only where agents need each other.** In a kitchen where neither cook can score alone, sharing whole routes averaged 59 points, against 33 for agents that made the same updates from their own experience and 31 with neither. In an easier kitchen, learning from their own experience did far better than sharing, 135 against 66. These are means of 10 seeds. [Section 6.2 of the paper](COFFEESHOP.MD#62-overcooked-ai)

**In Crafter, sharing hurt.** Over a million steps, four agents that shared scored 3.7, against 4.9 for agents that made the same updates from their own experience and 5.1 with neither. Agents that shared ended up close to choosing at random, which fits the averaging problem above. These are means of 5 seeds. [Full results](results/crafter_sharing.md)

**Choosing whom to copy undid that harm.** With earned trust, agents in Crafter scored 5.2, against 5.0 for agents that only reuse their own experience, a gain too small to be sure of with 5 seeds. [Full results](results/crafter_gate.md)

**In Isaac-RL, earned trust looks promising, with only 3 seeds so far.** Agents trained briefly to clear single rooms of enemies. Those using earned trust cleared 50% of rooms they hadn't seen, against 40% for agents that only reuse their own experience. That lead disappears when agents always play their likeliest action. [Full results](results/isaac_sharing.md)

## How it works

1. Each agent plays and learns with its own PPO network.
2. Agents send their steps to a shared buffer. The Mediator's critic scores each step by how much better the rest of the episode went than it expected.
3. At regular meetings, agents draw steps in proportion to those scores and learn to imitate them. Openness sets the size of each imitation step.

Optional defenses decide which shared steps an agent accepts: a reward filter, a dampener, earned trust, and a check against the agent's own experience. [`conf/mediator/default.yaml`](conf/mediator/default.yaml) switches them on and off. Earned trust is on by default where each agent plays its own episodes, and off where agents share one reward, as in Overcooked.

[COFFEESHOP.MD](COFFEESHOP.MD) is the draft paper, with the design, related work and limitations.

## Run it

You need Python 3.11 or 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/ConnorMRyan/CoffeeShop.git
cd CoffeeShop
uv sync
uv run python scripts/train.py env=needle run.steps=5000
```

That runs the real training script in a small built-in maze, on a CPU, in under a minute. It checks that everything works, but it's too short to solve the maze. Settings live in `conf/`, and any of them can be changed on the command line, as `run.steps` is here.

To reproduce the picking result above, which takes about 15 minutes on four cores:

```bash
uv run python experiments/fix_ablation.py --study picking
```

Each page in [`results/`](results/) lists the commands behind its numbers.

To train in a larger environment, install its extra first:

```bash
uv sync --extra crafter
uv run python scripts/train.py env=crafter run_id=my_run run.steps=1000000
```

Each of the four agents plays its own Crafter world in its own process. On a 4-core cloud machine without a GPU, training ran at 10,000 steps per agent every 90 seconds, using up to 6 GB of memory, so a million steps would take about 2.5 hours. Every finished episode is added to `checkpoints/my_run/episodes.jsonl` with its reward, length and achievements, and the log shows Crafter's standard score over the last 100. There are two ways to train without sharing, for comparison: `run.copy_from=self` makes the same extra updates, but each agent copies only its own experience, and `run.openness=0` makes none.

To score the agents a run has saved, give the same settings to `evaluate.py`. It plays full episodes without training:

```bash
uv run python scripts/evaluate.py env=crafter run_id=my_run eval.episodes=20
```

## What's in it

| Folder | Contents |
| --- | --- |
| `core_marl/` | The Mediator, the shared buffer, earned trust and advice picking |
| `agents/` | The PPO agent |
| `envs/` | Wrappers for the toy mazes, Overcooked, Crafter and NetHack |
| `experiments/`, `results/` | The studies above, with their write-ups and raw data |
| `scripts/` | Training, and scoring saved agents |
| `conf/` | Settings |
| `tests/` | Unit, property-based and training script tests |

To add an environment, subclass `SocialEnvWrapper` in `envs/base.py` and add it to `make_env` in `utils/factory.py`. Observations, actions and rewards are dictionaries keyed by agent.

## Not finished

- There are no NetHack results. It has a single agent, so sharing does nothing there.
- Learned openness, where agents set their own, isn't part of training yet. In toy mazes it protects against bad agents that turn up late, but otherwise a fixed setting does as well or better. [Results](results/learned_openness.md)
- The AIsaac environment is a placeholder.

## Test it

```bash
uv run pytest tests/
```

## More

CoffeeShop is by [Connor Ryan](https://connorryan.dev), under the [Apache 2.0 license](LICENSE).


### Live training curves (TensorBoard)

TensorBoard records local scalar event files by default on rank 0 only. Start
training as usual, then open a second terminal in the *same repository*:

```bash
tensorboard --logdir outputs --host 127.0.0.1 --port 6006
```

Open [http://localhost:6006](http://localhost:6006) in your browser. For a
custom Hydra output directory, point `--logdir` at that directory instead.
Each invocation (including a resumed run) gets its own
`outputs/<date>/<time>/tensorboard/session-*/` directory; the horizontal axis is
the original world-step number, not a guessed per-agent transition count.
A selected rank-zero run represents that rank's worlds, not a distributed aggregate.

- `rollout/` and `episodes/` show a last-100-step reward sum and rolling
  episode return/length every 100 world steps (including the last step).
  Clear rate is emitted only for completed episodes whose wrapper explicitly
  reports a room-clear opportunity, alongside its eligible denominator.
  A missing rate means no known eligible episodes; it does not mean zero wins.
- `ppo/` logs per-agent policy and value losses at PPO updates.
- `meeting/`, `imitation/`, `teachers/`, `gate/`, and `trust/` log at
  actual social meetings. Optimizer calls count completed imitation calls
  (including any zero-learning-rate calls; the study audit separately counts
  effective calls). Unrestricted-source copies are labeled separately.

Disable the writer with `run.tensorboard=false`. No server is started by
training and no TensorBoard events are uploaded. If TensorBoard is missing or
writes fail, training continues without the writer. The existing episode JSONL,
Parquet metrics, checkpoints, and study audit remain authoritative. Frozen
studies pin source and config hashes: finish an existing study on its pinned
checkout before upgrading, and generate a new protocol for future studies.

### Isaac follow-up: gate vs sure (dev only)

The original five-arm Isaac pilot stays frozen. The matched follow-up reruns
`gate` and `sure` under one fresh protocol; the only treatment difference is
`mediator.gate_first_success=true` versus `false`. Both use skill-gated
sharing, explicit `mediator.earned_trust=false`, the same flat policy,
batched independent episodes, rewards, and the same ranged
layout family as the pilot. Do not edit or append to the original report.

Use a separate clean checkout/worktree and the same Isaac simulator and
dependencies as the original pilot (consult its protocol fingerprint).
Keep the old source, protocol, evaluations, audits and checkpoints intact.
For the six-run default follow-up (three matched training seeds, four agents,
100,000 world steps per run, 2.4M actual environment transitions total):

```bash
# From the new CoffeeShop checkout; PY must be the existing validated interpreter.
(
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu
PY=python
R=results/isaac-gate-sure-v1
P="$R/protocol.json"
mkdir -p "$R"
"$PY" experiments/isaac_sharing.py plan --arms gate,sure --out "$P"
for seed in 0 1 2; do
  for arm in gate sure; do
    "$PY" experiments/isaac_sharing.py train --protocol "$P" --arm "$arm" --seed "$seed"
    "$PY" experiments/isaac_sharing.py evaluate --protocol "$P" --arm "$arm" --seed "$seed" \
      --run-dir "checkpoints/isaac-gate-sure-ranged-$arm-s$seed" --out "$R/$arm-s$seed.json"
  done
done
"$PY" experiments/isaac_sharing.py report --protocol "$P" "$R"/*-s?.json --out "$R/report.json"
)
```

The follow-up's distinct run IDs prevent reuse of pilot checkpoints even in
the same working directory. The protocol is explicitly dev-only; it cannot
unlock test. Primary endpoint: paired seed stochastic clear-rate difference
`sure_minus_gate`. Greedy clearance, damage, clean clears, eligible skill
rates, per-agent clears, and actual effective/zero-LR imitation updates are
secondary diagnostics. Training audits additionally reconcile effective BC calls
by skill, learner/teacher pair, and their joint counts; eligible skill rates
are based on explicit completed-episode opportunities, not inferred successes. Three paired training seeds are exploratory (minimum
two-sided exact sign-flip p-value 0.25); agents and encounters are nested,
not independent training replicates. Do not combine this report with
historical pilot arms for a same-protocol causal claim.

Run the above in a subshell or dedicated terminal. After a failed run, inspect
the existing directory and audit; do not recreate the frozen protocol or
silently resume/overwrite an incomplete trial.

### Optional Isaac entity-set policy (PyTorch)

For Isaac v1 combat observations, `agent.encoder=deepsets` opts into a
shared per-type tanh embedding with masked sum pooling, followed by the
existing two-layer MLP. Actor and PPO critic have separate parameters.
Absent rows are masked before and after projection. Ordered player/map/etc.
features remain ordered. The layout is read lazily from the installed
Isaac-RL observation ABI; non-Isaac and non-v1 floor modes are rejected.
The default `encoder=auto` remains unchanged for every environment.

Example development run in a new checkout (not the frozen study harness):

```bash
python scripts/train.py env=isaac_rl run_id=isaac-deepsets-dev \
  run.steps=1024 run.horizon=256 run.checkpoint_interval=1024 run.openness=0 \
  agent.encoder=deepsets agent.hidden=128 agent.entity_width=16 \
  mediator.encoder=mlp mediator.critic_hidden=128
# Supply the same encoder and hidden size when evaluating or resuming.
python scripts/evaluate.py env=isaac_rl env.split=dev run_id=isaac-deepsets-dev \
  agent.encoder=deepsets agent.hidden=128 agent.entity_width=16
```

For a matched-capacity flat control at 45 actions, `agent.encoder=mlp
agent.hidden=88` has 82,325 actor and 78,409 critic parameters, versus
82,461 and 76,785 for DeepSets H128/E16. Keep the mediator architecture,
budget, seeds, observation, reward and sharing treatment fixed to isolate
the policy encoding. The mediator's critic can also be independently
opted into `mediator.encoder=deepsets mediator.entity_width=16`, but that
is a different experimental treatment. Freeze a new comparison protocol
before long runs; the existing Isaac study CLI still uses its original
flat policy. Do not use a previously revealed test bank for tuning.

This ports the *encoder architecture*, not JAX actor weights or its
factorized policy head: CoffeeShop retains its scalar categorical action
space (45 or 90 actions). Therefore these checkpoints are CoffeeShop
PyTorch models, not drop-in Rust/WASM actors. DeepSets checkpoints record
their layout metadata and reject mismatched layout loads; legacy MLP/CNN
state dictionaries are unchanged. No simulator source, game assets, or
trained Isaac policies are bundled.
