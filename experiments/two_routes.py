"""Does sharing help or hurt when there are two equally good solutions?

Trains small populations on ``envs/two_routes`` with four kinds of sharing:

- ``none``:     every agent learns alone.
- ``steps``:    the sharing in ``scripts/train.py``: single steps picked by the
                mediator's surprise score, cloned by everyone.
- ``episodes``: whole successful episodes, with no strategy label.
- ``tagged``:   the same, but each episode carries a strategy label, and an
                agent commits to one label for a whole episode.

``episodes`` and ``tagged`` differ only in whether the policy sees the label, so
that pair isolates the label itself. All three sharing arms start with the same
scripted demonstrations of both routes.

    python experiments/two_routes.py --seeds 8 --out results/two_routes.json
"""
from __future__ import annotations

import argparse
import itertools
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.distributions import Distribution, Normal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agents.ppo import PPOAgent, PPOConfig, RolloutBuffer  # noqa: E402
from core_marl import CoffeeShopMediator, SharedExperienceBuffer, SocialActor, SocialActorConfig  # noqa: E402
from core_marl.experience_buffer import ExperienceBatch  # noqa: E402
from core_marl.mediator import MediatorConfig  # noqa: E402
from core_marl.trajectory_pool import Trajectory, TrajectoryPool  # noqa: E402
from envs.two_routes.wrapper import VARIANTS, TwoRoutesWrapper, demonstrate  # noqa: E402

ARMS = ("none", "steps", "episodes", "tagged")
N_STRATEGIES = 2
DEMOS_PER_ROUTE = 4


class _Discrete:
    def __init__(self, n: int) -> None:
        self.n = n


class _Box:
    def __init__(self, dim: int) -> None:
        self.shape = (dim,)


class GaussianActorCritic(torch.nn.Module):
    """ActorCritic for one continuous action, with a learned spread."""

    def __init__(self, base: torch.nn.Module) -> None:
        super().__init__()
        self.actor, self.critic = base.actor, base.critic
        self.log_std = torch.nn.Parameter(torch.tensor(-0.5))

    def forward(self, obs):
        return Normal(self.actor(obs).squeeze(-1), self.log_std.clamp(-3, 1).exp()), self.critic(obs)


class SteeringPPO(PPOAgent):
    """PPOAgent with a continuous action; the update code is inherited."""

    def __init__(self, obs_space, config) -> None:
        super().__init__(obs_space, _Discrete(1), config)
        self.model = GaussianActorCritic(self.model).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=config.lr)

    def store_transition(self, aid, *args, **kwargs) -> None:
        if aid not in self.buffers:
            buf = RolloutBuffer(capacity=4096, obs_shape=self._obs_shape)
            buf.data["act"] = torch.zeros(buf.capacity)  # the default holds whole numbers
            self.buffers[aid] = buf
        super().store_transition(aid, *args, **kwargs)


def with_label(obs: np.ndarray, label) -> np.ndarray:
    """Append a one-hot strategy label. None appends zeros, so network sizes match."""
    tag = np.zeros((*obs.shape[:-1], N_STRATEGIES), dtype=np.float32)
    if label is not None:
        np.put_along_axis(tag, np.asarray(label)[..., None], 1.0, axis=-1)
    return np.concatenate([obs, tag], axis=-1)


def evaluate(agent: PPOAgent, variant: str, size: int, label, greedy: bool, seed: int, episodes: int = 50) -> dict:
    """Run one frozen policy. ``label`` is fixed for the whole episode."""
    env = TwoRoutesWrapper(variant, size, n_agents=episodes, seed=seed)
    obs, _ = env.reset()
    gen = torch.Generator().manual_seed(seed)
    xs = {a: [env._pos[a][0]] for a in env.agent_ids}
    won, steps, crashed = {}, {}, {}
    while obs:
        ids = list(obs)
        batch = with_label(np.stack([obs[a] for a in ids]), None if label is None else np.full(len(ids), label))
        with torch.no_grad():
            dist, _ = agent.model(torch.as_tensor(batch))
        if variant == "steer":
            acts = dist.mean if greedy else dist.mean + dist.stddev * torch.randn(len(ids), generator=gen)
        else:
            acts = dist.probs.argmax(-1) if greedy else torch.multinomial(dist.probs, 1, generator=gen).squeeze(-1)
        obs, _, term, trunc, info = env.step(dict(zip(ids, acts.tolist())))
        for a in ids:
            xs[a].append(info[a]["x"])
            if term[a] or trunc[a]:
                won[a], crashed[a], steps[a] = info[a]["won"], info[a]["crashed"], env._t[a]
                del obs[a]
    # A turnaround is a change of sideways direction. A clean run has exactly one.
    turns, right = [], 0
    for a in env.agent_ids:
        d = np.diff(xs[a])
        d = np.sign(d[np.abs(d) > 1e-9])
        turns.append(int((d[1:] != d[:-1]).sum()))
        right += won[a] and max(xs[a], key=lambda x: abs(x - xs[a][0])) > xs[a][0]
    wins = sum(won.values())
    return {
        "success": wins / episodes,
        "crashed": sum(crashed.values()) / episodes,
        "steps": float(np.mean([steps[a] for a in steps])),
        "turnarounds": float(np.mean(turns)),
        "right_share": right / wins if wins else None,
    }


def run(variant: str, arm: str, seed: int, steps: int, size: int, n_agents: int, omega: float,
        ppo: bool, meeting: int = 256, clone_steps: int = 8, batch: int = 128) -> dict:
    torch.set_num_threads(1)
    Distribution.set_default_validate_args(False)  # input checks only; saves time
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    env = TwoRoutesWrapper(variant, size, n_agents, seed=seed)
    space = _Box(env.obs_dim + N_STRATEGIES)
    cfg = PPOConfig(lr=1e-3)
    agents = {a: SteeringPPO(space, cfg) if variant == "steer" else PPOAgent(space, _Discrete(4), cfg)
              for a in env.agent_ids}
    actors = {a: SocialActor(ag, SocialActorConfig(id=a, omega_init=omega)) for a, ag in agents.items()}
    act_type = torch.float32 if variant == "steer" else torch.long

    demos = [(r, demonstrate(env, r)) for _ in range(DEMOS_PER_ROUTE) for r in range(N_STRATEGIES)]
    mediator = shared = pool = None
    first = env.agent_ids[0]
    if arm == "steps":
        mediator = CoffeeShopMediator(env, MediatorConfig(shared_reward=False))
        shared = SharedExperienceBuffer(capacity=5000)
        for _, traj in demos:
            demo = ExperienceBatch()
            for i, (o, a) in enumerate(traj):
                end = i == len(traj) - 1
                demo.observations.append({first: o})
                demo.actions.append({first: a})
                demo.rewards.append({first: float(end)})
                demo.terminated.append({first: end})
                demo.truncated.append({first: False})
                demo.next_observations.append({first: o if end else traj[i + 1][0]})
                demo.infos.append({})
            td, _ = mediator.evaluate_and_prioritize(demo)
            shared.add(td.tolist(), 0, demo)
    elif arm in ("episodes", "tagged"):
        # Same pool either way, grouped by label, so both arms clone the same kind of data.
        pool = TrajectoryPool()
        for route, traj in demos:
            pool.add(Trajectory(route, traj, 1.0))

    def new_label():
        return int(rng.integers(N_STRATEGIES))

    obs, _ = env.reset()
    labels = {a: new_label() for a in env.agent_ids}
    episode = {a: [] for a in env.agent_ids}
    recent = ExperienceBatch()
    window, curve = [], []
    first_win = {a: None for a in env.agent_ids}

    def see(aid, o):
        return with_label(o, labels[aid] if arm == "tagged" else None)

    for t in range(steps):
        if ppo:
            info = {a: actors[a].act(see(a, obs[a])) for a in env.agent_ids}
            acts = {a: i["action"] for a, i in info.items()}
            nxt, rew, term, trunc, step_info = env.step(acts)
            if arm == "steps":
                for name, val in (("observations", obs), ("actions", acts), ("rewards", rew), ("terminated", term),
                                  ("truncated", trunc), ("next_observations", dict(nxt)), ("infos", {})):
                    getattr(recent, name).append(val)
            for a in env.agent_ids:
                done = term[a] or trunc[a]
                agents[a].store_transition(a, see(a, obs[a]), acts[a], rew[a], info[a]["val"], info[a]["logp"], done)
                episode[a].append((obs[a], acts[a]))
                if done:
                    won = step_info[a]["won"]
                    window.append(won)
                    if won and first_win[a] is None:
                        first_win[a] = t + 1
                    if won and pool is not None:
                        pool.add(Trajectory(labels[a], episode[a], 1.0))
                    episode[a], labels[a], nxt[a] = [], new_label(), env.reset_agent(a)
            obs = nxt

        if (t + 1) % meeting:
            continue
        if ppo:
            for a, ag in agents.items():
                with torch.no_grad():
                    last = ag.model(torch.as_tensor(see(a, obs[a])))[1].item()
                ag.update(last_vals={a: last})
        if arm == "steps" and ppo:
            td, _ = mediator.evaluate_and_prioritize(recent)
            shared.add(td.view(-1, n_agents).amax(1).tolist(), t, recent)
            recent = ExperienceBatch()
        if arm != "none":
            for a, actor in actors.items():
                for _ in range(clone_steps):
                    if arm == "steps":
                        top = shared.sample_top(t, 32)
                        o = np.stack([v for d in top.observations for v in d.values()])
                        u = np.asarray([v for d in top.actions for v in d.values()])
                        tags = None
                    else:
                        o, u, tags = pool.sample(batch, rng)
                    o = torch.as_tensor(with_label(o, tags if arm == "tagged" else None))
                    opt = agents[a].optimizer
                    opt.zero_grad(set_to_none=True)
                    actor.incorporate_shared_experience(o, torch.as_tensor(u, dtype=act_type)).backward()
                    opt.step()
        if ppo and (t + 1) % (meeting * 8) == 0:
            curve.append([t + 1, float(np.mean(window)) if window else 0.0])
            window = []

    evals = {}
    for mode in ("sampled", "greedy"):
        rows = [evaluate(ag, variant, size, k, mode == "greedy", 1000 * seed + 10 * i + (k or 0))
                for i, ag in enumerate(agents.values())
                for k in (range(N_STRATEGIES) if arm == "tagged" else [None])]
        evals[mode] = {m: float(np.mean([r[m] for r in rows])) for m in ("success", "crashed", "steps", "turnarounds")}
        evals[mode]["right_share"] = [r["right_share"] for r in rows]
    return {"variant": variant, "arm": arm, "seed": seed, "omega": omega, "ppo": ppo,
            "curve": curve, "first_win": list(first_win.values()), **evals}


def _job(kwargs: dict) -> dict:
    return run(**kwargs)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--variants", nargs="+", default=VARIANTS, choices=VARIANTS)
    p.add_argument("--arms", nargs="+", default=ARMS, choices=ARMS)
    p.add_argument("--seeds", type=int, default=8)
    p.add_argument("--steps", type=int, default=10_240, help="training steps per agent")
    p.add_argument("--size", type=int, default=9)
    p.add_argument("--agents", type=int, default=4)
    p.add_argument("--omega", type=float, default=0.1, help="openness: the weight on cloning")
    p.add_argument("--clone-only", action="store_true", help="no reward learning, only cloning the demonstrations")
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--out", type=Path)
    a = p.parse_args()

    arms = [x for x in a.arms if not (a.clone_only and x == "none")]
    jobs = [dict(variant=v, arm=m, seed=s, steps=a.steps, size=a.size, n_agents=a.agents, omega=a.omega,
                 ppo=not a.clone_only) for s, v, m in itertools.product(range(a.seeds), a.variants, arms)]
    began, rows = time.time(), []
    with mp.get_context("spawn").Pool(a.workers) as workers:
        for row in workers.imap_unordered(_job, jobs):
            rows.append(row)
            if a.out:
                a.out.write_text(json.dumps({"args": {**vars(a), "out": str(a.out)}, "runs": rows}))
    print(f"{len(rows)} runs in {time.time() - began:.0f}s")
    print(f"{'world':6} {'sharing':9} {'success':>14} {'greedy':>14} {'steps':>6} {'turns':>6} {'crash':>6}")
    for v, m in itertools.product(a.variants, arms):
        r = [x for x in rows if (x["variant"], x["arm"]) == (v, m)]

        def stat(mode, key):
            return np.array([x[mode][key] for x in r])
        s, g = stat("sampled", "success"), stat("greedy", "success")
        print(f"{v:6} {m:9} {s.mean():7.2f} ±{s.std():5.2f} {g.mean():7.2f} ±{g.std():5.2f} "
              f"{stat('sampled', 'steps').mean():6.1f} {stat('sampled', 'turnarounds').mean():6.1f} "
              f"{stat('sampled', 'crashed').mean():6.2f}")


if __name__ == "__main__":
    main()
