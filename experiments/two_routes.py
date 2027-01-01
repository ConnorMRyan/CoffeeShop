"""Does sharing help or hurt when there are two equally good solutions?

Trains small populations on ``envs/two_routes`` with four kinds of sharing:

- ``none``:     every agent learns alone.
- ``steps``:    the sharing in ``scripts/train.py``: single steps picked by the
                mediator's surprise score, cloned by everyone.
- ``episodes``: whole successful episodes, with no strategy label.
- ``tagged``:   the same, but each episode carries a strategy label, and an
                agent commits to one label for a whole episode.

``episodes`` and ``tagged`` differ only in whether the policy sees the label, so
that pair isolates the label itself. Every sharing arm starts with the same
scripted demonstrations of both routes.

Follow-up arms (see results/strategies.md). Without labels, one teacher at a time:

- ``one-teacher``: each agent copies one randomly chosen demonstrator for good.
- ``trust``:       earned trust picks the teacher, among two single-route
                   demonstrators and the other agents.
- ``trust-mixed``: the same, but a single demonstrator plays both routes.

With labels, on top of ``tagged``:

- ``relabel``:        an agent's own wins are shared under the route it really took.
- ``reward``:         a win on the labelled route pays ``--bonus`` extra.
- ``reward-relabel``: both.
- ``learned``:        both, but a classifier trained on the demonstrations judges
                      which route was taken, so nobody has to define "route".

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
from collections import deque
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
from core_marl.trust import EarnedTrust  # noqa: E402
from envs.two_routes.wrapper import VARIANTS, TwoRoutesWrapper, demonstrate  # noqa: E402

ARMS = ("none", "steps", "episodes", "tagged")
TEACHER_ARMS = ("one-teacher", "trust", "trust-mixed")
REWARD_ARMS = ("reward", "reward-relabel", "learned")
RELABEL_ARMS = ("relabel", "reward-relabel", "learned")
LABEL_ARMS = ("tagged", "relabel", "reward", "reward-relabel", "learned")
ALL_ARMS = (*ARMS, *TEACHER_ARMS, *LABEL_ARMS[1:])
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


def route_taken(xs) -> int:
    """0 if the episode strayed furthest to the left of its start, 1 if to the right."""
    return int(max(xs, key=lambda x: abs(x - xs[0])) > xs[0])


class RouteClassifier:
    """Learns from the demonstrations which route an episode's steps belong to."""

    def __init__(self, demos, discrete: bool, seed: int) -> None:
        self.discrete = discrete
        x = torch.cat([self._inputs(traj) for _, traj in demos])
        y = torch.cat([torch.full((len(traj),), float(route)) for route, traj in demos])
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            self.net = torch.nn.Sequential(torch.nn.Linear(x.shape[1], 32), torch.nn.Tanh(), torch.nn.Linear(32, 1))
            opt = torch.optim.Adam(self.net.parameters(), lr=1e-2, weight_decay=1e-3)
            for _ in range(300):
                loss = torch.nn.functional.binary_cross_entropy_with_logits(self.net(x).squeeze(-1), y)
                opt.zero_grad()
                loss.backward()
                opt.step()

    def _inputs(self, steps) -> torch.Tensor:
        obs = torch.as_tensor(np.stack([o for o, _ in steps]))
        acts = torch.as_tensor([a for _, a in steps])
        acts = torch.nn.functional.one_hot(acts.long(), 4) if self.discrete else acts.clamp(-1, 1).unsqueeze(-1)
        return torch.cat([obs, acts.float()], dim=-1)

    def right(self, steps) -> float:
        """Probability that this episode took the right-hand route."""
        with torch.no_grad():
            return torch.sigmoid(self.net(self._inputs(steps)).sum()).item()


def evaluate(agent: PPOAgent, variant: str, size: int, label, greedy: bool, seed: int, episodes: int = 50,
             trapped_route: int | None = None) -> dict:
    """Run one frozen policy. ``label`` is fixed for the whole episode."""
    env = TwoRoutesWrapper(variant, size, n_agents=episodes, seed=seed)
    env.trapped_route = dict.fromkeys(env.agent_ids, trapped_route)  # the same agent plays them all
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
        right += won[a] and route_taken(xs[a])
    wins = sum(won.values())
    return {
        "success": wins / episodes,
        "crashed": sum(crashed.values()) / episodes,
        "steps": float(np.mean([steps[a] for a in steps])),
        "turnarounds": float(np.mean(turns)),
        "right_share": right / wins if wins else None,
    }


def run(variant: str, arm: str, seed: int, steps: int, size: int, n_agents: int, omega: float,
        ppo: bool, meeting: int = 256, clone_steps: int = 8, batch: int = 128,
        bonus: float = 1.0, warmup: int = 0, seed_only: bool = False) -> dict:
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
    mediator = shared = pool = trust = judge = None
    sources, fixed = {}, {}
    labelled = arm in LABEL_ARMS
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
    elif arm in TEACHER_ARMS:
        # One pool per author, so that an agent can copy a single teacher.
        for route, traj in demos:
            name = "demo" if arm == "trust-mixed" else f"demo_{route}"
            sources.setdefault(name, TrajectoryPool()).add(Trajectory(route, traj, 1.0))
        if arm == "one-teacher":
            fixed = {a: f"demo_{rng.integers(N_STRATEGIES)}" for a in env.agent_ids}
        else:
            trust = EarnedTrust()
            reported = {name: 1.0 for name in sources}
    elif arm != "none":
        # Same pool either way, grouped by label, so both arms clone the same kind of data.
        pool = TrajectoryPool()
        for route, traj in demos:
            pool.add(Trajectory(route, traj, 1.0))
        if arm == "learned":
            judge = RouteClassifier(demos, variant != "steer", seed)

    def new_label():
        return int(rng.integers(N_STRATEGIES))

    obs, _ = env.reset()
    labels = {a: new_label() for a in env.agent_ids}
    episode = {a: [] for a in env.agent_ids}
    path = {a: [env._pos[a][0]] for a in env.agent_ids}
    lately = {a: deque([0.0], maxlen=20) for a in env.agent_ids}
    agree, teachers = [], []
    recent = ExperienceBatch()
    window, curve = [], []
    first_win = {a: None for a in env.agent_ids}

    def see(aid, o):
        return with_label(o, labels[aid] if labelled else None)

    learn, steps = ppo, steps + warmup
    for t in range(steps):
        ppo = learn and t >= warmup  # until then, agents only copy
        if ppo or trust:  # earned trust has to see how well its learners do
            info = {a: actors[a].act(see(a, obs[a])) for a in env.agent_ids}
            acts = {a: i["action"] for a, i in info.items()}
            nxt, rew, term, trunc, step_info = env.step(acts)
            if arm == "steps":
                for name, val in (("observations", obs), ("actions", acts), ("rewards", rew), ("terminated", term),
                                  ("truncated", trunc), ("next_observations", dict(nxt)), ("infos", {})):
                    getattr(recent, name).append(val)
            for a in env.agent_ids:
                done = term[a] or trunc[a]
                path[a].append(step_info[a]["x"])
                episode[a].append((obs[a], acts[a]))
                if step_info[a]["won"] and labelled:
                    took = route_taken(path[a])
                    p_right = judge.right(episode[a]) if judge else float(took)
                    agree.append((p_right > 0.5) == took)
                    if arm in REWARD_ARMS:
                        rew[a] += bonus * (p_right if labels[a] else 1 - p_right)
                if ppo:
                    agents[a].store_transition(a, see(a, obs[a]), acts[a], rew[a], info[a]["val"], info[a]["logp"], done)
                if done:
                    won = step_info[a]["won"]
                    window.append(won)
                    lately[a].append(float(won))
                    if won and first_win[a] is None:
                        first_win[a] = t + 1
                    if won and pool is not None:
                        label = int(p_right > 0.5) if arm in RELABEL_ARMS else labels[a]
                        pool.add(Trajectory(label, episode[a], 1.0))
                    if won and trust and ppo:
                        sources.setdefault(a, TrajectoryPool()).add(Trajectory(0, episode[a], 1.0))
                    episode[a], labels[a], nxt[a] = [], new_label(), env.reset_agent(a)
                    path[a] = [env._pos[a][0]]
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
        if arm != "none" and not (seed_only and ppo):
            if trust:
                averages = {**reported, **{a: float(np.mean(lately[a])) for a in env.agent_ids}}
                # Only offer teachers that have something to copy
                picks = {a: trust.teacher(a, {n: v for n, v in averages.items() if n in sources or n == a})
                         for a in env.agent_ids}
                teachers.append([picks[a] for a in env.agent_ids])
            for a, actor in actors.items():
                source = pool
                if arm in TEACHER_ARMS:
                    teacher = picks[a] if trust else fixed[a]
                    if teacher is None:
                        continue
                    source = sources[teacher]
                for _ in range(clone_steps):
                    if arm == "steps":
                        top = shared.sample_top(t, 32)
                        o = np.stack([v for d in top.observations for v in d.values()])
                        u = np.asarray([v for d in top.actions for v in d.values()])
                        tags = None
                    else:
                        o, u, tags = source.sample(batch, rng)
                    o = torch.as_tensor(with_label(o, tags if labelled else None))
                    opt = agents[a].optimizer
                    opt.zero_grad(set_to_none=True)
                    actor.incorporate_shared_experience(o, torch.as_tensor(u, dtype=act_type)).backward()
                    opt.step()
        if ppo and (t + 1) % (meeting * 8) == 0:
            curve.append([t + 1, float(np.mean(window)) if window else 0.0])
            window = []

    evals = {}
    for mode in ("sampled", "greedy"):
        rows = [evaluate(ag, variant, size, k, mode == "greedy", 1000 * seed + 10 * i + (k or 0),
                         trapped_route=env.trapped_route[a])
                for i, (a, ag) in enumerate(agents.items())
                for k in (range(N_STRATEGIES) if labelled else [None])]
        evals[mode] = {m: float(np.mean([r[m] for r in rows])) for m in ("success", "crashed", "steps", "turnarounds")}
        evals[mode]["success_each"] = [r["success"] for r in rows]
        evals[mode]["right_share"] = [r["right_share"] for r in rows]
    return {"variant": variant, "arm": arm, "seed": seed, "omega": omega, "ppo": learn,
            **({"warmup": warmup, "seed_only": seed_only} if warmup else {}),
            **({"bonus": bonus} if arm in REWARD_ARMS else {}),
            **({"judge_agrees": float(np.mean(agree))} if judge and agree else {}),
            **({"teachers": teachers, "trust": trust.trust} if trust else {}),
            "curve": curve, "first_win": list(first_win.values()), **evals}


def _job(kwargs: dict) -> dict:
    return run(**kwargs)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--variants", nargs="+", default=VARIANTS[:3], choices=VARIANTS)
    p.add_argument("--arms", nargs="+", default=ARMS, choices=ALL_ARMS)
    p.add_argument("--seeds", type=int, default=8)
    p.add_argument("--steps", type=int, default=10_240, help="training steps per agent")
    p.add_argument("--size", type=int, default=9)
    p.add_argument("--agents", type=int, default=4)
    p.add_argument("--omega", type=float, default=0.1, help="openness: the weight on cloning")
    p.add_argument("--bonus", type=float, default=1.0, help="extra pay for a win on the labelled route")
    p.add_argument("--warmup", type=int, default=0, help="steps of pure cloning before reward learning starts")
    p.add_argument("--seed-only", action="store_true", help="stop sharing once the warmup ends")
    p.add_argument("--clone-only", action="store_true", help="no reward learning, only cloning the demonstrations")
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--out", type=Path)
    a = p.parse_args()

    arms = [x for x in a.arms if not (a.clone_only and x == "none")]
    jobs = [dict(variant=v, arm=m, seed=s, steps=a.steps, size=a.size, n_agents=a.agents, omega=a.omega,
                 ppo=not a.clone_only, bonus=a.bonus,
                 warmup=a.warmup, seed_only=a.seed_only) for s, v, m in itertools.product(range(a.seeds), a.variants, arms)]
    began, rows = time.time(), []
    with mp.get_context("spawn").Pool(a.workers) as workers:
        for row in workers.imap_unordered(_job, jobs):
            rows.append(row)
            if a.out:
                a.out.write_text(json.dumps({"args": {**vars(a), "out": str(a.out)}, "runs": rows}))
    print(f"{len(rows)} runs in {time.time() - began:.0f}s")
    print(f"{'world':6} {'sharing':14} {'success':>14} {'greedy':>14} {'steps':>6} {'turns':>6} {'crash':>6}")
    for v, m in itertools.product(a.variants, arms):
        r = [x for x in rows if (x["variant"], x["arm"]) == (v, m)]

        def stat(mode, key):
            return np.array([x[mode][key] for x in r])
        s, g = stat("sampled", "success"), stat("greedy", "success")
        print(f"{v:6} {m:14} {s.mean():7.2f} ±{s.std():5.2f} {g.mean():7.2f} ±{g.std():5.2f} "
              f"{stat('sampled', 'steps').mean():6.1f} {stat('sampled', 'turnarounds').mean():6.1f} "
              f"{stat('sampled', 'crashed').mean():6.2f}")


if __name__ == "__main__":
    main()
