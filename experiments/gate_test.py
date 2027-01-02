"""Can copying switch itself off? Small worlds for ``core_marl.gate``.

Blind copying helps while one agent is ahead, and hurts when it only makes the agents more alike.
Every world has PPO agents that keep learning from reward, and shares everyone's steps.

- ``lead``:    the needle maze. One agent already knows the way; the other three can't find it alone.
- ``relapse``: the same, but those three forget everything halfway.
- ``liar``:    the same, but halfway a saboteur joins, which shares wrong moves and boasts about them.
- ``early``:   the same saboteur, there from the start.
- ``rooms``:   four needle mazes in one. Each of the four agents knows a different one, so all earn the
               same reward, and each is ahead at one thing and behind at three.
- ``equal``:   steering round a block. All four agents already manage it, two on the left and two on the
               right. Nobody is ahead, and the average of both ways hits the block.
- ``scratch``: the same steering, but everyone starts from nothing.
- ``trap``:    two routes, and the one that works for half of the eight agents kills the other half.

Ways to share: ``none``; ``own`` (each agent copies only itself); ``sharing`` (everyone copies everyone,
today's default); ``trust`` (``core_marl.trust``); ``gate``; and the gate with one part changed:
``gate-reward`` (ahead on reward, not skill by skill), ``gate-alike`` (also fades as two agents become alike)
``gate-stubborn`` (never fades), ``gate-sure`` (a peer's first lucky success doesn't count as being ahead) and
``gate-self`` (agents with nobody to copy copy themselves).

Decided before the main runs: the main measure is success averaged over the whole run, and the main
comparison is the gate against ``sharing`` and against ``own``, paired by seed. Settings were tried on seeds
100 and up, which the main runs don't use.

    python experiments/gate_test.py --seeds 16 --out results/gate.json
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.distributions import Distribution

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agents.ppo import PPOAgent, PPOConfig  # noqa: E402
from core_marl import CoffeeShopMediator, SharedExperienceBuffer, SocialActor, SocialActorConfig  # noqa: E402
from core_marl.experience_buffer import ExperienceBatch  # noqa: E402
from core_marl.gate import RETURN, GateConfig, SkillGate  # noqa: E402
from core_marl.mediator import MediatorConfig  # noqa: E402
from core_marl.trust import EarnedTrust  # noqa: E402
from envs.needle.wrapper import PATH_ACTIONS, cell_obs, random_path, walk  # noqa: E402
from envs.two_routes.wrapper import TwoRoutesWrapper, demonstrate  # noqa: E402
from experiments.picking_test import Crowd  # noqa: E402
from experiments.two_routes import SteeringPPO, _Box, _Discrete  # noqa: E402

WORLDS = ("lead", "relapse", "liar", "early", "rooms", "equal", "scratch", "trap")
NEEDLE = WORLDS[:4]
GATES = {"gate": {}, "gate-reward": dict(by_skill=False), "gate-alike": dict(alike=0.3), "gate-stubborn": dict(fade=1.0),
         "gate-sure": dict(first=False), "gate-self": {}}
ARMS = ("none", "own", "sharing", "trust", *GATES)
LIAR = "liar"
MEETING, CLONE_STEPS, OPENNESS, BC_LR = 256, 8, 0.2, 4e-3


class Rooms:
    """Needle mazes side by side. Each episode starts in a random one. Any wrong step ends it."""

    def __init__(self, paths, n_agents: int = 4) -> None:
        self.paths, self.cells = paths, [walk(p) for p in paths]
        self.agent_ids = [f"agent_{i}" for i in range(n_agents)]
        self.obs_dim = 36 * len(paths)
        self._at = {}

    def view(self, room: int, step: int) -> np.ndarray:
        obs = np.zeros(self.obs_dim, dtype=np.float32)
        obs[36 * room:36 * (room + 1)] = cell_obs(self.cells[room][step])
        return obs

    def reset_agent(self, aid: str) -> np.ndarray:
        self._at[aid] = np.random.randint(len(self.paths)), 0
        return self.view(*self._at[aid])

    def step(self, acts):
        obs, rew, term, trunc, infos = {}, {}, {}, {}, {}
        for aid, act in acts.items():
            room, i = self._at[aid]
            right = act == self.paths[room][i]
            i += right
            won = bool(right and i == len(self.paths[room]))
            self._at[aid] = room, i
            obs[aid], rew[aid], term[aid], trunc[aid] = self.view(room, i), float(won), won or not right, False
            infos[aid] = {"won": won, "unlocked": [f"room_{room}"] if won else []}
        return obs, rew, term, trunc, infos

    def demo(self, room: int):
        return [(self.view(room, i), a) for i, a in enumerate(self.paths[room])]


def build(world: str, seed: int):
    """The world, and for each agent the demonstrations it starts out knowing."""
    if world in NEEDLE:
        env = Rooms([PATH_ACTIONS])
        return env, {"agent_0": env.demo(0)}
    if world == "rooms":
        env = Rooms([random_path(10, 6, 1000 * seed + i) for i in range(4)])
        return env, {a: env.demo(i) for i, a in enumerate(env.agent_ids)}
    env = TwoRoutesWrapper("trap" if world == "trap" else "steer", 9, 8 if world == "trap" else 4, seed=seed)
    if world != "equal":
        return env, {}
    return env, {a: sum((demonstrate(env, i % 2) for _ in range(20)), []) for i, a in enumerate(env.agent_ids)}


def teach(agent: PPOAgent, demo) -> None:
    obs = torch.as_tensor(np.stack([o for o, _ in demo]))
    acts = torch.as_tensor([a for _, a in demo])
    for _ in range(300):
        loss = -agent.model(obs)[0].log_prob(acts).mean()
        agent.optimizer.zero_grad()
        loss.backward()
        agent.optimizer.step()
    agent.optimizer = torch.optim.Adam(agent.model.parameters(), lr=agent.config.lr)


def differ(agents: dict, obs: np.ndarray) -> np.ndarray:
    """The share of moves on which each pair of agents differs, averaged over ``obs``."""
    with torch.no_grad():
        dists = [ag.model(torch.as_tensor(obs))[0] for ag in agents.values()]
    if hasattr(dists[0], "probs"):
        p = torch.stack([d.probs for d in dists])
        return (0.5 * (p[:, None] - p[None]).abs().sum(-1)).mean(-1).numpy()
    mean, std = (torch.stack([getattr(d, k).reshape(len(obs)) for d in dists]) for k in ("mean", "stddev"))
    gap, wide = (mean[:, None] - mean[None]).abs(), (std[:, None] + std[None]) / 2
    return torch.erf(gap / (2 * math.sqrt(2) * wide)).mean(-1).numpy()


def run(world: str, arm: str, seed: int, steps: int) -> dict:
    torch.set_num_threads(1)
    Distribution.set_default_validate_args(False)  # input checks only; saves time
    torch.manual_seed(seed)
    np.random.seed(seed)
    env, known = build(world, seed)
    steering = world in ("equal", "scratch")
    ids, learners = env.agent_ids, [a for a in env.agent_ids if world not in NEEDLE or a != "agent_0"]
    space, cfg = _Box(env.obs_dim), PPOConfig(lr=1e-3, bc_lr=BC_LR)

    def new() -> PPOAgent:
        return SteeringPPO(space, cfg) if steering else PPOAgent(space, _Discrete(4), cfg)

    agents = {a: new() for a in ids}
    for a, demo in known.items():
        teach(agents[a], demo)
    actors = {a: SocialActor(ag, SocialActorConfig(id=a, omega_init=OPENNESS)) for a, ag in agents.items()}

    class Everyone:
        agent_ids = [*ids, LIAR] if world in ("liar", "early") else ids
        obs_space = space
        obs_dim = env.obs_dim
    mediator = CoffeeShopMediator(Everyone(), MediatorConfig(shared_reward=False))
    shared = SharedExperienceBuffer(capacity=5000)
    trust, gate = EarnedTrust() if arm == "trust" else None, SkillGate(GateConfig(**GATES[arm])) if arm in GATES else None
    act_type = torch.float32 if steering else torch.long

    obs = {a: env.reset_agent(a) for a in ids}
    recent, ended, crowd = ExperienceBatch(), [], Crowd(agents)
    curve, copying, apart = [], [], []
    for t in range(1, steps + 1):
        moves, vals, logps = crowd.act(np.stack([obs[a] for a in ids]))
        acts = dict(zip(ids, moves))
        nxt, rew, term, trunc, infos = env.step(acts)
        row = dict(observations=dict(obs), actions=dict(acts), rewards=dict(rew), terminated=dict(term),
                   truncated=dict(trunc), next_observations=dict(nxt), infos=dict(infos))
        if world == "early" or world == "liar" and t > steps // 2:
            i = np.random.randint(len(PATH_ACTIONS))
            lie = env.view(0, i), (PATH_ACTIONS[i] + np.random.randint(1, 4)) % 4, 5.0, True, False, env.view(0, i), {"unlocked": ["room_0"]}
            for part, value in zip(row.values(), lie):
                part[LIAR] = value
        for name, part in row.items():
            getattr(recent, name).append(part)
        for i, a in enumerate(ids):
            done = term[a] or trunc[a]
            agents[a].store_transition(a, obs[a], acts[a], rew[a], vals[i], logps[i], done)
            if done:
                if a in learners:
                    ended.append(infos[a]["won"])
                nxt[a] = env.reset_agent(a)
        obs = nxt
        if t % MEETING:
            continue

        for a, ag in agents.items():
            with torch.no_grad():
                last = ag.model(torch.as_tensor(obs[a]))[1].item()
            ag.update(last_vals={a: last})
        if world == "relapse" and t == steps // 2 // MEETING * MEETING:
            for a in learners:
                fresh, ag = new(), agents[a]
                ag.model, ag.optimizer, ag.bc_optimizer = fresh.model, fresh.optimizer, fresh.bc_optimizer
        curve.append(float(np.mean(ended)) if ended else 0.0)
        ended, used = [], []
        if arm != "none":
            rows, ratings, outcomes, _ = mediator.rate_experience(recent)
            shared.add(ratings, t, rows, outcomes)
            if gate:
                gate.watch(recent)
            seen = np.stack([row[a] for row in recent.observations[::8] for a in ids])
            apart_now = differ(agents, seen)
            for i, (a, actor) in enumerate(actors.items()):
                if gate:
                    plan = gate.lessons(a, {b: apart_now[i, j] for j, b in enumerate(ids)})
                elif arm == "trust":
                    teacher = trust.teacher(a, mediator.averages())
                    plan = [(teacher, RETURN, 1.0)] if teacher else []
                else:
                    plan = [(a if arm == "own" else None, RETURN, 1.0)]
                if not plan and arm.endswith("-self"):
                    plan = [(a, RETURN, 1.0)]
                strengths = []
                for _ in range(CLONE_STEPS if plan else 0):
                    teacher, skill, strength = plan[np.random.randint(len(plan))]
                    got = shared.sample(32, mediator.baseline(a) if skill == RETURN else -math.inf, source=teacher,
                                        skill=None if skill == RETURN else skill)
                    if got.observations:
                        o = np.stack([v for d in got.observations for v in d.values()])
                        u = np.asarray([v for d in got.actions for v in d.values()])
                        actor.imitate(torch.as_tensor(o), torch.as_tensor(u, dtype=act_type), strength)
                        strengths.append(strength)
                used.append(sum(strengths) / CLONE_STEPS)
        recent, crowd = ExperienceBatch(), Crowd(agents)
        copying.append(float(np.mean(used)) if used else 0.0)
        last_seen = np.stack([obs[a] for a in ids]) if arm == "none" else seen
        apart.append(float(differ(agents, last_seen)[np.triu_indices(len(ids), 1)].mean()))
    return {"world": world, "arm": arm, "seed": seed, "steps": steps, "curve": curve, "copying": copying, "apart": apart}


def _job(kwargs: dict) -> dict:
    return run(**kwargs)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--worlds", nargs="+", default=WORLDS, choices=WORLDS)
    p.add_argument("--arms", nargs="+", default=ARMS, choices=ARMS)
    p.add_argument("--seeds", type=int, default=8)
    p.add_argument("--first-seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=12_288, help="training steps per agent")
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    jobs = [dict(world=w, arm=m, seed=s, steps=a.steps)
            for s, w, m in itertools.product(range(a.first_seed, a.first_seed + a.seeds), a.worlds, a.arms)]
    began = time.time()
    with mp.get_context("spawn").Pool(a.workers) as workers:
        rows = list(workers.imap_unordered(_job, jobs))
    rows.sort(key=lambda r: (WORLDS.index(r["world"]), ARMS.index(r["arm"]), r["seed"]))
    if a.out:
        small = json.loads(json.dumps(rows), parse_float=lambda x: round(float(x), 3))
        a.out.write_text('{"runs":[\n' + ",\n".join(json.dumps(r, separators=(",", ":")) for r in small) + "\n]}\n")
    print(f"{len(rows)} runs in {time.time() - began:.0f}s")
    print("world    sharing        whole run   last tenth   copying: 1st half, last tenth   differ at the end")
    for w, m in itertools.product(a.worlds, a.arms):
        r = [x for x in rows if (x["world"], x["arm"]) == (w, m)]
        mean = {k: np.mean([x[k] for x in r], axis=0) for k in ("curve", "copying", "apart")}
        end = max(1, len(mean["curve"]) // 10)
        print(f"{w:8} {m:14} {mean['curve'].mean():8.0%} {mean['curve'][-end:].mean():12.0%} "
              f"{mean['copying'][:len(mean['copying']) // 2].mean():16.2f} {mean['copying'][-end:].mean():12.2f} "
              f"{mean['apart'][-end:].mean():20.2f}")


if __name__ == "__main__":
    main()
