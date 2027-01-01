"""Which of the sharing fixes made blind agents learn the needle maze?

Three things changed in the sharing between the two rounds of ``sharing_checks.py``:

- ``picking``:   old: the 32 most surprising steps (absolute TD error), reused for
                 every imitation step of a meeting. New: steps rated by how much
                 better things went from there on than expected, 32 drawn in
                 proportion to that, afresh for each imitation step.
- ``optimizer``: old: openness scales the imitation loss, and the step goes through
                 the agent's PPO optimizer. New: a separate optimizer, with openness
                 scaling the step size.
- ``eviction``:  old: a full buffer drops the lowest original priority. New: age counts.

This switches each one on and off by itself. Every arm gets the same seeds, the same
number of environment steps, and the same number of imitation steps. Every agent has
its own network of the same size in every arm.

``--study fixes`` runs all 8 combinations. ``--study picking`` takes picking apart.
``--study layouts`` repeats the main arms on a different random path for every seed.
``--study rules --on-mistake back`` compares the picking rules in a maze where a wrong
step sets the agent back one cell instead of ending the episode. ``--study buffer``
checks how much of the score's effect comes from what the full buffer keeps.

    python experiments/fix_ablation.py --study fixes --out results/fix_ablation_fixes.json
"""
from __future__ import annotations

import argparse
import heapq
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
from core_marl.experience_buffer import ExperienceBatch, PrioritizedMemory  # noqa: E402
from core_marl.mediator import MediatorConfig  # noqa: E402
from envs.needle.wrapper import PATH_ACTIONS, SIZE, NeedleWrapper, cell_obs, random_path  # noqa: E402
from experiments.sharing_checks import ORACLE, add_row  # noqa: E402

FIELDS = ("observations", "actions", "rewards", "terminated", "truncated", "next_observations")
# rating: "surprise", "return", or "none", which makes eviction drop the oldest
# draw: "top", "weighted" or "random"
# unit: "moment" shares all agents' steps at one time together, "step" shares them one by one
OLD_PICKING = dict(rating="surprise", draw="top", unit="moment", fresh=False)
NEW_PICKING = dict(rating="return", draw="weighted", unit="step", fresh=True)


def arm(new_picking=True, own_optimizer=True, aged_eviction=True, **changes) -> dict:
    return {**(NEW_PICKING if new_picking else OLD_PICKING), "own_optimizer": own_optimizer,
            "aged_eviction": aged_eviction, **changes}


FIXES = {
    "+".join(n for n, on in (("picking", p), ("optimizer", o), ("eviction", e)) if on) or "none": arm(p, o, e)
    for p, o, e in itertools.product((False, True), repeat=3)
}
PICKING = {  # optimizer and eviction fixed throughout
    "old picking": arm(False),
    "old, one by one": arm(False, unit="step"),
    "surprise, top, fresh": arm(rating="surprise", draw="top"),
    "surprise, weighted": arm(rating="surprise"),
    "return, top": arm(draw="top"),
    "return, weighted, reused": arm(fresh=False),
    "new picking": arm(),
    "return, random": arm(draw="random"),
    "random": arm(rating="none", draw="random"),
}
LAYOUTS = {**{n: FIXES[n] for n in ("none", "picking", "optimizer+eviction", "picking+optimizer+eviction")},
           "random": PICKING["random"]}
# The three rules with everything else equal, for the maze where mistakes don't end the episode
RULES = {n: PICKING[n] for n in ("old picking", "old, one by one", "random", "new picking")}
# Can the score work through what a full buffer keeps, instead of through the draw?
BUFFER = {
    "return, random": PICKING["return, random"],
    "return, random, old eviction": arm(aged_eviction=False, draw="random"),
    "return, random, nothing evicted": arm(draw="random", capacity=50_000),
    "new picking": arm(),
    "new picking, nothing evicted": arm(capacity=50_000),
    "random": PICKING["random"],
}
STUDIES = {"fixes": FIXES, "picking": PICKING, "layouts": LAYOUTS, "rules": RULES, "buffer": BUFFER}


class _ByPriority(PrioritizedMemory):
    def __lt__(self, other):
        return self.priority < other.priority


class OldEvictionBuffer(SharedExperienceBuffer):
    """Evicts by original priority, as the buffer did before. Drawing still counts age."""

    def add(self, priorities, timestamp, batch, outcomes=None) -> None:
        for i, p in enumerate(priorities):
            row = (*(getattr(batch, f)[i] for f in FIELDS), batch.infos[i])
            item = _ByPriority(p, timestamp, row, self._rank(p, timestamp), math.inf)
            push = heapq.heappush if len(self._storage) < self.capacity else heapq.heappushpop
            push(self._storage, item)


def split(batch: ExperienceBatch) -> ExperienceBatch:
    """One row per agent and moment, in the order the mediator rates them."""
    out = ExperienceBatch()
    for i, obs in enumerate(batch.observations):
        for a in obs:
            add_row(out, *({a: getattr(batch, f)[i][a]} for f in FIELDS if f != "truncated"))
            out.truncated[-1] = {a: batch.truncated[i][a]}
    return out


def chance(right: np.ndarray, on_mistake: str, max_steps: int) -> float:
    """Exact chance of an episode reaching the exit, given the chance of a right move in each cell."""
    if on_mistake == "end":
        return float(right.prod())
    at, won = np.eye(len(right))[0], 0.0
    for _ in range(max_steps):
        forward, back = at * right, at * (1 - right)
        won += forward[-1]
        at = np.append(back[1:], 0.0) + np.insert(forward[:-1], 0, back[0])
    return float(won)


def run(name: str, cfg: dict, scenario: str, omega: float, seed: int, steps: int, length: int | None = None,
        on_mistake: str = "end", clone_steps: int = 8, meeting: int = 256, bc_lr: float = 1e-3) -> dict:
    """``length`` None is the standard maze. Otherwise the seed also draws a path of that length."""
    torch.set_num_threads(1)
    Distribution.set_default_validate_args(False)  # input checks only; saves time
    torch.manual_seed(seed)
    np.random.seed(seed)
    size = SIZE if length is None else 8
    path = PATH_ACTIONS if length is None else random_path(length, size, seed)
    env = NeedleWrapper(n_agents=4, path_actions=path, size=size, on_mistake=on_mistake)
    blind = env.agent_ids[1:]
    agents = {a: PPOAgent(env.obs_space, env.act_space, PPOConfig(lr=1e-3, bc_lr=bc_lr)) for a in blind}
    actors = {a: SocialActor(ag, SocialActorConfig(id=a, omega_init=omega)) for a, ag in agents.items()}
    mediator = CoffeeShopMediator(env, MediatorConfig(shared_reward=False))
    shared = (SharedExperienceBuffer if cfg["aged_eviction"] else OldEvictionBuffer)(cfg.get("capacity", 5000))
    obs_on_path = np.stack([cell_obs(c, size) for c in env.path[:-1]])
    cells, moves = torch.as_tensor(obs_on_path), torch.as_tensor(path)
    best_move = {c.tobytes(): m for c, m in zip(obs_on_path, path)}

    def share(batch: ExperienceBatch, t: int) -> None:
        if cfg["rating"] == "return":
            rows, ratings, _, _ = mediator.rate_experience(batch)
        else:
            td, _ = mediator.evaluate_and_prioritize(batch)
            if cfg["rating"] == "none":
                td = torch.ones_like(td)
            if cfg["unit"] == "moment":
                rows, ratings = batch, td.view(len(batch.observations), -1).amax(1).tolist()
            else:
                rows, ratings = split(batch), td.tolist()
        shared.add(ratings, t, rows)

    def choose(t: int):
        if cfg["draw"] == "random":
            picks = np.random.choice(len(shared), 32, replace=False)
            rows = [shared._storage[i].data[:2] for i in picks]
        else:
            got = shared.sample_top(t, 32) if cfg["draw"] == "top" else shared.sample(32)
            rows = list(zip(got.observations, got.actions))
        return (torch.as_tensor(np.stack([v for d, _ in rows for v in d.values()])),
                torch.as_tensor([v for _, d in rows for v in d.values()]),
                np.mean([a == ORACLE for d, _ in rows for a in d]))

    obs, _ = env.reset()
    recent, curve, oracle_share = ExperienceBatch(), [], []
    wins = episodes = updates = examples = 0
    for t in range(1, steps + 1):
        info = {a: actors[a].act(obs[a]) for a in blind}
        acts = {ORACLE: env.expert_action(ORACLE), **{a: i["action"] for a, i in info.items()}}
        nxt, rew, term, trunc, _ = env.step(acts)
        who = env.agent_ids if scenario == "all" else [ORACLE]
        add_row(recent, *({a: d[a] for a in who} for d in (obs, acts, rew, term, nxt)))
        recent.truncated[-1] = {a: trunc[a] for a in who}
        for a in env.agent_ids:
            done = term[a] or trunc[a]
            if a != ORACLE:
                agents[a].store_transition(a, obs[a], acts[a], rew[a], info[a]["val"], info[a]["logp"], done)
                wins += int(rew[a])
                episodes += done
            if done:
                nxt[a] = env.reset_agent(a)
        obs = nxt
        if t % meeting:
            continue

        for a, ag in agents.items():
            with torch.no_grad():
                last = ag.model(torch.as_tensor(obs[a]))[1].item()
            ag.update(last_vals={a: last})
        share(recent, t)
        recent = ExperienceBatch()
        for k in range(clone_steps):
            if k == 0 or cfg["fresh"]:
                o, u, from_oracle = choose(t)
            oracle_share.append(from_oracle)
            updates, examples = updates + 1, examples + len(o)
            for a, actor in actors.items():
                if cfg["own_optimizer"]:
                    actor.imitate(o, u)
                    continue
                agents[a].optimizer.zero_grad(set_to_none=True)
                actor.incorporate_shared_experience(o, u).backward()
                agents[a].optimizer.step()

        with torch.no_grad():
            right = torch.stack([ag.model(cells)[0].probs[range(len(moves)), moves] for ag in agents.values()])
        curve.append({
            "t": t,
            "reach": float(np.mean([chance(r, on_mistake, env.max_steps) for r in right.double().numpy()])),
            "clean": right.prod(1).mean().item(),  # without a single mistake
            "cells_shared": len({x.numpy().tobytes() for x in o}),
            "good_moves": float(np.mean([best_move[x.numpy().tobytes()] == int(m) for x, m in zip(o, u)])),
        })
    return {"arm": name, "scenario": scenario, "omega": omega, "length": length, "on_mistake": on_mistake, "seed": seed,
            "steps": steps, "bc_lr": bc_lr, "oracle_share": float(np.mean(oracle_share)),
            "updates": updates, "examples": examples, "wins": wins, "episodes": int(episodes), "curve": curve}


def _job(kwargs: dict) -> dict:
    return run(**kwargs)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--study", choices=STUDIES, default="fixes")
    p.add_argument("--arms", nargs="+", help="only these arms of the study")
    p.add_argument("--scenarios", nargs="+", default=("oracle", "all"), choices=("oracle", "all"),
                   help="whose steps are shared")
    p.add_argument("--omegas", nargs="+", type=float, default=[0.8])
    p.add_argument("--lengths", nargs="+", type=int, help="draw a random path of this length per seed (layouts: 8 15 30)")
    p.add_argument("--on-mistake", choices=("end", "back"), default="end", help="what a wrong step does")
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--steps", type=int, default=10_240)
    p.add_argument("--bc-lr", type=float, default=1e-3,
                   help="imitation learning rate at openness 1; was 1e-3 when this study ran, now 4e-3")
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    arms = {n: c for n, c in STUDIES[a.study].items() if not a.arms or n in a.arms}
    lengths = a.lengths or ([8, 15, 30] if a.study == "layouts" else [None])
    jobs = [dict(name=n, cfg=c, scenario=s, omega=w, seed=i, steps=a.steps, length=k,
                 on_mistake=a.on_mistake, bc_lr=a.bc_lr)
            for i, k, s, w, (n, c) in itertools.product(range(a.seeds), lengths, a.scenarios, a.omegas, arms.items())]
    began = time.time()
    with mp.get_context("spawn").Pool(a.workers) as workers:
        rows = list(workers.imap_unordered(_job, jobs))
    rows.sort(key=lambda r: (r["length"] or 0, r["scenario"], r["omega"], list(arms).index(r["arm"]), r["seed"]))
    if a.out:
        small = json.loads(json.dumps(rows), parse_float=lambda x: round(float(x), 4))
        a.out.write_text('{"runs":[\n' + ",\n".join(json.dumps(r, separators=(",", ":")) for r in small) + "\n]}\n")
    print(f"{len(rows)} runs in {time.time() - began:.0f}s")
    for k, s, w in itertools.product(lengths, a.scenarios, a.omegas):
        print(f"\npath {k or 'standard'}, sharing {s}, openness {w}: chance of reaching the exit")
        for n in arms:
            r = [x for x in rows if (x["arm"], x["length"], x["scenario"], x["omega"]) == (n, k, s, w)]
            end = np.array([x["curve"][-1]["reach"] for x in r])
            last = [np.mean([x["curve"][-1][key] for x in r]) for key in ("cells_shared", "good_moves")]
            print(f"  {n:26} mean {end.mean():6.1%}  median {np.median(end):6.1%}  lowest {end.min():6.1%}  "
                  f"highest {end.max():6.1%}  cells {last[0]:4.1f}  good moves {last[1]:4.0%}  "
                  f"from oracle {np.mean([x['oracle_share'] for x in r]):4.0%}  examples {r[0]['examples']}\n"
                  f"{'':29}each seed {' '.join(f'{v:.0%}' for v in end)}")


if __name__ == "__main__":
    main()
