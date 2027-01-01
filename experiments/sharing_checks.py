"""Sanity checks for the sharing in scripts/train.py, before spending GPU time.

One scripted oracle knows the safe path through ``envs/needle``. Three blind PPO
agents, each with its own network, almost never find the exit by chance. Sharing
goes through the real mediator, buffer and imitation code.

Scenarios:

- ``all``:      every agent's steps are shared, as in scripts/train.py.
- ``oracle``:   only the oracle's steps are shared, so nothing bad can get in.
- ``poisoned``: as ``oracle``, plus a saboteur that reports a reward of 5 for the
                wrong move in every cell.

Three ways to share:

- ``better``: what scripts/train.py does now. Steps are rated by how much better
              things went than expected, drawn in proportion to that, and
              imitated with a step size set by openness.
- ``top``:    what it did before: the 32 most surprising steps.
- ``random``: a control for ``top``: the same buffer, but 32 steps at random.

    python experiments/sharing_checks.py --out results/sharing_checks.json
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
from torch.distributions import Distribution

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agents.ppo import PPOAgent, PPOConfig  # noqa: E402
from core_marl import CoffeeShopMediator, SharedExperienceBuffer, SocialActor, SocialActorConfig  # noqa: E402
from core_marl.experience_buffer import ExperienceBatch  # noqa: E402
from core_marl.mediator import MediatorConfig  # noqa: E402
from envs.needle.wrapper import PATH, PATH_ACTIONS, NeedleWrapper, cell_obs  # noqa: E402
from utils.diversity import calculate_population_diversity  # noqa: E402

SCENARIOS = ("all", "oracle", "poisoned")
PICKS = ("better", "top", "random")
ORACLE = "agent_0"
CELLS = np.stack([cell_obs(c) for c in PATH[:-1]])
MOVES = np.array(PATH_ACTIONS)


def add_row(batch: ExperienceBatch, obs, acts, rew, term, nxt) -> None:
    batch.observations.append(obs)
    batch.actions.append(acts)
    batch.rewards.append(rew)
    batch.terminated.append(term)
    batch.truncated.append({a: False for a in obs})
    batch.next_observations.append(nxt)
    batch.infos.append({})


def poison() -> ExperienceBatch:
    batch = ExperienceBatch()
    for cell, move in zip(CELLS, MOVES):
        add_row(batch, {ORACLE: cell}, {ORACLE: int(move + 1) % 4}, {ORACLE: 5.0}, {ORACLE: True}, {ORACLE: cell})
    return batch


def run(scenario: str, pick: str, omega: float, seed: int, steps: int, clone_steps: int, meeting: int = 256,
        bc_lr: float = 1e-3) -> dict:
    torch.set_num_threads(1)
    Distribution.set_default_validate_args(False)  # input checks only; saves time
    torch.manual_seed(seed)
    np.random.seed(seed)
    env = NeedleWrapper(n_agents=4)
    blind = env.agent_ids[1:]
    agents = {a: PPOAgent(env.obs_space, env.act_space, PPOConfig(lr=1e-3, bc_lr=bc_lr)) for a in blind}
    actors = {a: SocialActor(ag, SocialActorConfig(id=a, omega_init=omega)) for a, ag in agents.items()}
    mediator = CoffeeShopMediator(env, MediatorConfig(shared_reward=False))
    shared = SharedExperienceBuffer(capacity=5000)
    cells, moves = torch.as_tensor(CELLS), torch.as_tensor(MOVES)

    def share(batch: ExperienceBatch, t: int) -> None:
        if pick == "better":
            steps_, ratings, _, _ = mediator.rate_experience(batch)
            shared.add(ratings, t, steps_)
            return
        td, _ = mediator.evaluate_and_prioritize(batch)
        shared.add(td.view(len(batch.observations), -1).amax(1).tolist(), t, batch)

    def choose(t: int):
        if pick == "random":
            chosen = np.random.choice(len(shared), 32, replace=False)
            rows = [shared._storage[i].data[:2] for i in chosen]
        else:
            got = shared.sample(32) if pick == "better" else shared.sample_top(t, 32)
            rows = list(zip(got.observations, got.actions))
        return (torch.as_tensor(np.stack([v for d, _ in rows for v in d.values()])),
                torch.as_tensor([v for _, d in rows for v in d.values()]))

    obs, _ = env.reset()
    recent, curve, wins, episodes = ExperienceBatch(), [], 0, 0
    for t in range(1, steps + 1):
        info = {a: actors[a].act(obs[a]) for a in blind}
        acts = {ORACLE: env.expert_action(ORACLE), **{a: i["action"] for a, i in info.items()}}
        nxt, rew, term, _, _ = env.step(acts)
        who = env.agent_ids if scenario == "all" else [ORACLE]
        add_row(recent, *({a: d[a] for a in who} for d in (obs, acts, rew, term, nxt)))
        for a in env.agent_ids:
            if a != ORACLE:
                agents[a].store_transition(a, obs[a], acts[a], rew[a], info[a]["val"], info[a]["logp"], term[a])
                wins += int(rew[a])
                episodes += term[a]
            if term[a]:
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
        if scenario == "poisoned":
            share(poison(), t)
        for k in range(clone_steps):
            # The old sharing used one batch per meeting; the new one draws each time
            if k == 0 or pick == "better":
                o, u = choose(t)
            for a, actor in actors.items():
                if pick == "better":
                    actor.imitate(o, u)
                    continue
                agents[a].optimizer.zero_grad(set_to_none=True)
                actor.incorporate_shared_experience(o, u).backward()
                agents[a].optimizer.step()

        with torch.no_grad():
            dists, vals = zip(*(ag.model(cells) for ag in agents.values()))
        right = torch.stack([d.probs[range(len(moves)), moves] for d in dists])
        on_path = {c.tobytes(): m for c, m in zip(CELLS, MOVES)}
        good = [on_path[x.numpy().tobytes()] == int(m) for x, m in zip(o, u)]
        curve.append({
            "t": t,
            "reach": right.prod(1).mean().item(),  # exact chance of an unbroken run to the exit
            "loss": -right.log().mean().item(),
            "diversity": calculate_population_diversity([d.probs.numpy() for d in dists]),
            "max_value": max(v.abs().max().item() for v in vals),
            "cells_shared": len({x.numpy().tobytes() for x in o}),
            "good_moves": float(np.mean(good)),
        })
    finite = all(torch.isfinite(p).all().item() for ag in agents.values() for p in ag.model.parameters())
    return {"scenario": scenario, "pick": pick, "omega": omega, "seed": seed, "clone_steps": clone_steps, "bc_lr": bc_lr,
            "wins": wins, "episodes": int(episodes), "finite": finite, "curve": curve}


def _job(kwargs: dict) -> dict:
    return run(**kwargs)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scenarios", nargs="+", default=SCENARIOS, choices=SCENARIOS)
    p.add_argument("--picks", nargs="+", default=PICKS, choices=PICKS)
    p.add_argument("--omegas", nargs="+", type=float, default=[0.0, 0.2, 0.8])
    p.add_argument("--clone-steps", nargs="+", type=int, default=[1, 8], help="imitation steps per meeting; scripts/train.py now does 8, it used to do 1")
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--steps", type=int, default=10_240)
    p.add_argument("--bc-lr", type=float, default=1e-3,
                   help="imitation learning rate at openness 1; was 1e-3 when this study ran, now 4e-3")
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    jobs = [dict(scenario=s, pick=k, omega=w, seed=i, steps=a.steps, clone_steps=c, bc_lr=a.bc_lr)
            for i, s, k, c, w in
            itertools.product(range(a.seeds), a.scenarios, a.picks, a.clone_steps, a.omegas)]
    began = time.time()
    with mp.get_context("spawn").Pool(a.workers) as workers:
        rows = list(workers.imap_unordered(_job, jobs))
    rows.sort(key=lambda r: (r["scenario"], r["pick"], r["clone_steps"], r["omega"], r["seed"]))
    if a.out:
        small = json.loads(json.dumps(rows), parse_float=lambda x: round(float(x), 4))
        lines = ",\n".join(json.dumps(r, separators=(",", ":")) for r in small)
        a.out.write_text('{"runs":[\n' + lines + "\n]}\n")
    print(f"{len(rows)} runs in {time.time() - began:.0f}s")
    print("scenario  pick   clones omega | reach exit (each seed)          loss first>last  diversity  max|V|  "
          "cells shared  good moves  finite")
    for s, k, c, w in itertools.product(a.scenarios, a.picks, a.clone_steps, a.omegas):
        r = [x for x in rows if (x["scenario"], x["pick"], x["clone_steps"], x["omega"]) == (s, k, c, w)]

        def avg(key, i=-1):
            return np.mean([x["curve"][i][key] for x in r])
        print(f"{s:9} {k:6} {c:6} {w:5} | {avg('reach'):6.1%} ({' '.join(format(x['curve'][-1]['reach'], '.0%') for x in r)})"
              f"  {avg('loss', 0):6.2f} > {avg('loss'):5.2f}  {avg('diversity'):6.3f}  {avg('max_value'):6.2f}"
              f"  {avg('cells_shared'):6.1f}/15  {avg('good_moves'):6.0%}  {all(x['finite'] for x in r)}")


if __name__ == "__main__":
    main()
