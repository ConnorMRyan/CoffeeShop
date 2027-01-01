"""Does sharing lock agents onto the first, worse solution when good rewards are rare?

``envs/rare_exit`` has a short exit worth 1.0 behind a bridge a random walker
almost always falls off, and a long exit worth 0.4 that wandering finds often. So
agents nearly always find the worse exit first. The question is whether they later
find and switch to the better one, and whether sharing makes that rarer than
plain PPO does.

Arms, each with four agents that each have their own network and their own copy
of the maze:

- ``ppo``:       every agent learns alone.
- ``share``:     the sharing in ``scripts/train.py``: steps rated
                 ``max(0, return - V(s))``, agents skip episodes that did worse than
                 their own average, 32 steps drawn in proportion to the rating for
                 each of 8 imitation steps per meeting, openness sets the step size.
- ``share-old``: the earlier, uncapped rule: the 32 moments with the largest
                 absolute TD error (surprise, good or bad), reused for every imitation
                 step, cloned through the PPO optimizer with openness on the loss.

    python experiments/rare_exit.py --seeds 10 --out results/rare_exit.json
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
from envs.rare_exit.wrapper import VARIANTS, RareExitWrapper  # noqa: E402

ARMS = ("ppo", "share", "share-old")
EXITS = ("short", "long", "fell", "timeout")
FIELDS = ("observations", "actions", "rewards", "terminated", "truncated", "next_observations")


def evaluate(agent: PPOAgent, variant: str, seed: int, episodes: int = 100) -> dict:
    """Where one frozen policy ends up: greedily once, and sampled ``episodes`` times."""
    env = RareExitWrapper(variant, n_agents=episodes)
    gen = torch.Generator().manual_seed(seed)
    out = {}
    for mode in ("greedy", "sampled"):
        ids = env.agent_ids[:1] if mode == "greedy" else env.agent_ids
        obs = {a: env.reset_agent(a) for a in ids}
        ends, ret = {}, {}
        while obs:
            live = list(obs)
            with torch.no_grad():
                dist, _ = agent.model(torch.as_tensor(np.stack([obs[a] for a in live])))
            acts = dist.probs.argmax(-1) if mode == "greedy" else torch.multinomial(dist.probs, 1, generator=gen).squeeze(-1)
            nxt, rew, term, trunc, info = env.step(dict(zip(live, acts.tolist())))
            for a in live:
                if term[a] or trunc[a]:
                    ends[a], ret[a] = info[a]["exit"], rew[a]
                    del nxt[a]
            obs = nxt
        if mode == "greedy":
            out["greedy"] = ends[ids[0]]
        else:
            out["sampled"] = {e: sum(v == e for v in ends.values()) / episodes for e in EXITS}
            out["sampled_return"] = float(np.mean(list(ret.values())))
    return out


def run(variant: str, arm: str, seed: int, steps: int, omega: float, n_agents: int = 4,
        meeting: int = 256, clone_steps: int = 8) -> dict:
    torch.set_num_threads(1)
    Distribution.set_default_validate_args(False)  # input checks only; saves time
    torch.manual_seed(seed)
    np.random.seed(seed)
    env = RareExitWrapper(variant, n_agents)
    agents = {a: PPOAgent(env.obs_space, env.act_space, PPOConfig(lr=1e-3)) for a in env.agent_ids}
    actors = {a: SocialActor(ag, SocialActorConfig(id=a, omega_init=omega)) for a, ag in agents.items()}
    mediator = CoffeeShopMediator(env, MediatorConfig(shared_reward=False))
    shared = SharedExperienceBuffer(capacity=5000)

    obs, _ = env.reset()
    recent = ExperienceBatch()
    history = {a: [] for a in env.agent_ids}  # (step, exit, return) for every finished episode
    for t in range(1, steps + 1):
        info = {a: actors[a].act(obs[a]) for a in env.agent_ids}
        acts = {a: int(i["action"]) for a, i in info.items()}
        nxt, rew, term, trunc, step_info = env.step(acts)
        for name, val in zip(FIELDS, (obs, acts, rew, term, trunc, dict(nxt))):
            getattr(recent, name).append(val)
        recent.infos.append({})
        for a in env.agent_ids:
            done = term[a] or trunc[a]
            agents[a].store_transition(a, obs[a], acts[a], rew[a], info[a]["val"], info[a]["logp"], done)
            if done:
                history[a].append((t, step_info[a]["exit"], rew[a]))
                nxt[a] = env.reset_agent(a)
        obs = nxt
        if t % meeting:
            continue

        for a, ag in agents.items():
            with torch.no_grad():
                last = ag.model(torch.as_tensor(obs[a]))[1].item()
            ag.update(last_vals={a: last})
        if arm == "share":
            rated, ratings, outcomes, _ = mediator.rate_experience(recent)
            shared.add(ratings, t, rated, outcomes)
            for _ in range(clone_steps):
                for a, actor in actors.items():
                    got = shared.sample(32, min_outcome=mediator.baseline(a))
                    if not got.observations:
                        continue  # nothing shared is worth this agent copying yet
                    o = torch.as_tensor(np.stack([v for d in got.observations for v in d.values()]))
                    u = torch.as_tensor([v for d in got.actions for v in d.values()])
                    actor.imitate(o, u)
        elif arm == "share-old":
            td, _ = mediator.evaluate_and_prioritize(recent)
            shared.add(td.view(len(recent.observations), -1).amax(1).tolist(), t, recent)
            got = shared.sample_top(t, 32)
            o = torch.as_tensor(np.stack([v for d in got.observations for v in d.values()]))
            u = torch.as_tensor([v for d in got.actions for v in d.values()])
            for _ in range(clone_steps):
                for a, actor in actors.items():
                    agents[a].optimizer.zero_grad(set_to_none=True)
                    actor.incorporate_shared_experience(o, u).backward()
                    agents[a].optimizer.step()
        recent = ExperienceBatch()

    per_agent = []
    for i, (a, ag) in enumerate(agents.items()):
        h = history[a]
        exits = [e for _, e, _ in h]
        wins = [e for e in exits if e in ("short", "long")]
        late = [r for s, _, r in h if s > 0.9 * steps]
        per_agent.append({
            "first_exit": wins[0] if wins else None,
            "first_short": next((s for s, e, _ in h if e == "short"), None),
            "first_long": next((s for s, e, _ in h if e == "long"), None),
            "short_found": exits.count("short"),
            "episodes": len(h),
            "late_return": float(np.mean(late)) if late else 0.0,
            "late_exits": {e: sum(1 for s, x, _ in h if s > 0.9 * steps and x == e) for e in EXITS},
            **evaluate(ag, variant, 1000 * seed + i),
        })
    return {"variant": variant, "arm": arm, "seed": seed, "steps": steps, "omega": omega, "agents": per_agent}


def _job(kwargs: dict) -> dict:
    return run(**kwargs)


def summarize(rows: list, variants, arms) -> None:
    print(f"{'maze':10} {'arm':10} {'agents':>6} {'short':>6} {'long':>6} {'none':>5} | {'ever found short':>16} "
          f"{'of those, settled short':>24} | {'eval return':>11} {'late train return':>17}")
    for v, m in itertools.product(variants, arms):
        ags = [g for r in rows if (r["variant"], r["arm"]) == (v, m) for g in r["agents"]]
        if not ags:
            continue
        g = [x["greedy"] for x in ags]
        found = [x for x in ags if x["short_found"]]
        settled = sum(x["greedy"] == "short" for x in found)
        print(f"{v:10} {m:10} {len(ags):6} {g.count('short'):6} {g.count('long'):6} "
              f"{len(g) - g.count('short') - g.count('long'):5} | {len(found):16} {settled:>17}/{len(found):<6} | "
              f"{np.mean([x['sampled_return'] for x in ags]):11.3f} {np.mean([x['late_return'] for x in ags]):17.3f}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--variants", nargs="+", default=VARIANTS[:3], choices=VARIANTS)
    p.add_argument("--arms", nargs="+", default=ARMS, choices=ARMS)
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--steps", type=int, default=30_720, help="training steps per agent")
    p.add_argument("--omega", type=float, default=0.2, help="openness, as in scripts/train.py")
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    jobs = [dict(variant=v, arm=m, seed=s, steps=a.steps, omega=a.omega)
            for s, v, m in itertools.product(range(a.seeds), a.variants, a.arms)]
    began, rows = time.time(), []
    with mp.get_context("spawn").Pool(a.workers) as workers:
        for row in workers.imap_unordered(_job, jobs):
            rows.append(row)
            print(f"done {row['variant']} {row['arm']} seed {row['seed']}: "
                  f"{[x['greedy'] for x in row['agents']]} ({time.time() - began:.0f}s)", flush=True)
            if a.out:
                a.out.write_text(json.dumps({"args": {**vars(a), "out": str(a.out)}, "runs": rows}))
    print(f"{len(rows)} runs in {time.time() - began:.0f}s")
    summarize(rows, a.variants, a.arms)


if __name__ == "__main__":
    main()
