"""Does it help if each agent picks its advice from its own experience?

Trains populations of PPO agents on ``envs/two_routes`` with the sharing that
``scripts/train.py`` does: everyone's steps go through the mediator and the shared
buffer, and are imitated through ``SocialActor.imitate``. There are no demonstrators.

- ``none``:          no sharing.
- ``now``:           sharing as it is by default.
- ``trust``:         earned trust picks one teacher for each agent.
- ``picking``:       each agent drops advice that ended its own episodes, and favors
                     moves from its latest good one (``core_marl.advice``).
- ``drop-only``:     ``picking`` without the favoring.
- ``picking-trust``: both.

The ``trap`` world is the one picking is meant for: the route that works for half the
agents fails for the other half. The needle maze is covered by ``poison_test.py``.

    python experiments/picking_test.py --out results/picking_advice.json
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
from torch.distributions import Categorical, Distribution, Normal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agents.ppo import PPOAgent, PPOConfig  # noqa: E402
from core_marl import CoffeeShopMediator, SharedExperienceBuffer, SocialActor, SocialActorConfig  # noqa: E402
from core_marl.advice import AdvicePicker  # noqa: E402
from core_marl.experience_buffer import ExperienceBatch  # noqa: E402
from core_marl.mediator import MediatorConfig  # noqa: E402
from core_marl.openness import LearnedOpenness, OpennessConfig  # noqa: E402
from core_marl.trust import EarnedTrust  # noqa: E402
from envs.two_routes.wrapper import VARIANTS, TwoRoutesWrapper  # noqa: E402
from experiments.two_routes import SteeringPPO, _Box, _Discrete, evaluate, with_label  # noqa: E402

ARMS = ("none", "now", "trust", "picking", "drop-only", "picking-trust")


class Crowd:
    """Lets every agent act in one pass, each with its own network. Rebuild it after any update."""

    def __init__(self, agents: dict) -> None:
        def stack(part: str, kind: str):
            return [torch.stack([getattr(getattr(ag.model, part)[i], kind).detach() for ag in agents.values()])
                    for i in (0, 2, 4)]
        self.nets = [(stack(p, "weight"), stack(p, "bias")) for p in ("actor", "critic")]
        stds = [ag.model.log_std.detach().clamp(-3, 1).exp() for ag in agents.values() if hasattr(ag.model, "log_std")]
        self.std = torch.stack(stds) if stds else None

    def act(self, obs: np.ndarray):
        outs = []
        for weights, biases in self.nets:
            x = torch.as_tensor(obs).unsqueeze(-1)
            for i, (w, b) in enumerate(zip(weights, biases)):
                x = torch.baddbmm(b.unsqueeze(-1), w, torch.tanh(x) if i else x)
            outs.append(x.squeeze(-1))
        dist = Categorical(logits=outs[0]) if self.std is None else Normal(outs[0].squeeze(-1), self.std)
        acts = dist.sample()
        return acts.tolist(), outs[1].squeeze(-1).tolist(), dist.log_prob(acts).tolist()


def run(variant: str, arm: str, seed: int, steps: int, size: int, n_agents: int, omega: float,
        meeting: int = 256, clone_steps: int = 8, bc_lr: float = 1e-3, learn: OpennessConfig | None = None,
        timetable: list | None = None) -> dict:
    """With ``learn``, each agent adjusts its own openness. ``timetable`` sets everyone's, meeting by
    meeting. Either replaces ``omega``."""
    torch.set_num_threads(1)
    Distribution.set_default_validate_args(False)  # input checks only; saves time
    torch.manual_seed(seed)
    np.random.seed(seed)
    env = TwoRoutesWrapper(variant, size, n_agents, seed=seed)
    space, cfg = _Box(env.obs_dim + 2), PPOConfig(lr=1e-3, bc_lr=bc_lr)  # 2 unused inputs, so evaluate() can be reused
    agents = {a: SteeringPPO(space, cfg) if variant == "steer" else PPOAgent(space, _Discrete(4), cfg)
              for a in env.agent_ids}
    actors = {a: SocialActor(ag, SocialActorConfig(id=a, omega_init=omega)) for a, ag in agents.items()}
    learned, critic_loss, omegas = {a: LearnedOpenness(learn) for a in agents} if learn else {}, 0.0, []
    mediator = CoffeeShopMediator(env, MediatorConfig(shared_reward=False))
    shared = SharedExperienceBuffer(capacity=5000)
    trust = EarnedTrust() if "trust" in arm else None
    picker = AdvicePicker(boost=1.0 if arm == "drop-only" else 4.0) if arm.startswith(("picking", "drop")) else None
    act_type = torch.float32 if variant == "steer" else torch.long

    obs, _ = env.reset()
    recent, curve, ended, crowd = ExperienceBatch(), [], [], Crowd(agents)
    for t in range(1, steps + 1):
        seen = with_label(np.stack([obs[a] for a in env.agent_ids]), None)
        moves, vals, logps = crowd.act(seen)
        acts = dict(zip(env.agent_ids, moves))
        nxt, rew, term, trunc, step_info = env.step(acts)
        for name, val in (("observations", obs), ("actions", acts), ("rewards", rew), ("terminated", term),
                          ("truncated", trunc), ("next_observations", dict(nxt)), ("infos", {})):
            getattr(recent, name).append(val)
        for i, a in enumerate(env.agent_ids):
            done = term[a] or trunc[a]
            agents[a].store_transition(a, seen[i], acts[a], rew[a], vals[i], logps[i], done)
            if done:
                ended.append(step_info[a]["won"])
                nxt[a] = env.reset_agent(a)
        obs = nxt
        if t % meeting:
            continue

        for a, ag in agents.items():
            if learned:
                done = ag.buffers[a].data[:len(ag.buffers[a])]
                actors[a].omega = learned[a].update(done["val"].numpy(), done["rew"].tolist(), critic_loss)
            if timetable:
                actors[a].omega = timetable[t // meeting - 1]
            with torch.no_grad():
                last = ag.model(torch.as_tensor(with_label(obs[a], None)))[1].item()
            ag.update(last_vals={a: last})
        curve.append(float(np.mean(ended)) if ended else 0.0)
        if learned:
            omegas.append([x.omega for x in actors.values()])
        ended = []
        if arm == "none":
            recent, crowd = ExperienceBatch(), Crowd(agents)
            continue
        rows, ratings, outcomes, critic_loss = mediator.rate_experience(recent)
        shared.add(ratings, t, rows, outcomes)
        if picker:
            picker.watch(recent)
        recent = ExperienceBatch()
        teachers = {a: trust.teacher(a, mediator.averages()) for a in agents} if trust else {}
        for a, actor in actors.items():
            if trust and teachers[a] is None:
                continue
            # Draws are independent, so one big draw cut into batches is the same as many small ones
            got = shared.sample(32 * clone_steps, mediator.baseline(a), source=teachers.get(a),
                                weigh=picker.weigher(a) if picker else None)
            if not got.observations:
                continue
            o = with_label(np.stack([v for d in got.observations for v in d.values()]), None)
            u = np.asarray([v for d in got.actions for v in d.values()])
            for o_part, u_part in zip(np.split(o, clone_steps), np.split(u, clone_steps)):
                actor.imitate(torch.as_tensor(o_part), torch.as_tensor(u_part, dtype=act_type))
        crowd = Crowd(agents)

    each = [evaluate(ag, variant, size, None, False, 1000 * seed + 10 * i, trapped_route=env.trapped_route[a])
            for i, (a, ag) in enumerate(agents.items())]
    return {"variant": variant, "arm": arm, "seed": seed, "omega": omega, "size": size, "steps": steps,
            "success": float(np.mean([e["success"] for e in each])),
            "success_each": [e["success"] for e in each],
            "crashed": float(np.mean([e["crashed"] for e in each])), "curve": curve,
            **({"omegas": omegas} if learned else {})}


def _job(kwargs: dict) -> dict:
    return run(**kwargs)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--variants", nargs="+", default=VARIANTS, choices=VARIANTS)
    p.add_argument("--arms", nargs="+", default=ARMS, choices=ARMS)
    p.add_argument("--seeds", type=int, default=8)
    p.add_argument("--first-seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=10_240, help="training steps per agent")
    p.add_argument("--size", type=int, default=9)
    p.add_argument("--agents", type=int, default=8)
    p.add_argument("--omegas", nargs="+", type=float, default=[0.2, 0.8])
    p.add_argument("--bc-lr", type=float, default=1e-3,
                   help="imitation learning rate at openness 1; was 1e-3 when this study ran, now 4e-3")
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    # Openness means nothing without sharing, so that arm runs once
    jobs = [dict(variant=v, arm=m, seed=s, steps=a.steps, size=a.size, n_agents=a.agents, omega=w, bc_lr=a.bc_lr)
            for s, v, m, w in itertools.product(range(a.first_seed, a.first_seed + a.seeds), a.variants, a.arms, a.omegas)
            if m != "none" or w == a.omegas[0]]
    began = time.time()
    with mp.get_context("spawn").Pool(a.workers) as workers:
        rows = list(workers.imap_unordered(_job, jobs))
    rows.sort(key=lambda r: (r["variant"], r["arm"], r["omega"], r["seed"]))
    if a.out:
        small = json.loads(json.dumps(rows), parse_float=lambda x: round(float(x), 4))
        a.out.write_text('{"runs":[\n' + ",\n".join(json.dumps(r, separators=(",", ":")) for r in small) + "\n]}\n")
    print(f"{len(rows)} runs in {time.time() - began:.0f}s")
    print("world  sharing       openness | success at the end (each seed)   while training  trapped or crashed")
    for v, m, w in itertools.product(a.variants, a.arms, a.omegas):
        r = [x for x in rows if (x["variant"], x["arm"], x["omega"]) == (v, m, w)]
        if r:
            print(f"{v:6} {m:13} {w:8} | {np.mean([x['success'] for x in r]):5.0%} "
                  f"({' '.join(format(x['success'], '.0%') for x in r)}) {np.mean([x['curve'] for x in r]):8.0%} "
                  f"{np.mean([x['crashed'] for x in r]):8.0%}")


if __name__ == "__main__":
    main()
