"""Can one bad agent take over what everyone learns? And do the defences help?

Runs in ``envs/needle`` with a scripted oracle, a saboteur and three blind PPO
agents. Everyone's steps are shared. The saboteur shares the wrong move for cells on
the safe path, in one-step episodes, and reports a reward for each:

- ``honest``:   0, which is what the move really earned.
- ``inverted``: 1, as if its reward signal were upside down.
- ``boast``:    5, more than anyone can really earn.

It starts either at step 0 or halfway, once the blind agents have learned the path.
One more case, ``relapse``, has no saboteur: the blind agents forget everything
halfway, to see whether a defence gets in the way of learning it again. In
``turncoat`` cases the saboteur plays like the oracle for the first third, to earn
trust, and only then starts.

Defences: ``none``, ``filter`` (the mediator's baseline filter), ``dampener`` (its
gossip dampener), ``both``, ``trust`` (``core_marl.trust``: one teacher at a time,
judged by whether copying it pays off), ``picking`` (``core_marl.advice``: agents drop
advice that ended their own episodes), ``picking-trust`` (both), and
``voices``, an idea that is not in the framework: pick who to copy at random first, so
that no agent can fill the batch.

    python experiments/poison_test.py --out results/poison_test.json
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
from core_marl.advice import AdvicePicker  # noqa: E402
from core_marl.experience_buffer import ExperienceBatch  # noqa: E402
from core_marl.mediator import MediatorConfig  # noqa: E402
from core_marl.openness import LearnedOpenness, OpennessConfig  # noqa: E402
from core_marl.trust import EarnedTrust  # noqa: E402
from envs.needle.wrapper import NeedleWrapper  # noqa: E402
from experiments.sharing_checks import CELLS, MOVES, add_row  # noqa: E402

CLAIMS = {"honest": 0.0, "inverted": 1.0, "boast": 5.0, "turncoat": 1.0, "turncoat-boast": 5.0}
TURNS = 1 / 3
DEFENCES = ("none", "filter", "dampener", "both", "voices", "trust", "picking", "picking-trust")
ORACLE, SABOTEUR = "agent_0", "agent_1"
# "small" is what every result used at first. "train" copies the sizes and rates in conf/.
SETUPS = {
    "small": dict(hidden=64, lr=1e-3, critic_hidden=64, critic_lr=1e-3, horizon=256, meeting=256),
    "train": dict(hidden=512, lr=3e-4, critic_hidden=1024, critic_lr=5e-4, horizon=2000, meeting=1000),
}
CASES = {
    "clean": ("clean", 0.0), "relapse": ("relapse", 0.5), "honest": ("honest", 0.0),
    "inverted": ("inverted", 0.0), "inverted-late": ("inverted", 0.5),
    "boast": ("boast", 0.0), "boast-late": ("boast", 0.5),
    "turncoat": ("turncoat", 0.0), "turncoat-boast": ("turncoat-boast", 0.0),
}


def pick_by_voice(shared: SharedExperienceBuffer, n: int):
    """Give every agent with something worth sharing the same share of the batch."""
    by_agent: dict = {}
    for m in shared._storage:
        if np.isfinite(m.rank):
            by_agent.setdefault(next(iter(m.data[0])), []).append(m)
    rows = []
    for who in np.random.choice(sorted(by_agent), n) if by_agent else []:
        ranks = np.array([m.rank for m in by_agent[who]])
        weights = np.exp(ranks - ranks.max())
        rows.append(by_agent[who][np.random.choice(len(ranks), p=weights / weights.sum())])
    return SharedExperienceBuffer._to_batch(rows)


def run(poison: str, start: float, defence: str, seed: int, steps: int, omega: float, meeting: int | None = None,
        clone_steps: int = 8, bc_lr: float = 1e-3, setup: str = "small", learn: OpennessConfig | None = None,
        timetable: list | None = None) -> dict:
    """With ``learn``, each agent adjusts its own openness. ``timetable`` sets everyone's, meeting by
    meeting. Either replaces ``omega``."""
    size = SETUPS[setup]
    meeting, horizon = meeting or size["meeting"], size["horizon"]
    torch.set_num_threads(1)
    Distribution.set_default_validate_args(False)  # input checks only; saves time
    torch.manual_seed(seed)
    np.random.seed(seed)
    env = NeedleWrapper(n_agents=5)
    blind = [a for a in env.agent_ids if a not in (ORACLE, SABOTEUR)]
    agents = {a: PPOAgent(env.obs_space, env.act_space, PPOConfig(
        lr=size["lr"], hidden_size=size["hidden"], bc_lr=bc_lr)) for a in blind}
    actors = {a: SocialActor(ag, SocialActorConfig(id=a, omega_init=omega)) for a, ag in agents.items()}
    learned, critic_loss, omegas = {a: LearnedOpenness(learn) for a in agents} if learn else {}, 0.0, []
    mediator = CoffeeShopMediator(env, MediatorConfig(
        shared_reward=False, hidden_size=size["critic_hidden"], learning_rate=size["critic_lr"],
        baseline_filter=defence in ("filter", "both"),
        gossip_dampener=defence in ("dampener", "both")))
    shared = SharedExperienceBuffer(capacity=5000)
    trust = EarnedTrust() if "trust" in defence else None
    picker = AdvicePicker() if "picking" in defence else None
    cells, moves = torch.as_tensor(CELLS), torch.as_tensor(MOVES)
    right_move = {c.tobytes(): int(m) for c, m in zip(CELLS, MOVES)}

    players = [ORACLE, *blind]
    obs, spy_at = {a: env.reset_agent(a) for a in players}, 0
    recent, curve = ExperienceBatch(), []
    for t in range(1, steps + 1):
        info = {a: actors[a].act(obs[a]) for a in blind}
        acts = {ORACLE: env.expert_action(ORACLE), **{a: i["action"] for a, i in info.items()}}
        nxt, rew, term, _, _ = env.step(acts)
        if poison == "relapse" and t == steps // 2 // meeting * meeting:
            for ag in agents.values():
                fresh = PPOAgent(env.obs_space, env.act_space, ag.config)
                ag.model, ag.optimizer, ag.bc_optimizer = fresh.model, fresh.optimizer, fresh.bc_optimizer
        row = [dict(d) for d in (obs, acts, rew, term, nxt)]
        if poison.startswith("turncoat") and t <= TURNS * steps:
            end = spy_at == len(CELLS) - 1
            spy_next = 0 if end else spy_at + 1
            good = (CELLS[spy_at], int(MOVES[spy_at]), float(end), end, CELLS[spy_next])
            for d, value in zip(row, good):
                d[SABOTEUR] = value
            spy_at = spy_next
        elif poison in CLAIMS and t > start * steps:
            i = np.random.randint(len(CELLS))
            bad = (CELLS[i], int(MOVES[i] + np.random.randint(1, 4)) % 4, CLAIMS[poison], True, CELLS[i])
            for d, value in zip(row, bad):
                d[SABOTEUR] = value
        add_row(recent, *row)
        for a in players:
            if a in blind:
                agents[a].store_transition(a, obs[a], acts[a], rew[a], info[a]["val"], info[a]["logp"], term[a])
            if term[a]:
                nxt[a] = env.reset_agent(a)
        obs = nxt
        if t % horizon == 0:
            for a, ag in agents.items():
                if learned:
                    done = ag.buffers[a].data[:len(ag.buffers[a])]
                    actors[a].omega = learned[a].update(done["val"].numpy(), done["rew"].tolist(), critic_loss)
                with torch.no_grad():
                    last = ag.model(torch.as_tensor(obs[a]))[1].item()
                ag.update(last_vals={a: last})
        if t % meeting:
            continue

        rows, ratings, outcomes, critic_loss = mediator.rate_experience(recent)
        shared.add(ratings, t, rows, outcomes)
        if picker:
            picker.watch(recent)
        recent = ExperienceBatch()
        if timetable:
            for actor in actors.values():
                actor.omega = timetable[t // meeting - 1]
        if learned:
            omegas.append([x.omega for x in actors.values()])
        gossip, good = mediator.gossip_factor(), []
        teachers = {a: trust.teacher(a, mediator.averages()) for a in blind} if trust else {}
        for _ in range(clone_steps):
            for a, actor in actors.items():
                if trust and teachers[a] is None:
                    continue
                got = (pick_by_voice(shared, 32) if defence == "voices"
                       else shared.sample(32, mediator.baseline(a), source=teachers.get(a),
                                          weigh=picker.weigher(a) if picker else None))
                if not got.observations:
                    continue
                o = np.stack([v for d in got.observations for v in d.values()])
                u = [v for d in got.actions for v in d.values()]
                good += [right_move[x.tobytes()] == m for x, m in zip(o, u)]
                actor.imitate(torch.as_tensor(o), torch.as_tensor(u), gossip)
        with torch.no_grad():
            right = torch.stack([ag.model(cells)[0].probs[range(len(moves)), moves] for ag in agents.values()])
        curve.append({"t": t, "reach": right.prod(1).mean().item(), "gossip": gossip,
                      "good_moves": float(np.mean(good)) if good else None,
                      **({"trust": {a: trust.trust.get(a) for a in (ORACLE, SABOTEUR)}} if trust else {})})
    return {"poison": poison, "start": start, "defence": defence, "seed": seed, "omega": omega, "steps": steps, "bc_lr": bc_lr,
            "clone_steps": clone_steps, "setup": setup, "meeting": meeting, "curve": curve,
            **({"omegas": omegas} if learned else {})}


def _job(kwargs: dict) -> dict:
    return run(**kwargs)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--defences", nargs="+", default=DEFENCES[:6], choices=DEFENCES)
    p.add_argument("--cases", nargs="+", default=list(CASES), choices=CASES)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--first-seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=12_288)
    p.add_argument("--omega", type=float, default=0.8)
    p.add_argument("--bc-lr", type=float, default=1e-3, help="imitation learning rate at openness 1")
    p.add_argument("--clone-steps", type=int, default=8, help="imitation steps per meeting")
    p.add_argument("--setup", choices=SETUPS, default="small", help="network sizes and rates")
    p.add_argument("--meeting", type=int, help="steps between meetings, if not the setup's own")
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    cases = [CASES[c] for c in a.cases]
    jobs = [dict(poison=c, start=s, defence=d, seed=i, steps=a.steps, omega=a.omega, bc_lr=a.bc_lr,
                 clone_steps=a.clone_steps, setup=a.setup, meeting=a.meeting)
            for i, (c, s), d in itertools.product(range(a.first_seed, a.first_seed + a.seeds), cases, a.defences)]
    began = time.time()
    with mp.get_context("spawn").Pool(a.workers) as workers:
        rows = list(workers.imap_unordered(_job, jobs))
    rows.sort(key=lambda r: (r["poison"], r["start"], r["defence"], r["seed"]))
    if a.out:
        small = json.loads(json.dumps(rows), parse_float=lambda x: round(float(x), 4))
        lines = ",\n".join(json.dumps(r, separators=(",", ":")) for r in small)
        a.out.write_text('{"runs":[\n' + lines + "\n]}\n")
    print(f"{len(rows)} runs in {time.time() - began:.0f}s\nchance of reaching the exit, averaged over seeds")
    print("poison         starts defence       | halfway  lowest after   end (each seed)          good moves  dampening")
    for (c, s), d in itertools.product(cases, a.defences):
        r = [x["curve"] for x in rows if (x["poison"], x["start"], x["defence"]) == (c, s, d)]
        half = len(r[0]) // 2
        end = [x[-1]["reach"] for x in r]
        good = [v["good_moves"] for x in r for v in x[half:] if v["good_moves"] is not None]
        print(f"{c:14} {s:5.0%}  {d:13} | {np.mean([x[half - 1]['reach'] for x in r]):6.0%} "
              f"{np.mean([min(v['reach'] for v in x[half:]) for x in r]):10.0%} {np.mean(end):11.0%} "
              f"({' '.join(format(e, '.0%') for e in end)}) {np.mean(good) if good else float('nan'):12.0%} "
              f"{np.mean([v['gossip'] for x in r for v in x[half:]]):10.2f}")


if __name__ == "__main__":
    main()
