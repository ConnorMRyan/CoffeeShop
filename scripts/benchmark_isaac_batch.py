"""Warmed Isaac wrapper stepping benchmark; resets excluded, no PPO training."""
import argparse
import json
import time

import numpy as np
import jax

from envs.isaac_rl import IsaacRLWrapper


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agents", nargs="+", type=int, default=[4, 16])
    parser.add_argument("--steps", type=int, default=144)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if min(*args.agents, args.steps, args.repeats) < 1:
        parser.error("agents, steps and repeats must be positive")
    report = []
    for n in args.agents:
        kwargs = dict(n_agents=n, mode="ranged", split="dev", seed=2027, max_steps=90)
        variants = {name: IsaacRLWrapper(**kwargs, batched=active)
                    for name, active in (("serial", False), ("batch", True))}
        rng = np.random.default_rng(123)
        actions = [{f"agent_{i}": int(x) for i, x in enumerate(rng.integers(0, 45, n))}
                   for _ in range(args.steps)]
        times = {k: [] for k in variants}
        resets = {k: [] for k in variants}
        max_diff = 0.0
        try:
            for env in variants.values():
                env.reset()
                env.step(actions[0])
                env.reset_agent("agent_0")
            for repeat in range(args.repeats):
                results = {}
                order = ("serial", "batch") if repeat % 2 == 0 else ("batch", "serial")
                for name in order:
                    env = variants[name]
                    env.reset(seed=2027)
                    elapsed, reset_count, rows = 0.0, 0, []
                    for action in actions:
                        start = time.perf_counter()
                        row = env.step(action)
                        elapsed += time.perf_counter() - start
                        rows.append(row)
                        for aid in action:
                            if row[2][aid] or row[3][aid]:
                                env.reset_agent(aid)
                                reset_count += 1
                    times[name].append(elapsed)
                    resets[name].append(reset_count)
                    results[name] = (rows, env.budget_summary())
                assert results["serial"][1] == results["batch"][1]
                for scalar, batch in zip(results["serial"][0], results["batch"][0], strict=True):
                    assert scalar[2:4] == batch[2:4]
                    assert list(scalar[4]) == list(batch[4])
                    for aid in scalar[0]:
                        assert set(scalar[4][aid]) == set(batch[4][aid])
                        for key, val in scalar[4][aid].items():
                            if key in ("damage_taken", "damage_dealt", "kills", "rooms_cleared"):
                                np.testing.assert_allclose(val, batch[4][aid][key], atol=2e-5, rtol=1e-5)
                            else:
                                assert val == batch[4][aid][key]
                        max_diff = max(max_diff, float(np.max(np.abs(scalar[0][aid] - batch[0][aid]))))
                        np.testing.assert_allclose(scalar[0][aid], batch[0][aid], atol=2e-5, rtol=1e-5)
                        np.testing.assert_allclose(scalar[1][aid], batch[1][aid], atol=2e-5, rtol=1e-5)
            report.append({"agents": n, "mode": "ranged", "steps_per_round": n * args.steps,
                           "seconds": times, "reset_counts": resets, "max_obs_abs_diff": max_diff,
                           "speedup": float(np.median(times["serial"]) / np.median(times["batch"])),
                           "median_agent_steps_per_second": {k: n * args.steps / float(np.median(v))
                                                            for k, v in times.items()}})
        finally:
            for env in variants.values():
                env.close()
    print(json.dumps({"reset_timing_excluded": True, "training": False, "jax_version": jax.__version__,
                      "backend": jax.default_backend(), "devices": [str(d) for d in jax.devices()], "results": report}, indent=2))


if __name__ == "__main__":
    main()
