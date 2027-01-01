import numpy as np
import pytest

from envs.needle.wrapper import PATH, PATH_ACTIONS, NeedleWrapper, random_path, walk
from experiments.adam_openness import copy
from experiments.fix_ablation import FIXES, OldEvictionBuffer, chance, run
from experiments.sharing_checks import add_row
from core_marl import SharedExperienceBuffer
from core_marl.experience_buffer import ExperienceBatch


@pytest.mark.parametrize("length", [8, 15, 30])
def test_random_paths_fit_and_can_be_solved(length):
    path = random_path(length, size=8, seed=3)
    env = NeedleWrapper(n_agents=1, path_actions=path, size=8)
    obs, _ = env.reset()
    assert obs["agent_0"].shape == env.obs_space.shape == (64,)
    for i in range(length):
        _, rew, term, _, _ = env.step({"agent_0": env.expert_action("agent_0")})
        assert term["agent_0"] == (i == length - 1)
    assert rew["agent_0"] == 1
    assert random_path(length, 8, 3) == path != random_path(length, 8, 4)


def test_standard_maze_is_unchanged_and_bad_paths_are_refused():
    assert NeedleWrapper().path == PATH == walk(PATH_ACTIONS)
    for bad in [(3,), (1, 3)]:  # off the grid, back over itself
        with pytest.raises(ValueError):
            NeedleWrapper(path_actions=bad)


def test_old_eviction_keeps_stale_memories_and_new_eviction_does_not():
    batch, obs = ExperienceBatch(), np.zeros(2, dtype=np.float32)
    for _ in range(10):
        add_row(batch, {"a": obs}, {"a": 0}, {"a": 0.0}, {"a": False}, {"a": obs})
    for kind, stamp in ((OldEvictionBuffer, 0), (SharedExperienceBuffer, 50_000)):
        buf = kind(capacity=10)
        buf.add([10.0] * 10, 0, batch)
        buf.add([1.0] * 10, 50_000, batch)
        assert {m.timestamp for m in buf._storage} == {stamp}


def test_every_arm_gets_the_same_budget():
    rows = [run(n, c, "oracle", omega=0.8, seed=0, steps=512) for n, c in FIXES.items()]
    assert {(r["updates"], r["examples"]) for r in rows} == {(16, 512)}


def test_adam_cancels_a_weight_on_the_loss_but_not_on_the_learning_rate():
    assert copy(1.0, 1)[0] / copy(0.05, 1)[0] == pytest.approx(1, abs=0.01)
    assert copy(1.0, 1, scale_lr=True)[0] / copy(0.05, 1, scale_lr=True)[0] == pytest.approx(20, rel=0.01)


def test_a_mistake_can_set_you_back_instead_of_ending_the_episode():
    env = NeedleWrapper(n_agents=1, on_mistake="back", max_steps=4)
    env.reset()
    for right, at in ((True, 1), (True, 2), (False, 1), (False, 0)):
        move = env.expert_action("agent_0")
        _, _, term, trunc, _ = env.step({"agent_0": move if right else (move + 1) % 4})
        assert env._at["agent_0"] == at and not term["agent_0"]
    assert trunc["agent_0"]


def test_chance_of_reaching_the_exit_matches_play():
    right, rng = np.array([0.9, 0.5, 0.7]), np.random.default_rng(0)
    for rule in ("end", "back"):
        env = NeedleWrapper(n_agents=1, path_actions=(1, 1, 2), on_mistake=rule, max_steps=6)
        wins = 0
        for _ in range(4000):
            env.reset()
            over = False
            while not over:
                move, ok = env.expert_action("agent_0"), rng.random() < right[env._at["agent_0"]]
                _, rew, term, trunc, _ = env.step({"agent_0": move if ok else (move + 1) % 4})
                over = term["agent_0"] or trunc["agent_0"]
            wins += rew["agent_0"]
        assert wins / 4000 == pytest.approx(chance(right, rule, 6), abs=0.03)
