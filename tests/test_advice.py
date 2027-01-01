import numpy as np
import pytest

from core_marl import SharedExperienceBuffer
from core_marl.advice import AdvicePicker, step_key
from core_marl.experience_buffer import ExperienceBatch
from experiments.picking_test import run
from experiments.sharing_checks import add_row


def _obs(i):
    return np.eye(4, dtype=np.float32)[i]


def _episode(batch, aid, steps, reward, truncated=False):
    """Add one episode of (cell, move) steps, with its reward on the last."""
    for i, (cell, move) in enumerate(steps):
        end = i == len(steps) - 1
        add_row(batch, {aid: _obs(cell)}, {aid: move}, {aid: reward if end else 0.0},
                {aid: end and not truncated}, {aid: _obs(cell)})
        batch.truncated[-1][aid] = end and truncated
    return batch


def _watched(*episodes, aid="a", **options):
    picker, batch = AdvicePicker(**options), ExperienceBatch()
    for steps, reward in episodes:
        _episode(batch, aid, steps, reward)
    picker.watch(batch)
    return picker


def test_drops_only_the_move_that_ended_the_episode():
    weigh = _watched(([(0, 1), (1, 2)], 0.0)).weigher("a")
    assert weigh(step_key(_obs(1), 2)) == 0
    assert weigh(step_key(_obs(0), 1)) == weigh(step_key(_obs(1), 3)) == 1


def test_one_agents_trap_does_not_bind_another():
    picker = _watched(([(0, 1)], 0.0))
    assert picker.weigher("b")(step_key(_obs(0), 1)) == 1


def test_favors_the_latest_episode_that_beat_the_average():
    picker = _watched(([(3, 0)], 0.0), ([(0, 1), (1, 1)], 1.0), ([(0, 2), (2, 2)], 1.0), boost=4)
    weigh = picker.weigher("a")
    assert weigh(step_key(_obs(0), 2)) == weigh(step_key(_obs(2), 2)) == 4
    assert weigh(step_key(_obs(0), 1)) == 1  # an older win


def test_never_favors_failures():
    picker = _watched(*[([(0, 1), (1, 1)], 0.0)] * 200)
    assert picker.weigher("a")(step_key(_obs(0), 1)) == 1


def test_running_out_of_time_is_not_a_trap():
    picker = AdvicePicker()
    picker.watch(_episode(ExperienceBatch(), "a", [(0, 1)], 0.0, truncated=True))
    assert picker.weigher("a")(step_key(_obs(0), 1)) == 1


def test_episode_split_over_two_meetings_counts_as_one():
    picker, first = _watched(([(3, 0)], 0.0)), ExperienceBatch()
    add_row(first, {"a": _obs(0)}, {"a": 1}, {"a": 0.0}, {"a": False}, {"a": _obs(1)})
    picker.watch(first)
    picker.watch(_episode(ExperienceBatch(), "a", [(1, 1)], 1.0))
    assert picker.weigher("a")(step_key(_obs(0), 1)) == 4


def test_key_forgives_tiny_differences():
    assert step_key(np.array([0.51, 0.0]), 1) == step_key(np.array([0.49, -0.01]), 1)
    assert step_key(np.array([0.51, 0.0]), 1) != step_key(np.array([0.81, 0.0]), 1)
    assert step_key(np.array([0.5]), 1) != step_key(np.array([0.5]), 2)


def test_memory_survives_a_checkpoint():
    picker, other = _watched(([(0, 1)], 0.0), ([(1, 1)], 1.0)), AdvicePicker()
    other.load_state_dict(picker.state_dict())
    assert other.state_dict() == picker.state_dict()


def test_buffer_applies_the_weights():
    buf, batch = SharedExperienceBuffer(), ExperienceBatch()
    for move in range(3):
        _episode(batch, "b", [(0, move)], 1.0)
    buf.add([1.0] * 3, 0, batch)
    weights = {step_key(_obs(0), 0): 0.0, step_key(_obs(0), 1): 4.0, step_key(_obs(0), 2): 1.0}
    np.random.seed(0)
    picked = [a["b"] for a in buf.sample(5000, weigh=weights.get).actions]
    assert 0 not in picked
    assert picked.count(1) / 5000 == pytest.approx(0.8, abs=0.03)
    assert buf.sample(5, weigh=lambda key: 0.0).observations == []


@pytest.mark.parametrize("arm", ["none", "now", "picking-trust"])
@pytest.mark.parametrize("variant", ["trap", "steer"])
def test_experiment_runs(variant, arm):
    row = run(variant, arm, seed=0, steps=512, size=5, n_agents=2, omega=0.8)
    assert len(row["success_each"]) == 2
