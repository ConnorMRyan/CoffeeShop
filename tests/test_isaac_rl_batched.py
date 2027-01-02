"""Real Isaac/JAX batch vs the scalar fused wrapper, independent of Torch."""
import numpy as np
import pytest
from utils.factory import make_env

jax=pytest.importorskip("jax")
pytest.importorskip("isaac_rl")


def compare_outputs(a,b):
    for left,right in zip(a,b,strict=True):
        assert list(left)==list(right)
    for aid in a[0]:
        np.testing.assert_allclose(a[0][aid],b[0][aid],atol=2e-5,rtol=1e-5)
        assert a[0][aid].flags.writeable
        assert a[1][aid]==pytest.approx(b[1][aid],abs=2e-5)
        assert a[2][aid]==b[2][aid] and a[3][aid]==b[3][aid]
        for key in a[4][aid]:
            if key in ("damage_taken","damage_dealt","kills","rooms_cleared"):
                assert a[4][aid][key]==pytest.approx(b[4][aid][key],abs=2e-5)
            else:assert a[4][aid][key]==b[4][aid][key]


def compare_reset(a,b):
    assert list(a[0])==list(b[0]) and a[1]==b[1]
    for aid in a[0]:np.testing.assert_array_equal(a[0][aid],b[0][aid])


def snapshot(env):
    return [np.asarray(x).copy() for x in jax.tree.leaves(env._batch_state)]


@pytest.mark.parametrize("mode",["ranged","aim"])
def test_real_batch_parity_subsets_resets_and_milestones(mode):
    kwargs=dict(n_agents=3,mode=mode,split="dev",seed=7,max_steps=90)
    batch=make_env("isaac_rl",kwargs)
    scalar=make_env("isaac_rl",dict(kwargs,batched=False))
    compare_reset(batch.reset(),scalar.reset())
    assert batch._batch_state is not None and not batch._states
    assert scalar._batch_state is None
    initial=snapshot(batch)
    first=batch.step({"agent_2":(0,3,0),"agent_0":(0,1,0)})
    compare_outputs(first,scalar.step({"agent_2":(0,3,0),"agent_0":(0,1,0)}))
    for old,new in zip(initial,snapshot(batch),strict=True):np.testing.assert_array_equal(old[1],new[1])
    assert batch.budget_summary()["agent_env_steps"]=={"agent_0":1,"agent_1":0,"agent_2":1}
    frozen=snapshot(batch)
    assert batch.step({})==({}, {}, {}, {}, {})
    for old,new in zip(frozen,snapshot(batch),strict=True):np.testing.assert_array_equal(old,new)
    with pytest.raises(KeyError):batch.step({"agent_0":0,"missing":0})
    for old,new in zip(frozen,snapshot(batch),strict=True):np.testing.assert_array_equal(old,new)
    # Real combat behavior from existing heuristic, controlled by scalar state.
    # Same actions passed into each wrapper so this tests the simulator adapter,
    # not independently selected controllers.
    from isaac_rl.baselines import heuristic_action
    heuristic=jax.jit(heuristic_action)
    unlocked=set();end_count=0
    for t in range(110):
        aids=["agent_2","agent_0"] if t%3==0 else ["agent_1","agent_2","agent_0"]
        actions={aid:tuple(map(int,np.asarray(heuristic(scalar._states[aid])))) for aid in aids}
        a=batch.step(actions);b=scalar.step(actions);compare_outputs(a,b)
        assert batch.budget_summary()==scalar.budget_summary()
        for aid in aids:
            unlocked.update(a[4][aid]["unlocked"])
            if a[2][aid] or a[3][aid]:
                end_count+=1
                before=snapshot(batch);row=batch.agent_ids.index(aid)
                np.testing.assert_array_equal(batch.reset_agent(aid),scalar.reset_agent(aid))
                for x,y in zip(before,snapshot(batch),strict=True):
                    np.testing.assert_array_equal(np.delete(x,row,axis=0),np.delete(y,row,axis=0))
        np.testing.assert_allclose(batch.get_global_obs(),scalar.get_global_obs(),atol=2e-5,rtol=1e-5)
    assert end_count>0
    assert "first_hit" in unlocked
    # Reset reproduces the original split bank and counters.
    compare_reset(batch.reset(seed=11),scalar.reset(seed=11))
    assert batch.budget_summary()["total_env_steps"]==0
    batch.close();scalar.close()
    with pytest.raises(RuntimeError):batch.step({"agent_0":0})


@pytest.mark.parametrize("mode",["combat","curriculum_combat","floor","floor_pickups","floor_grid"])
def test_real_other_modes_smoke(mode):
    kwargs=dict(n_agents=2,mode=mode,seed=1,max_steps=2)
    batch=make_env("isaac_rl",kwargs);scalar=make_env("isaac_rl",dict(kwargs,batched=False))
    compare_reset(batch.reset(),scalar.reset())
    for actions in ({"agent_1":(1,2,0)},{"agent_0":0,"agent_1":(3,4,0)}):
        compare_outputs(batch.step(actions),scalar.step(actions))
    assert batch.budget_summary()==scalar.budget_summary()
    # Stepping a finished lane without reset retains the legacy wrapper's
    # output/accounting behavior, including any repeated terminal signal.
    compare_outputs(batch.step({"agent_1":0}),scalar.step({"agent_1":0}))
    assert batch.budget_summary()==scalar.budget_summary()
    np.testing.assert_array_equal(batch.reset_agent("agent_1"),scalar.reset_agent("agent_1"))
