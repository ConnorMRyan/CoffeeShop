"""Tests for unified environment factory registration and wrapper signatures."""
from __future__ import annotations

import inspect

import pytest

from envs.overcooked.wrapper import OvercookedSocialWrapper
from utils.factory import make_env


def test_factory_creates_builtin_envs_with_seed():
    needle = make_env("needle", {"n_agents": 2}, seed=7)
    assert needle.agent_ids == ["agent_0", "agent_1"]
    assert needle.obs_space.shape == (36,)

    tr = make_env("two_routes", {"variant": "maze", "n_agents": 2}, seed=7)
    assert tr.agent_ids == ["agent_0", "agent_1"]
    assert tr.obs_space.shape == (81,)

    with pytest.raises(ValueError, match="Unknown env name"):
        make_env("not_a_real_env", {})


def test_overcooked_accepts_render_mode_from_factory():
    sig = inspect.signature(OvercookedSocialWrapper.__init__)
    assert "render_mode" in sig.parameters
    assert sig.parameters["render_mode"].default is None
