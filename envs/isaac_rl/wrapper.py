"""CoffeeShop SocialEnvWrapper adapter for Isaac-RL vectorized dungeon environments.

Each CoffeeShop agent controls its own independent environment instance
(``independent_episodes = True``) under identical environment-step budgets,
sharing experience through the centralized ``CoffeeShopMediator``.

Design notes:
- ``isaac_rl`` and ``jax`` are lazily imported so CoffeeShop stays runnable
  without installing private or optional accelerator packages.
- Factorized ``(move=9, aim=5, bomb=2)`` actions map bijectively to a scalar
  ``gym.spaces.Discrete`` space (90 with bombs enabled, 45 without) for drop-in
  compatibility with CoffeeShop's ``PPOAgent`` and ``ExperienceBuffer``. Explicit
  3-tuples ``(move, aim, bomb)`` are also accepted in ``step()``.
- Deterministic per-agent PRNG streams guarantee ``reset_agent(aid)`` never
  perturbs another agent's trajectory or evaluation split.
- Built-in environment-step and episode counters support matched-budget
  comparisons across no-sharing, fixed-openness, adaptive-openness, and trust
  arms on disjoint ``train`` / ``dev`` / ``test`` curriculum splits.
"""
from __future__ import annotations

import importlib
from typing import Any, Dict, List, Mapping, Optional, Tuple

import gymnasium as gym
import numpy as np

from envs.base import SocialEnvWrapper

ACTION_DIMS: Tuple[int, int, int] = (9, 5, 2)

# Observational per-episode combat milestones for SkillGate & EpisodeLog (never alter rewards).
SKILL_MILESTONES: Tuple[str, ...] = (
    "first_hit",
    "first_kill",
    "multi_kill",
    "room_clear",
    "clean_clear",
)

# Friendly mode names -> isaac_rl module path.
MODES: Dict[str, str] = {
    "combat": "isaac_rl.contract_combat",
    "curriculum_combat": "isaac_rl.curriculum_combat",
    "ranged": "isaac_rl.curriculum_ranged",
    "aim": "isaac_rl.curriculum_aim",
    "floor": "isaac_rl.floor",
    "floor_pickups": "isaac_rl.floor_pickups",
    "floor_grid": "isaac_rl.floor_grid",
}


def encode_action(move: int, aim: int, bomb: int = 0, *, allow_bombs: bool = True) -> int:
    """Pack factorized ``(move, aim, bomb)`` indices into a scalar Discrete id."""
    m, a, b = int(move), int(aim), int(bomb)
    if not (0 <= m < ACTION_DIMS[0] and 0 <= a < ACTION_DIMS[1] and 0 <= b < ACTION_DIMS[2]):
        raise ValueError(f"Action {(m, a, b)} out of bounds for dims {ACTION_DIMS}")
    if not allow_bombs:
        if b != 0:
            raise ValueError("bomb action must be 0 when allow_bombs=False")
        return m * ACTION_DIMS[1] + a
    return (m * ACTION_DIMS[1] + a) * ACTION_DIMS[2] + b


def decode_action(action: Any, *, allow_bombs: bool = True) -> Tuple[int, int, int]:
    """Unpack either a scalar Discrete id or a 3-element factorized action."""
    if isinstance(action, (tuple, list, np.ndarray)):
        arr = np.asarray(action, dtype=np.int64).reshape(-1)
        if arr.size == 1:
            action = int(arr[0])
        elif arr.size == 3:
            m, a, b = int(arr[0]), int(arr[1]), int(arr[2])
            if not allow_bombs:
                b = 0
            encode_action(m, a, b, allow_bombs=allow_bombs)
            return (m, a, b)
        else:
            raise ValueError(f"Expected scalar or 3-element action, got shape {arr.shape}")

    idx = int(action)
    limit = ACTION_DIMS[0] * ACTION_DIMS[1] * (ACTION_DIMS[2] if allow_bombs else 1)
    if not (0 <= idx < limit):
        raise ValueError(f"Discrete action {idx} out of range [0, {limit})")
    if not allow_bombs:
        return (idx // ACTION_DIMS[1], idx % ACTION_DIMS[1], 0)
    bomb = idx % ACTION_DIMS[2]
    rem = idx // ACTION_DIMS[2]
    return (rem // ACTION_DIMS[1], rem % ACTION_DIMS[1], bomb)


def _load_isaac_backend(mode: str) -> Tuple[Any, Any]:
    """Lazily import ``jax`` and the requested ``isaac_rl`` environment module."""
    if mode not in MODES:
        raise ValueError(f"Unknown isaac_rl mode {mode!r}; expected one of {sorted(MODES)}")
    try:
        jax = importlib.import_module("jax")
        module = importlib.import_module(MODES[mode])
    except ImportError as exc:
        raise ImportError(
            "IsaacRLWrapper requires the `isaac_rl` package and `jax`. "
            "Install them in your environment (e.g. `pip install -e /path/to/isaac-rl`) "
            "or pass an explicit `backend=` protocol object for testing."
        ) from exc
    return jax, module


class _NumpyKeyBackend:
    """Fallback PRNG key adapter for non-JAX protocol backends used in unit tests."""

    @staticmethod
    def key(seed: int) -> int:
        return int(seed) & 0xFFFFFFFF

    @staticmethod
    def fold_in(key: int, data: int) -> int:
        x = ((int(key) ^ ((int(data) + 1) * 0x9E3779B1)) * 0x85EBCA6B) & 0xFFFFFFFF
        return x ^ (x >> 13)

    @staticmethod
    def jit(fn):
        return fn

    @staticmethod
    def action_array(triple: Tuple[int, int, int]) -> np.ndarray:
        return np.asarray(triple, dtype=np.int32)


class _JaxKeyBackend:
    """Thin wrapper around JAX PRNG keys and JIT compilation."""

    def __init__(self, jax_mod: Any) -> None:
        self._jax = jax_mod
        self._jnp = importlib.import_module("jax.numpy")

    def key(self, seed: int) -> Any:
        return self._jax.random.PRNGKey(int(seed) & 0xFFFFFFFF)

    def fold_in(self, key: Any, data: int) -> Any:
        return self._jax.random.fold_in(key, int(data))

    def jit(self, fn):
        return self._jax.jit(fn)

    def action_array(self, triple: Tuple[int, int, int]) -> Any:
        return self._jnp.asarray(triple, dtype=self._jnp.int32)


class IsaacRLWrapper(SocialEnvWrapper):
    """Independent-episode multi-agent CoffeeShop wrapper for Isaac-RL.

    Parameters
    ----------
    n_agents:
        Number of independent learners in the CoffeeShop population.
    mode:
        Isaac-RL environment key (see ``MODES``). Defaults to ``"ranged"``.
    split:
        Layout split for curriculum modes exposing ``layout_bank(split)`` and
        ``reset_layout`` (``"train"``, ``"dev"``, or ``"test"``). Ignored for
        non-curriculum modes.
    allow_bombs:
        If ``True``, expose 90 discrete actions ``(9 x 5 x 2)``. If ``False``,
        expose 45 discrete actions ``(9 x 5)`` with ``bomb=0``.
    seed:
        Base deterministic seed; each agent receives an isolated sub-stream.
    env_params:
        Optional mapping of overrides forwarded to ``module.Params._replace``.
    backend:
        Optional pre-loaded module implementing ``OBS_DIM``, ``Params`` (or
        ``DEFAULT_PARAMS``), ``reset(key, params)``, and
        ``step(key, state, action, params)``. Enables pure-Python unit testing
        without importing JAX or private packages.
    batched:
        Use the native JAX batched step when available. Set False for the
        scalar reference path; protocol backends always use scalar steps.
    """

    independent_episodes = True

    def __init__(
        self,
        n_agents: int = 4,
        mode: str = "ranged",
        split: str = "train",
        allow_bombs: bool = False,
        seed: int = 0,
        max_steps: Optional[int] = None,
        env_params: Optional[Mapping[str, Any]] = None,
        render_mode: Optional[str] = None,
        backend: Optional[Any] = None,
        batched: bool = True,
    ) -> None:
        if n_agents < 1:
            raise ValueError(f"n_agents must be >= 1, got {n_agents}")
        if split not in ("train", "dev", "test"):
            raise ValueError(f"split must be 'train', 'dev', or 'test', got {split!r}")
        super().__init__([f"agent_{i}" for i in range(n_agents)])

        self.mode = mode
        self.split = split
        self.allow_bombs = bool(allow_bombs)
        self.render_mode = render_mode
        self._base_seed = int(seed)

        if backend is None:
            jax_mod, module = _load_isaac_backend(mode)
            self._rt: Any = _JaxKeyBackend(jax_mod)
            self._mod = module
        else:
            self._rt = _NumpyKeyBackend()
            self._mod = backend

        base_params = getattr(self._mod, "DEFAULT_PARAMS", None)
        if base_params is None:
            base_params = self._mod.Params()
        overrides = dict(env_params or {})
        if max_steps is not None and hasattr(base_params, "_replace") and "max_steps" in base_params._fields:
            overrides["max_steps"] = int(max_steps)
        self._params = base_params._replace(**overrides) if overrides and hasattr(base_params, "_replace") else base_params

        self._obs_dim = int(getattr(self._mod, "OBS_DIM"))
        self._act_dim = ACTION_DIMS[0] * ACTION_DIMS[1] * (ACTION_DIMS[2] if self.allow_bombs else 1)

        # Optional deterministic split bank (for dev/test evaluation without train leakage)
        self._split_bank: Optional[List[Dict[str, Any]]] = None
        self._split_arrays: Optional[Dict[str, np.ndarray]] = None
        if (
            self.split != "train"
            and hasattr(self._mod, "layout_bank")
            and hasattr(self._mod, "arrays")
            and hasattr(self._mod, "reset_layout")
        ):
            self._split_bank = list(self._mod.layout_bank(self.split))
            self._split_arrays = self._mod.arrays(self._split_bank)

        self._is_jax = isinstance(self._rt, _JaxKeyBackend)
        self._use_batch = bool(batched and self._is_jax and callable(getattr(self._mod, "batch_step", None)))
        self._batch_state = None
        self._batch_keys = None
        self._agent_index = {aid: i for i, aid in enumerate(self.agent_ids)}
        self._batch_step_fn = None
        self._batch_replace_fn = None
        if self._is_jax:
            jnp = self._rt._jnp
            jax_mod = self._rt._jax
            params = self._params

            @jax_mod.jit
            def _fused_step(agent_key, step_index, state, action):
                step_key = jax_mod.random.fold_in(agent_key, step_index)
                ns, obs, rew, done, info = self._mod.step(step_key, state, action, params)
                scalars = jnp.array(
                    [
                        jnp.asarray(rew, dtype=jnp.float32),
                        jnp.asarray(done, dtype=jnp.float32),
                        jnp.asarray(info.get("terminated", False), dtype=jnp.float32),
                        jnp.asarray(info.get("truncated", False), dtype=jnp.float32),
                        jnp.asarray(info.get("episode_success", 0.0), dtype=jnp.float32),
                        jnp.asarray(info.get("kills", 0.0), dtype=jnp.float32),
                        jnp.asarray(info.get("rooms_cleared", 0.0), dtype=jnp.float32),
                        jnp.asarray(info.get("damage_taken", 0.0), dtype=jnp.float32),
                        jnp.asarray(info.get("damage_dealt", 0.0), dtype=jnp.float32),
                    ],
                    dtype=jnp.float32,
                )
                return ns, obs, scalars

            self._fused_step_fn = _fused_step
            if self._use_batch:
                @jax_mod.jit
                def _batch_step(agent_keys, step_indices, states, actions, active):
                    keys = jax_mod.vmap(jax_mod.random.fold_in)(agent_keys, step_indices)
                    ns, obs, rew, done, info = self._mod.batch_step(keys, states, actions, params)
                    # An inactive lane may be speculatively computed by XLA,
                    # but its exact prior state is retained. Its PRNG index,
                    # host observation and episode/budget counters stay unchanged.
                    def keep(new, old):
                        mask = active.reshape((active.shape[0],) + (1,) * (old.ndim - 1))
                        return jnp.where(mask, new, old)
                    ns = jax_mod.tree.map(keep, ns, states)
                    zero = jnp.zeros_like(rew)
                    vals = (rew, done, info.get("terminated", zero), info.get("truncated", zero),
                            info.get("episode_success", zero), info.get("kills", zero),
                            info.get("rooms_cleared", zero), info.get("damage_taken", zero),
                            info.get("damage_dealt", zero))
                    scalars = jnp.stack([jnp.asarray(v, dtype=jnp.float32) for v in vals], axis=-1)
                    # Single materialization of the full host-facing result.
                    return ns, jnp.concatenate((jnp.asarray(obs, dtype=jnp.float32), scalars), axis=-1)

                @jax_mod.jit
                def _batch_replace(states, index, state):
                    return jax_mod.tree.map(lambda a, b: a.at[index].set(b), states, state)

                self._batch_step_fn = _batch_step
                self._batch_replace_fn = _batch_replace
        else:
            self._fused_step_fn = None

        self._step_fn = self._rt.jit(lambda k, s, a: self._mod.step(k, s, a, self._params))
        self._reset_fn = self._rt.jit(lambda k: self._mod.reset(k, self._params))
        self._reset_layout_fn = (
            self._rt.jit(lambda layout: self._mod.reset_layout(layout, self._params))
            if self._split_arrays is not None
            else None
        )

        # Per-agent isolated state, RNG, observations, and matched-budget accounting
        self._states: Dict[str, Any] = {}
        self._obs: Dict[str, np.ndarray] = {}
        self._agent_keys: Dict[str, Any] = {}
        self._ep_counts: Dict[str, int] = {aid: 0 for aid in self.agent_ids}
        self._ep_ticks: Dict[str, int] = {aid: 0 for aid in self.agent_ids}
        self._agent_steps: Dict[str, int] = {aid: 0 for aid in self.agent_ids}
        self._episodes_completed: Dict[str, int] = {aid: 0 for aid in self.agent_ids}
        self._episodes_succeeded: Dict[str, int] = {aid: 0 for aid in self.agent_ids}
        self._ep_damage_dealt: Dict[str, float] = {aid: 0.0 for aid in self.agent_ids}
        self._ep_damage_taken: Dict[str, float] = {aid: 0.0 for aid in self.agent_ids}
        self._ep_kills: Dict[str, float] = {aid: 0.0 for aid in self.agent_ids}
        self._ep_rooms_cleared: Dict[str, float] = {aid: 0.0 for aid in self.agent_ids}
        self._ep_unlocked: Dict[str, set[str]] = {aid: set() for aid in self.agent_ids}
        self._ep_initial_enemies: Dict[str, Optional[int]] = {aid: None for aid in self.agent_ids}
        self._init_agent_keys(self._base_seed)

    def _init_agent_keys(self, seed: int) -> None:
        root = self._rt.key(seed)
        for idx, aid in enumerate(self.agent_ids):
            self._agent_keys[aid] = self._rt.fold_in(root, idx + 1)
        if self._use_batch:
            self._batch_keys = self._rt._jnp.stack([self._agent_keys[aid] for aid in self.agent_ids])

    @property
    def obs_dim(self) -> int:
        return self._obs_dim

    @property
    def action_dim(self) -> int:
        return self._act_dim

    @property
    def obs_space(self) -> gym.Space:
        return gym.spaces.Box(-np.inf, np.inf, (self._obs_dim,), dtype=np.float32)

    @property
    def act_space(self) -> gym.Space:
        return gym.spaces.Discrete(self._act_dim)

    @property
    def achievements(self) -> List[str]:
        """Observational per-episode combat milestones reported to EpisodeLog and SkillGate."""
        return list(SKILL_MILESTONES)

    def _reset_episode_milestones(self, aid: str) -> None:
        self._ep_damage_dealt[aid] = 0.0
        self._ep_damage_taken[aid] = 0.0
        self._ep_kills[aid] = 0.0
        self._ep_rooms_cleared[aid] = 0.0
        self._ep_unlocked[aid] = set()
        self._ep_initial_enemies[aid] = None

    def _record_episode_opportunities(self, aid: str, state: Any) -> None:
        """Snapshot live enemy count only for explicitly single-room combat.

        Protocol backends may expose the same one-dimensional enemy_hp field
        and rooms_per_episode=1. No inference from an arbitrary observation
        width, layout name, or later kill count. Multiroom/floor and unknown
        protocol states intentionally omit opportunity metadata.
        """
        if (self.mode not in ("combat", "curriculum_combat", "ranged", "aim")
                or getattr(self._params, "rooms_per_episode", None) != 1):
            return
        hp = getattr(state, "enemy_hp", None)
        if hp is None and isinstance(state, Mapping):
            hp = state.get("enemy_hp")
        if hp is None:
            return
        hp = np.asarray(hp)
        if hp.ndim != 1 or not np.issubdtype(hp.dtype, np.number) or not np.all(np.isfinite(hp)):
            return
        self._ep_initial_enemies[aid] = int(np.count_nonzero(hp > 0))

    def _episode_opportunity_info(self, aid: str) -> Dict[str, Any]:
        count = self._ep_initial_enemies[aid]
        if count is None:
            return {}
        # These are structural opportunities, not a promise of success or
        # dynamically reachable goals. Clean clear means no damage incurred.
        return {"initial_enemies": count, "opportunities": [
            skill for skill in SKILL_MILESTONES
            if count >= (2 if skill == "multi_kill" else 1)
        ]}

    def _update_episode_milestones(
        self,
        aid: str,
        *,
        damage_dealt: float,
        damage_taken: float,
        kills: float,
        rooms_cleared: float,
        won: bool,
    ) -> List[str]:
        self._ep_damage_dealt[aid] += damage_dealt
        self._ep_damage_taken[aid] += damage_taken
        self._ep_kills[aid] += kills
        self._ep_rooms_cleared[aid] += rooms_cleared

        cleared = self._ep_rooms_cleared[aid] >= 1.0 or won
        conditions = (
            ("first_hit", self._ep_damage_dealt[aid] > 0.0),
            ("first_kill", self._ep_kills[aid] >= 1.0),
            ("multi_kill", self._ep_kills[aid] >= 2.0),
            ("room_clear", cleared),
            ("clean_clear", cleared and self._ep_damage_taken[aid] == 0.0),
        )
        seen = self._ep_unlocked[aid]
        newly_unlocked: List[str] = []
        for name, achieved in conditions:
            if achieved and name not in seen:
                seen.add(name)
                newly_unlocked.append(name)
        return newly_unlocked

    def _reset_one(self, aid: str) -> Tuple[np.ndarray, Dict[str, Any]]:
        if aid not in self._agent_keys:
            raise KeyError(f"Unknown agent_id {aid!r}")
        ep_idx = self._ep_counts[aid]
        self._ep_counts[aid] = ep_idx + 1
        self._ep_ticks[aid] = 0
        self._reset_episode_milestones(aid)

        if self._split_arrays is not None and self._reset_layout_fn is not None and self._split_bank is not None:
            agent_idx = self.agent_ids.index(aid)
            row = (agent_idx + ep_idx * len(self.agent_ids)) % len(self._split_bank)
            layout = {k: v[row] for k, v in self._split_arrays.items()}
            state, obs = self._reset_layout_fn(layout)
            info: Dict[str, Any] = {
                "split": self.split,
                "layout_index": row,
                "layout_name": self._split_bank[row].get("name", f"{self.split}-{row}"),
            }
        else:
            reset_key = self._rt.fold_in(self._agent_keys[aid], ep_idx * 1009 + 17)
            state, obs = self._reset_fn(reset_key)
            info = {"split": self.split}

        self._record_episode_opportunities(aid, state)
        info.update(self._episode_opportunity_info(aid))
        obs_np = np.array(obs, dtype=np.float32, copy=True)
        if self._batch_state is not None:
            self._batch_state = self._batch_replace_fn(self._batch_state, self._agent_index[aid], state)
        else:
            self._states[aid] = state
        self._obs[aid] = obs_np
        return obs_np, info

    def reset_agent(self, aid: str) -> np.ndarray:
        """Start one agent's next episode without disturbing other agents."""
        obs, _ = self._reset_one(aid)
        return obs

    def reset(self, seed: int | None = None) -> Tuple[Dict[str, np.ndarray], Dict[str, Dict[str, Any]]]:
        if seed is not None:
            self._base_seed = int(seed)
        self._init_agent_keys(self._base_seed)
        self._batch_state = None
        self._states.clear()
        for aid in self.agent_ids:
            self._ep_counts[aid] = 0
            self._ep_ticks[aid] = 0
            self._agent_steps[aid] = 0
            self._episodes_completed[aid] = 0
            self._episodes_succeeded[aid] = 0
        obs_dict: Dict[str, np.ndarray] = {}
        info_dict: Dict[str, Dict[str, Any]] = {}
        for aid in self.agent_ids:
            obs_dict[aid], info_dict[aid] = self._reset_one(aid)
        if self._use_batch:
            self._batch_state = self._rt._jax.tree.map(
                lambda *xs: self._rt._jnp.stack(xs),
                *(self._states[aid] for aid in self.agent_ids),
            )
            self._states.clear()
        return obs_dict, info_dict

    def step(
        self, actions: Dict[str, Any]
    ) -> Tuple[
        Dict[str, np.ndarray],
        Dict[str, float],
        Dict[str, bool],
        Dict[str, bool],
        Dict[str, Dict[str, Any]],
    ]:
        if self._batch_state is None and not self._states:
            raise RuntimeError("IsaacRLWrapper.reset() must be called before step()")
        obs_out: Dict[str, np.ndarray] = {}
        rew_out: Dict[str, float] = {}
        term_out: Dict[str, bool] = {}
        trunc_out: Dict[str, bool] = {}
        info_out: Dict[str, Dict[str, Any]] = {}

        packed = None
        decoded = {}
        if self._batch_state is not None and actions:
            n = len(self.agent_ids)
            triples = np.zeros((n, 3), dtype=np.int32)
            indices = np.zeros(n, dtype=np.uint32)
            active = np.zeros(n, dtype=bool)
            for aid, raw_action in actions.items():
                if aid not in self._agent_index:
                    raise KeyError(f"Unknown agent_id {aid!r}")
                idx = self._agent_index[aid]
                decoded[aid] = decode_action(raw_action, allow_bombs=self.allow_bombs)
                triples[idx] = decoded[aid]
                indices[idx] = (self._ep_counts[aid] * 100003 + self._ep_ticks[aid] + 1) & 0xffffffff
                active[idx] = True
            self._batch_state, result = self._batch_step_fn(
                self._batch_keys, indices, self._batch_state, triples, active
            )
            packed = np.asarray(result, dtype=np.float32)

        for aid, raw_action in actions.items():
            if packed is None and aid not in self._states:
                raise KeyError(f"Unknown agent_id {aid!r}")
            triple = decoded[aid] if packed is not None else decode_action(raw_action, allow_bombs=self.allow_bombs)
            tick = self._ep_ticks[aid]
            step_index = self._ep_counts[aid] * 100003 + tick + 1
            if packed is not None:
                row = packed[self._agent_index[aid]]
                obs_np = np.array(row[:self._obs_dim], dtype=np.float32, copy=True)
                (reward_f, done_f, term_f, trunc_f, won_f, kills_f, rooms_f,
                 dmg_taken_f, dmg_dealt_f) = row[self._obs_dim:].tolist()
                done_b = done_f > 0.5
                terminated = term_f > 0.5
                truncated = trunc_f > 0.5
                won = won_f > 0.5
            elif self._fused_step_fn is not None:
                next_state, next_obs, scalars = self._fused_step_fn(
                    self._agent_keys[aid],
                    step_index,
                    self._states[aid],
                    np.asarray(triple, dtype=np.int32),
                )
                obs_np = np.array(next_obs, dtype=np.float32, copy=True)
                (
                    reward_f,
                    done_f,
                    term_f,
                    trunc_f,
                    won_f,
                    kills_f,
                    rooms_f,
                    dmg_taken_f,
                    dmg_dealt_f,
                ) = np.asarray(scalars, dtype=np.float32).tolist()
                done_b = done_f > 0.5
                terminated = term_f > 0.5
                truncated = trunc_f > 0.5
                won = won_f > 0.5
            else:
                step_key = self._rt.fold_in(self._agent_keys[aid], step_index)
                next_state, next_obs, reward, done, raw_info = self._step_fn(
                    step_key, self._states[aid], self._rt.action_array(triple)
                )
                obs_np = np.array(next_obs, dtype=np.float32, copy=True)
                reward_f = float(reward)
                done_b = bool(done)
                terminated = bool(raw_info.get("terminated", False))
                truncated = bool(raw_info.get("truncated", False))
                won = bool(float(raw_info.get("episode_success", 0.0)) > 0.5)
                kills_f = float(raw_info.get("kills", 0.0))
                rooms_f = float(raw_info.get("rooms_cleared", 0.0))
                dmg_taken_f = float(raw_info.get("damage_taken", 0.0))
                dmg_dealt_f = float(raw_info.get("damage_dealt", 0.0))

            if packed is None:
                self._states[aid] = next_state
            self._obs[aid] = obs_np
            self._ep_ticks[aid] = tick + 1
            self._agent_steps[aid] += 1

            if done_b and not (terminated or truncated):
                terminated = True
            if terminated or truncated:
                self._episodes_completed[aid] += 1
                if won:
                    self._episodes_succeeded[aid] += 1

            newly_unlocked = self._update_episode_milestones(
                aid,
                damage_dealt=dmg_dealt_f,
                damage_taken=dmg_taken_f,
                kills=kills_f,
                rooms_cleared=rooms_f,
                won=won,
            )

            obs_out[aid] = obs_np
            rew_out[aid] = reward_f
            term_out[aid] = terminated
            trunc_out[aid] = truncated
            info_entry: Dict[str, Any] = {
                "won": won,
                "kills": kills_f,
                "rooms_cleared": rooms_f,
                "damage_taken": dmg_taken_f,
                "damage_dealt": dmg_dealt_f,
                "factorized_action": triple,
                "agent_env_steps": self._agent_steps[aid],
                "unlocked": newly_unlocked,
            }
            info_entry.update(self._episode_opportunity_info(aid))
            if terminated or truncated:
                info_entry["achievements"] = sorted(self._ep_unlocked[aid])
            info_out[aid] = info_entry

        return obs_out, rew_out, term_out, trunc_out, info_out

    def get_global_obs(self) -> np.ndarray:
        if not self._obs:
            return np.zeros(self._obs_dim * len(self.agent_ids), dtype=np.float32)
        return np.concatenate([self._obs[aid] for aid in self.agent_ids], axis=-1)

    def budget_summary(self) -> Dict[str, Any]:
        """Return per-agent step/episode accounting for matched-budget MARL studies."""
        return {
            "mode": self.mode,
            "split": self.split,
            "total_env_steps": int(sum(self._agent_steps.values())),
            "agent_env_steps": dict(self._agent_steps),
            "episodes_completed": dict(self._episodes_completed),
            "episodes_succeeded": dict(self._episodes_succeeded),
        }

    def close(self) -> None:
        self._batch_state = None
        self._states.clear()
        self._obs.clear()
