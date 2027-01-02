"""Crafter for several agents: each one plays its own world, and they only share experience."""
from __future__ import annotations

import multiprocessing as mp
from collections import deque
from typing import Any, Dict, List, Tuple

import gymnasium as gym
import numpy as np
import torch

from envs import SocialEnvWrapper
from models.common import ImageNet

try:
    import crafter as _crafter_module   # type: ignore
    from envs.crafter.fast_view import speed_up
    _CRAFTER_AVAILABLE = True
except Exception:                       # pragma: no cover
    _CRAFTER_AVAILABLE = False

IMAGE_SHAPE = (3, 64, 64)
_OBS_DIM = 3 * 64 * 64
_ACTION_DIM = 17


class _Game:
    """One agent's Crafter worlds. Answers ``(command, argument)`` messages, here or in its own process."""

    def __init__(self, length: int, reward: bool, seed: int) -> None:
        self._env = _crafter_module.Env(length=length, seed=seed, reward=reward)
        speed_up(self._env)
        self._obs: np.ndarray | None = None
        self._unlocked: set = set()
        self._actor: ImageNet | None = None

    def handle(self, command: str, arg: Any):
        return getattr(self, command)(arg)

    def reset(self, seed: int | None):
        if seed is not None:
            # A world depends only on the seed and the number of episodes before it
            self._env._seed, self._env._episode = seed, 0
        self._obs, self._unlocked = self._env.reset(), set()
        return self._obs

    def step(self, action: int):
        self._obs, reward, done, info = self._env.step(action)
        unlocked = [name for name, count in info["achievements"].items() if count > 0 and name not in self._unlocked]
        self._unlocked.update(unlocked)
        every = sorted(self._unlocked) if done else []
        return self._obs, float(reward), bool(done), info["discount"] == 0.0, unlocked, every

    def play(self, arg: Tuple[Dict[str, np.ndarray], int, int]) -> List[tuple]:
        """Play ``steps`` steps with an actor's weights, starting over whenever an episode ends.

        Each entry is (action, log probability, what ``step`` returns, first image of the next episode or None).
        """
        weights, steps, seed = arg
        weights = {name: torch.from_numpy(w) for name, w in weights.items()}
        if self._actor is None:
            hidden, actions = weights["net.1.weight"].shape[0], weights["net.3.weight"].shape[0]
            self._actor = ImageNet(IMAGE_SHAPE, hidden, actions)
        self._actor.load_state_dict(weights)
        generator = torch.Generator().manual_seed(seed)
        played = []
        with torch.inference_mode():
            for _ in range(steps):
                logp = self._actor(_encode(self._obs)).log_softmax(-1)
                action = int(torch.multinomial(logp.exp(), 1, generator=generator))
                result = self.step(action)
                played.append((action, float(logp[action]), result, self.reset(None) if result[2] else None))
        return played


def _encode(raw_obs: np.ndarray) -> torch.Tensor:
    """Height x width x channel bytes to a flat channel-first tensor from 0 to 1."""
    return (torch.as_tensor(raw_obs).permute(2, 0, 1).to(torch.float32) / 255.0).reshape(-1)


def _serve(pipe, *args) -> None:  # pragma: no cover - runs in another process
    torch.set_num_threads(1)
    game = _Game(*args)
    try:
        while True:
            message = pipe.recv()
            if message is None:
                break
            pipe.send(game.handle(*message))
    except (EOFError, KeyboardInterrupt):
        pass


class CrafterSocialWrapper(SocialEnvWrapper):
    """Runs one independent Crafter world per agent, each in its own process if ``parallel``.

    Worlds repeat for the same ``seed``, but Crafter's creatures don't quite, so two runs
    of one seed drift apart. Each step's ``infos`` list what the agent ``unlocked`` there for the first time in
    its episode, and the last step's also list all its ``achievements``.
    """

    independent_episodes = True
    image_shape = IMAGE_SHAPE

    def __init__(self, num_agents: int = 1, length: int = 10_000, seed: int | None = None,
                 render_mode: str | None = None, reward: bool = True, parallel: bool = True, **kwargs) -> None:
        if not _CRAFTER_AVAILABLE:
            raise ImportError("crafter is not installed. Run: pip install crafter>=1.8.0")
        super().__init__([f"agent_{i}" for i in range(num_agents)])
        if seed is None:
            seed = int(np.random.randint(2 ** 20))
        self._pipes, self._workers, self._games = {}, [], {}
        self._played: Dict[str, deque] = {aid: deque() for aid in self.agent_ids}
        self._first_obs: Dict[str, np.ndarray] = {}
        for aid, game_seed in self._seeds(seed).items():
            args = (length, reward, game_seed)
            if not parallel:
                self._games[aid] = _Game(*args)
                continue
            # "spawn" works everywhere, and is safe once the GPU is in use
            context = mp.get_context("spawn")
            self._pipes[aid], theirs = context.Pipe()
            worker = context.Process(target=_serve, args=(theirs, *args), daemon=True)
            worker.start()
            theirs.close()  # so that a crashed game raises EOFError here instead of hanging
            self._workers.append(worker)

    def _seeds(self, seed: int) -> Dict[str, int]:
        """Far enough apart that runs with neighbouring seeds don't share any worlds."""
        return {aid: 1000 * seed + i for i, aid in enumerate(self.agent_ids)}

    def _ask(self, messages: Dict[str, Tuple[str, Any]]) -> Dict[str, Any]:
        if self._games:
            return {aid: self._games[aid].handle(*m) for aid, m in messages.items()}
        for aid, message in messages.items():
            self._pipes[aid].send(message)
        return {aid: self._pipes[aid].recv() for aid in messages}

    @property
    def obs_space(self) -> gym.Space:
        return gym.spaces.Box(0.0, 1.0, (_OBS_DIM,), np.float32)

    @property
    def act_space(self) -> gym.Space:
        return gym.spaces.Discrete(_ACTION_DIM)

    @property
    def obs_dim(self) -> int:
        return _OBS_DIM

    @property
    def achievements(self) -> List[str]:
        """Everything there is to unlock."""
        return list(_crafter_module.constants.achievements)

    def play_ahead(self, actors: Dict[str, ImageNet], steps: int) -> None:
        """Let each agent play its next ``steps`` steps on its own, choosing actions with its actor network.

        ``planned_actions`` and ``step`` then hand out what happened, one step at a time.
        Agents don't meet inside Crafter, so as long as no network changes in between, this
        gives what choosing actions one step at a time would, without the waiting in between.
        """
        assert not any(self._played.values()), "the last steps played ahead haven't been used up"
        played = self._ask({
            aid: ("play", ({k: v.cpu().numpy() for k, v in actor.state_dict().items()}, steps, int(torch.randint(2 ** 62, ()))))
            for aid, actor in actors.items()})
        for aid, rows in played.items():
            self._played[aid].extend(rows)

    def planned_actions(self) -> Dict[str, Dict[str, Any]]:
        """What each agent did in the next step played ahead, as ``PPOAgent.act`` would return it."""
        return {aid: {"action": rows[0][0], "val": 0.0, "logp": rows[0][1]} for aid, rows in self._played.items() if rows}

    def _results(self, actions: Dict[str, int]) -> Dict[str, tuple]:
        if not any(self._played.values()):
            return self._ask({aid: ("step", int(a)) for aid, a in actions.items()})
        results = {}
        for aid, action in actions.items():
            planned, _, results[aid], first_obs = self._played[aid].popleft()
            assert action == planned, "only the planned actions can be taken in steps played ahead"
            if first_obs is not None:
                self._first_obs[aid] = first_obs
        return results

    def reset(self, seed: int | None = None):
        for rows in self._played.values():
            rows.clear()
        self._first_obs.clear()
        seeds = self._seeds(seed) if seed is not None else dict.fromkeys(self.agent_ids)
        raw = self._ask({aid: ("reset", s) for aid, s in seeds.items()})
        return {aid: _encode(obs) for aid, obs in raw.items()}, {}

    def reset_agent(self, aid: str) -> torch.Tensor:
        """Start one agent's next episode, leaving the others where they are."""
        if aid in self._first_obs:
            return _encode(self._first_obs.pop(aid))
        return _encode(self._ask({aid: ("reset", None)})[aid])

    def step(self, actions: Dict[str, int]):
        """Step the agents named in ``actions``. The caller resets finished ones."""
        obs, rew, term, trunc, infos = {}, {}, {}, {}, {}
        for aid, (raw, reward, done, died, unlocked, every) in self._results(actions).items():
            obs[aid], rew[aid] = _encode(raw), reward
            term[aid], trunc[aid] = done and died, done and not died
            infos[aid] = {"unlocked": unlocked, **({"achievements": every} if done else {})}
        return obs, rew, term, trunc, infos

    def get_global_obs(self, obs_dict: Dict[str, torch.Tensor]) -> torch.Tensor:
        # The worlds are separate, so there is no wider view than one agent's own
        return obs_dict["agent_0"]

    def close(self) -> None:
        for pipe in self._pipes.values():
            try:
                pipe.send(None)
            except (BrokenPipeError, OSError):
                pass
        for worker in self._workers:
            worker.join(timeout=5)
        self._pipes, self._workers, self._games = {}, [], {}


# Alias for import compatibility
CrafterWrapper = CrafterSocialWrapper
