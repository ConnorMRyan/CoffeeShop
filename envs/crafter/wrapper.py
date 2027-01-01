"""Crafter for several agents: each one plays its own world, and they only share experience."""
from __future__ import annotations

import multiprocessing as mp
import sys
import threading
from typing import Any, Dict, List, Tuple

import gymnasium as gym
import numpy as np
import torch

from envs import SocialEnvWrapper

try:
    import crafter as _crafter_module   # type: ignore
    _CRAFTER_AVAILABLE = True
except Exception:                       # pragma: no cover
    _CRAFTER_AVAILABLE = False

IMAGE_SHAPE = (3, 64, 64)
_OBS_DIM = 3 * 64 * 64
_ACTION_DIM = 17


class _Game:
    """One agent's Crafter worlds. Answers ``(command, argument)`` messages, here or in its own process.

    Building a world takes about a second, and everyone waits for the slowest agent. So
    with ``prepare``, the next world is built in a thread while the current one is played.
    """

    def __init__(self, length: int, reward: bool, seed: int, prepare: bool = False) -> None:
        self._envs = [_crafter_module.Env(length=length, reward=reward) for _ in range(2 if prepare else 1)]
        self._seed, self._episode, self._prepare = seed, 0, prepare
        self._next: threading.Thread | None = None
        self._first_obs: np.ndarray | None = None

    def _build(self, episode: int) -> None:
        # A world depends only on the seed and the number of episodes before it
        env = self._envs[episode % len(self._envs)]
        env._seed, env._episode = self._seed, episode
        self._first_obs = env.reset()

    def _reset(self, seed: int | None) -> np.ndarray:
        if self._next is not None:
            self._next.join()
        if seed is not None:
            self._seed, self._episode, self._next = seed, 0, None
        if self._next is None:
            self._build(self._episode)
        obs = self._first_obs
        self._env = self._envs[self._episode % len(self._envs)]
        self._episode += 1
        if self._prepare:
            self._next = threading.Thread(target=self._build, args=(self._episode,), daemon=True)
            self._next.start()
        return obs

    def handle(self, command: str, arg: Any):
        if command == "reset":
            return self._reset(arg)
        obs, reward, done, info = self._env.step(arg)
        unlocked = [name for name, count in info["achievements"].items() if count > 0] if done else []
        return obs, float(reward), bool(done), info["discount"] == 0.0, unlocked


def _serve(pipe, *args) -> None:  # pragma: no cover - runs in another process
    sys.setswitchinterval(0.0005)  # so that building a world barely holds up the one being played
    game = _Game(*args, prepare=True)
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
    of one seed drift apart. When an agent's episode ends, its ``infos`` entry lists the ``achievements`` it unlocked.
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

    def reset(self, seed: int | None = None):
        seeds = self._seeds(seed) if seed is not None else dict.fromkeys(self.agent_ids)
        raw = self._ask({aid: ("reset", s) for aid, s in seeds.items()})
        return {aid: self._encode(obs) for aid, obs in raw.items()}, {}

    def reset_agent(self, aid: str) -> torch.Tensor:
        """Start one agent's next episode, leaving the others where they are."""
        return self._encode(self._ask({aid: ("reset", None)})[aid])

    def step(self, actions: Dict[str, int]):
        """Step the agents named in ``actions``. The caller resets finished ones."""
        obs, rew, term, trunc, infos = {}, {}, {}, {}, {}
        for aid, (raw, reward, done, died, unlocked) in self._ask(
                {aid: ("step", int(a)) for aid, a in actions.items()}).items():
            obs[aid], rew[aid] = self._encode(raw), reward
            term[aid], trunc[aid] = done and died, done and not died
            infos[aid] = {"achievements": unlocked} if done else {}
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

    @staticmethod
    def _encode(raw_obs: np.ndarray) -> torch.Tensor:
        """Height x width x channel bytes to a flat channel-first tensor from 0 to 1."""
        return (torch.as_tensor(raw_obs).permute(2, 0, 1).to(torch.float32) / 255.0).reshape(-1)


# Alias for import compatibility
CrafterWrapper = CrafterSocialWrapper
