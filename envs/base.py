from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Tuple
import gymnasium as gym

class SocialEnvWrapper(ABC):
    """Abstract base class for all environments in CoffeeShop."""

    # True if agents don't share a world, so one can start over (``reset_agent``) while the others play on
    independent_episodes = False
    # (channels, height, width) if observations are flattened images
    image_shape: Tuple[int, int, int] | None = None

    def __init__(self, agent_ids: List[str]):
        self.agent_ids = agent_ids

    @property
    @abstractmethod
    def obs_space(self) -> gym.Space:
        pass

    @property
    @abstractmethod
    def act_space(self) -> gym.Space:
        pass

    @abstractmethod
    def reset(self, seed: int | None = None) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        pass

    def reset_agent(self, aid: str) -> Any:
        """Start one agent's next episode and return its first observation."""
        raise NotImplementedError(f"{type(self).__name__} can only reset everyone together")

    @abstractmethod
    def step(self, actions: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, float], Dict[str, bool], Dict[str, bool], Dict[str, Any]]:
        pass

    @abstractmethod
    def get_global_obs(self) -> Any:
        pass

    @abstractmethod
    def close(self) -> None:
        pass
