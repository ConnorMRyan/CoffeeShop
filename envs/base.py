from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Tuple
import time
import gymnasium as gym

class SocialEnvWrapper(ABC):
    """Abstract base class for all environments in CoffeeShop.
    Now includes a heartbeat mechanism to detect crashes.
    """

    def __init__(self, agent_ids: List[str]):
        self.agent_ids = agent_ids
        self.last_heartbeat = time.time()

    def heartbeat(self):
        self.last_heartbeat = time.time()

    def is_alive(self, timeout: float = 60.0) -> bool:
        return (time.time() - self.last_heartbeat) < timeout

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

    @abstractmethod
    def step(self, actions: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, float], Dict[str, bool], Dict[str, bool], Dict[str, Any]]:
        pass

    @abstractmethod
    def get_global_obs(self) -> Any:
        pass

    @abstractmethod
    def close(self) -> None:
        pass
