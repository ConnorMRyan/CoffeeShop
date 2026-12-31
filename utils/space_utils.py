import torch
import numpy as np
from gymnasium import spaces
from typing import Union, Tuple, Dict, Any

def get_flattened_obs_shape(space: spaces.Space) -> int:
    """
    Recursively calculates the flattened size of an observation space.
    Supports Box, Discrete, MultiDiscrete, MultiBinary, and Dict spaces.
    """
    if isinstance(space, spaces.Box):
        return int(np.prod(space.shape))
    elif isinstance(space, spaces.Discrete):
        return 1
    elif isinstance(space, spaces.MultiDiscrete):
        return int(len(space.nvec))
    elif isinstance(space, spaces.MultiBinary):
        return int(np.prod(space.shape))
    elif isinstance(space, spaces.Dict):
        return sum(get_flattened_obs_shape(subspace) for subspace in space.spaces.values())
    elif hasattr(space, "shape"):
        return int(np.prod(space.shape))
    else:
        raise NotImplementedError(f"Space type {type(space)} is not supported for flattening.")

def flatten_obs(obs: Any, space: spaces.Space) -> torch.Tensor:
    """
    Flatten observations according to the space definition and return a torch.Tensor.
    """
    if isinstance(space, spaces.Dict):
        parts = []
        for key in sorted(space.spaces.keys()):
            parts.append(flatten_obs(obs[key], space.spaces[key]))
        return torch.cat(parts, dim=-1)
    
    # Handle base types
    if isinstance(obs, np.ndarray):
        t = torch.from_numpy(obs)
    elif isinstance(obs, torch.Tensor):
        t = obs
    else:
        t = torch.tensor(obs)
        
    return t.reshape(t.shape[0], -1) if t.dim() > 1 else t.flatten()

def get_action_dim(space: spaces.Space) -> int:
    """
    Returns the dimension of the action space.
    For Discrete, it's the number of actions.
    For Box, it's the flattened shape.
    """
    if isinstance(space, spaces.Discrete):
        return int(space.n)
    elif isinstance(space, spaces.Box):
        return int(np.prod(space.shape))
    elif isinstance(space, spaces.MultiDiscrete):
        return int(np.sum(space.nvec))
    elif hasattr(space, "n") and space.n is not None:
        return int(space.n)
    else:
        raise NotImplementedError(f"Action space type {type(space)} is not supported.")
