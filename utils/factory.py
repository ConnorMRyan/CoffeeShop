from __future__ import annotations

from typing import Any, Dict, Optional

from envs import SocialEnvWrapper


def make_env(
    name: str,
    params: Dict[str, Any],
    render_mode: Optional[str] = None,
    seed: Optional[int] = None,
) -> SocialEnvWrapper:
    """Factory function to instantiate the correct environment wrapper."""
    name = name.lower()
    # Convert DictConfig to dict if necessary
    params = dict(params)
    params.setdefault("render_mode", render_mode)
    if name == "overcooked":
        from envs.overcooked.wrapper import OvercookedSocialWrapper
        env: SocialEnvWrapper = OvercookedSocialWrapper(**params)
    elif name == "crafter":
        from envs.crafter.wrapper import CrafterWrapper
        env = CrafterWrapper(**params)
    elif name == "nethack":
        from envs.nethack.wrapper import NLESocialWrapper
        env = NLESocialWrapper(**params)
    elif name == "aisaac":
        from envs.aisaac.wrapper import AIsaacWrapper
        env = AIsaacWrapper(**params)
    elif name == "isaac_rl":
        from envs.isaac_rl.wrapper import IsaacRLWrapper
        env = IsaacRLWrapper(**params)
    elif name == "two_routes":
        from envs.two_routes.wrapper import TwoRoutesWrapper
        env = TwoRoutesWrapper(**params)
    elif name == "needle":
        from envs.needle.wrapper import NeedleWrapper
        env = NeedleWrapper(**params)
    else:
        raise ValueError(f"Unknown env name: {name!r}")
    if seed is not None:
        env.reset(seed=seed)
    return env
