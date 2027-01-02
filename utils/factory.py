from __future__ import annotations

from typing import Any, Dict, Optional

from envs import SocialEnvWrapper


def make_env(name: str, params: Dict[str, Any], render_mode: Optional[str] = None) -> SocialEnvWrapper:
    """Factory function to instantiate the correct environment wrapper."""
    name = name.lower()
    # Convert DictConfig to dict if necessary
    params = dict(params)
    params["render_mode"] = render_mode
    if name == "overcooked":
        from envs.overcooked.wrapper import OvercookedSocialWrapper
        return OvercookedSocialWrapper(**params)
    if name == "crafter":
        from envs.crafter.wrapper import CrafterWrapper
        return CrafterWrapper(**params)
    if name == "nethack":
        from envs.nethack.wrapper import NLESocialWrapper
        return NLESocialWrapper(**params)
    if name == "aisaac":
        from envs.aisaac.wrapper import AIsaacWrapper
        return AIsaacWrapper(**params)
    if name == "isaac_rl":
        from envs.isaac_rl.wrapper import IsaacRLWrapper
        return IsaacRLWrapper(**params)
    if name == "two_routes":
        from envs.two_routes.wrapper import TwoRoutesWrapper
        return TwoRoutesWrapper(**params)
    if name == "needle":
        from envs.needle.wrapper import NeedleWrapper
        return NeedleWrapper(**params)
    raise ValueError(f"Unknown env name: {name!r}")
