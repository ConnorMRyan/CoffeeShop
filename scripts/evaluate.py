from __future__ import annotations

import argparse
import numpy as np
import torch
import torch.nn.functional as F
from typing import Any, Dict, List

from utils import get_logger
from core_marl import CoffeeShopMediator
from envs import SocialEnvWrapper
from utils.factory import make_env, make_agent

def calculate_js_divergence(probs_p: np.ndarray, probs_q: np.ndarray) -> float:
    """Calculates the Jensen-Shannon Divergence between two probability distributions."""
    # Convert to torch tensors
    p = torch.from_numpy(probs_p)
    q = torch.from_numpy(probs_q)
    
    m = 0.5 * (p + q)
    
    # KL Divergence
    kl_pm = F.kl_div(m.log(), p, reduction='batchmean')
    kl_qm = F.kl_div(m.log(), q, reduction='batchmean')
    
    jsd = 0.5 * (kl_pm + kl_qm)
    return jsd.item()


def make_env(name: str, params: Dict[str, Any]) -> SocialEnvWrapper:
    name = name.lower()
    if name == "overcooked":
        from envs.overcooked.wrapper import OvercookedSocialWrapper
        return OvercookedSocialWrapper(**params)
    if name == "crafter":
        from envs.crafter.wrapper import CrafterWrapper
        return CrafterWrapper(**params)
    if name == "nethack":
        from envs.nethack.wrapper import NetHackWrapper
        return NetHackWrapper(**params)
    if name == "aisaac":
        from envs.aisaac.wrapper import AIsaacWrapper
        return AIsaacWrapper(**params)
    raise ValueError(f"Unknown env name: {name}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", default="overcooked")
    parser.add_argument("--layout", default="cramped_room")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--agent_type", default="ppo")
    parser.add_argument("--checkpoints", nargs="+", help="Paths to agent checkpoints for Cross-Play")
    args = parser.parse_args()

    log = get_logger()

    env = make_env(args.env, {"layout_name": args.layout} if args.env == "overcooked" else {})
    mediator = CoffeeShopMediator(env)
    agent_ids = mediator.agent_ids

    # Load agents from checkpoints if provided
    agents = {}
    if args.checkpoints:
        for i, aid in enumerate(agent_ids):
            ckpt_path = args.checkpoints[i % len(args.checkpoints)]
            agent = make_agent(args.agent_type, obs_space=env.obs_space, act_space=env.act_space)
            state = torch.load(ckpt_path, map_location="cpu")
            agent.model.load_state_dict(state["model"])
            agents[aid] = agent
            log.info(f"Loaded agent {aid} from {ckpt_path}")

    for ep in range(args.episodes):
        obs, infos = mediator.reset()
        ep_return = 0.0
        steps = 0
        done = False
        
        all_probs = []

        while not done and steps < 1000:
            actions = {}
            step_probs = {}
            for aid in agent_ids:
                if aid in agents:
                    # Get action and distribution
                    act_info = agents[aid].act({aid: obs[aid]})
                    actions[aid] = act_info[aid]["action"]
                    
                    # Store probabilities for JSD calculation
                    dist = agents[aid].get_action_dist({aid: obs[aid]})
                    step_probs[aid] = dist[aid]
                else:
                    actions[aid] = 0 # Placeholder
            
            if step_probs:
                all_probs.append(step_probs)

            obs, rewards, terminated, truncated, infos = mediator.step(actions)
            ep_return += sum(rewards.values())
            steps += 1
            done = any(terminated.values()) or any(truncated.values())
        
        # Calculate JSD if we have at least 2 agents
        jsd_val = 0.0
        if len(agents) >= 2 and all_probs:
            # Average JSD across the episode
            ep_jsd = []
            for t_probs in all_probs:
                # Pairwise JSD for simplicity (first two agents)
                p = t_probs[agent_ids[0]]
                q = t_probs[agent_ids[1]]
                ep_jsd.append(calculate_js_divergence(p, q))
            jsd_val = np.mean(ep_jsd)

        log.info({
            "episode": ep + 1, 
            "return": ep_return, 
            "steps": steps,
            "js_divergence": jsd_val
        })

    mediator.close()
    log.info("Evaluation stub complete.")


if __name__ == "__main__":
    main()
