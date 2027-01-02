"""Masked, permutation-invariant encoders for typed entity observations.

The layout is data supplied by the environment's public observation contract;
this module does not import a simulator or depend on its assets.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class BlockSpec:
    name: str
    offset: int
    rows: int
    fields: tuple[str, ...]

    @property
    def size(self):
        return self.rows * len(self.fields)


@dataclass(frozen=True)
class EntityLayout:
    schema: str
    obs_dim: int
    globals: tuple[BlockSpec, ...]
    entities: tuple[BlockSpec, ...]

    def __post_init__(self):
        blocks = self.globals + self.entities
        if (not self.schema or self.obs_dim < 1 or not self.globals or not self.entities or
                len({b.name for b in blocks}) != len(blocks) or
                any(b.rows < 1 or not b.fields or b.offset < 0 for b in blocks) or
                any(b.fields[0] != "present" for b in self.entities)):
            raise ValueError("Invalid entity observation layout")
        cursor = 0
        for b in sorted(blocks, key=lambda b: b.offset):
            if b.offset != cursor:
                raise ValueError("Entity observation blocks must cover each feature exactly once")
            cursor += b.size
        if cursor != self.obs_dim:
            raise ValueError("Entity observation dimension mismatch")


def isaac_v1_layout() -> EntityLayout:
    """Read ABI metadata lazily from the installed Isaac-RL package, not a private copy."""
    from isaac_rl import entity_pool, policy_contract

    if (policy_contract.VERSION != 1 or policy_contract.OBSERVATION_SCHEMA != "isaac-policy-observation-v1"
            or policy_contract.OBS_DIM != 800):
        raise ValueError("The Isaac DeepSets encoder requires observation contract v1")

    def block(name):
        spec = policy_contract.BLOCKS[name]
        return BlockSpec(name, spec.offset, spec.rows, tuple(spec.fields))

    return EntityLayout(policy_contract.OBSERVATION_SCHEMA, policy_contract.OBS_DIM,
                        tuple(block(k) for k in entity_pool.GLOBALS),
                        tuple(block(k) for k in entity_pool.ENTITIES))


class EntityEncoder(nn.Module):
    """One shared tanh projection per entity type, absent rows masked before and after projection."""

    def __init__(self, layout: EntityLayout, entity_width: int = 16):
        super().__init__()
        if type(entity_width) is not int or not 1 <= entity_width <= 256:
            raise ValueError("entity_width must be an integer between 1 and 256")
        self.layout = layout
        self.entity_width = entity_width
        self.projections = nn.ModuleDict({
            b.name: nn.Linear(len(b.fields), entity_width) for b in layout.entities
        })
        self.output_dim = sum(b.size for b in layout.globals) + len(layout.entities) * entity_width

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        if obs.ndim < 1 or obs.shape[-1] != self.layout.obs_dim:
            raise ValueError("Observation does not match the entity encoder layout")
        parts = [obs[..., b.offset:b.offset + b.size] for b in self.layout.globals]
        for b in self.layout.entities:
            rows = obs[..., b.offset:b.offset + b.size].reshape(*obs.shape[:-1], b.rows, len(b.fields))
            present = rows[..., :1] != 0
            safe_rows = torch.where(present, rows, 0.0)
            embedded = torch.tanh(self.projections[b.name](safe_rows))
            parts.append(torch.where(present, embedded, 0.0).sum(dim=-2))
        return torch.cat(parts, dim=-1)

    def get_extra_state(self):
        # A same-sized but reordered/mismatched observation ABI must not
        # silently load a checkpoint. Flat checkpoints are unchanged.
        return {"layout": asdict(self.layout), "entity_width": self.entity_width}

    def set_extra_state(self, state):
        if state != self.get_extra_state():
            raise RuntimeError("DeepSets checkpoint observation layout or entity width mismatch")


class EntityMLP(nn.Module):
    """Entity encoding followed by the same two-layer tanh MLP as the flat policy."""

    def __init__(self, layout: EntityLayout, hidden_size: int, out_dim: int, entity_width: int = 16):
        super().__init__()
        self.encoder = EntityEncoder(layout, entity_width)
        self.head = nn.Sequential(
            nn.Linear(self.encoder.output_dim, hidden_size), nn.Tanh(),
            nn.Linear(hidden_size, hidden_size), nn.Tanh(), nn.Linear(hidden_size, out_dim),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(obs))
