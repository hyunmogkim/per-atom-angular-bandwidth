"""Invariant-conditioned equivariant gate over SO(3) irreducible representation blocks.

Emits per-degree, per-channel sigmoid scalars g_{l,c} in (0, 1) from rotation-invariant
channel norms and rescales each degree-l block via f_{l,c} -> g_{l,c} * f_{l,c}.
Because g_{l,c} is rotation-invariant and Wigner-D matrices are unitary within each
degree-l block, gating commutes with SO(3) rotations to machine precision (verified in
`tests/test_adaptive_bandwidth.py`).
"""

from __future__ import annotations

import torch
import torch.nn as nn


class AdaptiveBandwidthGate(nn.Module):
    """Invariant-conditioned equivariant gate over angular degrees."""

    def __init__(self, irreps: list[tuple[int, int]], hidden: int = 64):
        super().__init__()
        self.irreps = [(int(l), int(c)) for l, c in irreps]
        total_c = sum(c for _, c in self.irreps)
        self.mlp = nn.Sequential(
            nn.Linear(total_c, hidden),
            nn.SiLU(),
            nn.Linear(hidden, total_c),
        )

    def invariants(self, feature: list[torch.Tensor]) -> torch.Tensor:
        norms = [torch.linalg.vector_norm(blk, dim=1) for blk in feature]
        return torch.cat(norms, dim=-1)

    def forward(self, feature: list[torch.Tensor]):
        inv = self.invariants(feature)
        gates_flat = torch.sigmoid(self.mlp(inv))

        gated, gates = [], []
        budget = inv.new_zeros(())
        idx = 0
        for (l, c), blk in zip(self.irreps, feature):
            g = gates_flat[:, idx : idx + c]
            idx += c
            gated.append(g.unsqueeze(1).to(blk.dtype) * blk)
            gates.append(g)
            budget = budget + (2 * l + 1) * g.mean()
        return gated, gates, budget
