"""Invariant-conditioned per-degree gate attachment for MACE product blocks."""
from __future__ import annotations

import glob
import torch
import torch.nn as nn
from ase.io import read
from e3nn import o3
from mace import data
from mace.tools import torch_geometric, utils

BUDGET_MAX = 8.0  # full L=2 gated angular dimensions: l=1 (3) + l=2 (5)


def find_model(model_dir: str, L: int) -> str:
    hits = [h for h in glob.glob(f"{model_dir}/aspirin_L{L}/*.model") if "compiled" not in h]
    return next((h for h in hits if h.endswith(f"aspirin_L{L}.model")), sorted(hits)[0])


class AdaptiveIrrepsGate(nn.Module):
    def __init__(self, irreps, hidden: int = 64):
        super().__init__()
        self.irreps = o3.Irreps(irreps)
        self.sl = self.irreps.slices()
        self.l0 = [i for i, mi in enumerate(self.irreps) if mi.ir.l == 0]
        self.gl = [i for i, mi in enumerate(self.irreps) if mi.ir.l > 0]
        in_dim = sum(self.irreps[i].mul for i in self.l0)
        out_dim = sum(self.irreps[i].mul for i in self.gl)
        self.mlp = nn.Sequential(nn.Linear(in_dim, hidden), nn.SiLU(), nn.Linear(hidden, out_dim))
        self.last_budget = None
        self.last_gate_means = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        inv = torch.cat([x[:, self.sl[i]] for i in self.l0], dim=1)
        gates = torch.sigmoid(self.mlp(inv))
        out = x.clone()
        budget = x.new_zeros(())
        means = []
        off = 0
        for i in self.gl:
            mul, d = self.irreps[i].mul, self.irreps[i].ir.dim
            g = gates[:, off : off + mul]
            off += mul
            ch = x[:, self.sl[i]].reshape(x.shape[0], mul, d)
            out[:, self.sl[i]] = (g.unsqueeze(-1) * ch).reshape(x.shape[0], mul * d)
            budget = budget + d * g.mean()
            means.append((self.irreps[i].ir.l, float(g.mean())))
        self.last_budget = budget
        self.last_gate_means = means
        return out


def _prod_irreps(prod_block):
    if hasattr(prod_block, "target_irreps"):
        return o3.Irreps(prod_block.target_irreps)
    return o3.Irreps(prod_block.linear.irreps_out)


def attach_adaptive_gates(model: nn.Module, dtype: torch.dtype, dev: str):
    gates = []
    for p in model.products:
        irr = _prod_irreps(p)
        if any(mi.ir.l > 0 for mi in irr):
            gm = AdaptiveIrrepsGate(irr).to(dev).to(dtype)
            gates.append(gm)
            p.register_forward_hook(lambda m, i, o, gm=gm: gm(o))
        else:
            gates.append(None)
    model.add_module("adaptive_gates", nn.ModuleList([g if g is not None else nn.Identity() for g in gates]))
    return [g for g in gates if g is not None]


def budget_dweighted(gates):
    return sum(g.last_budget for g in gates)


def load_atoms(xyz: str):
    ats = read(xyz, ":")
    for a in ats:
        forces, energy = a.get_forces(), a.get_potential_energy()
        a.calc = None
        a.arrays["forces"] = forces
        a.info["energy"] = float(energy)
    return ats


def make_dataset(ats, z_table, r_max: float, dtype: torch.dtype):
    ds = []
    for a in ats:
        ad = data.AtomicData.from_config(data.config_from_atoms(a), z_table=z_table, cutoff=r_max)
        ad.forces = torch.tensor(a.arrays["forces"], dtype=dtype)
        ad.energy = torch.tensor([float(a.info["energy"])], dtype=dtype)
        ds.append(ad)
    return ds


def loader(ds, bs: int, shuffle: bool):
    return torch_geometric.dataloader.DataLoader(ds, batch_size=bs, shuffle=shuffle)


def z_and_rmax(model):
    return utils.AtomicNumberTable([int(z) for z in model.atomic_numbers]), float(model.r_max)
