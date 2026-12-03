#!/usr/bin/env python3
"""Evaluate saved MACE checkpoints on aspirin_test.xyz (CPU or CUDA) to produce e_s{seed}_L{L}.npy."""
from __future__ import annotations

import argparse
import os
import numpy as np
import torch
from ase.io import read
from mace import data
from mace.tools import torch_geometric, utils

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
_orig_jit_load = torch.jit.load


def _mapped_jit_load(f, map_location=None, *args, **kwargs):
    target = "cpu" if not torch.cuda.is_available() else map_location
    return _orig_jit_load(f, map_location=target, *args, **kwargs)


torch.jit.load = _mapped_jit_load


def eval_checkpoint(model_path: str, test_xyz: str, device: str = "cpu", batch_size: int = 50) -> np.ndarray:
    frames = read(test_xyz, ":")
    f_ref = np.stack([at.get_forces() for at in frames], axis=0)
    for at in frames:
        forces, energy = at.get_forces(), at.get_potential_energy()
        at.calc = None
        at.arrays["forces"] = forces
        at.info["energy"] = float(energy)

    model = torch.load(model_path, map_location=device, weights_only=False).to(device).to(torch.float64).eval()
    torch.set_default_dtype(torch.float64)
    r_max = float(model.r_max)
    z_table = utils.AtomicNumberTable([int(z) for z in model.atomic_numbers])
    ds = [
        data.AtomicData.from_config(data.config_from_atoms(at), z_table=z_table, cutoff=r_max)
        for at in frames
    ]
    dl = torch_geometric.dataloader.DataLoader(ds, batch_size=batch_size, shuffle=False)
    preds = []
    for batch in dl:
        batch = batch.to(device)
        out = model(batch.to_dict(), training=False, compute_force=True)
        preds.append(out["forces"].detach().cpu().numpy())
    pred_all = np.concatenate(preds, axis=0).reshape(len(frames), f_ref.shape[1], 3)
    return np.sum((pred_all - f_ref) ** 2, axis=2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True, help="Path to Stage-Two .model file")
    parser.add_argument("--test-xyz", required=True, help="Path to aspirin_test.xyz")
    parser.add_argument("--out-npy", required=True, help="Output path for e_s{seed}_L{L}.npy")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=50)
    args = parser.parse_args()

    sq = eval_checkpoint(args.model_path, args.test_xyz, device=args.device, batch_size=args.batch_size)
    rmse = float(np.sqrt(np.mean(sq) / 3.0) * 1000.0)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_npy)), exist_ok=True)
    np.save(args.out_npy, sq)
    print(f"Saved {args.out_npy} (shape={sq.shape}, per-component RMSE={rmse:.3f} meV/A)")


if __name__ == "__main__":
    main()
