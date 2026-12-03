#!/usr/bin/env python3
"""Fine-tune a trained L=2 MACE checkpoint with AdaptiveIrrepsGate across penalty weights lambda (Table 4)."""
from __future__ import annotations

import argparse
import torch
from wl_adaptive import (
    BUDGET_MAX,
    attach_adaptive_gates,
    budget_dweighted,
    load_atoms,
    loader,
    make_dataset,
    z_and_rmax,
)

EPOCHS = 40
W_E = 0.1
LAMBDAS = [0.0, 1e-4, 5e-4, 2e-3]


def eval_model(model, gates, test_ds, dev: str):
    model.eval()
    se = n = 0.0
    bud_sum = nb = 0.0
    degmeans: dict[int, list[float]] = {}
    for batch in loader(test_ds, 50, False):
        batch = batch.to(dev)
        out = model(batch.to_dict(), training=False, compute_force=True)
        se += (out["forces"] - batch.forces).pow(2).sum().item()
        n += batch.forces.numel()
        bud_sum += float(budget_dweighted(gates))
        nb += 1
        for g in gates:
            for l, m in g.last_gate_means:
                degmeans.setdefault(l, []).append(m)
    rmse = (se / n) ** 0.5 * 1000.0
    bud = bud_sum / nb
    dm = {l: sum(v) / len(v) for l, v in degmeans.items()}
    return rmse, bud, dm


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True, help="Path to trained aspirin L=2 .model checkpoint")
    parser.add_argument("--train-xyz", required=True, help="Path to aspirin_train.xyz")
    parser.add_argument("--test-xyz", required=True, help="Path to aspirin_test.xyz")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    torch.manual_seed(0)
    probe = torch.load(args.model_path, map_location=args.device, weights_only=False)
    dtype = next(probe.parameters()).dtype
    torch.set_default_dtype(dtype)
    z_table, r_max = z_and_rmax(probe)
    del probe

    train_ds = make_dataset(load_atoms(args.train_xyz), z_table, r_max, dtype)
    test_ds = make_dataset(load_atoms(args.test_xyz), z_table, r_max, dtype)

    print(f"{'lambda':>8}  {'force RMSE':>10}  {'budget':>8}  {'/max':>5}  gate means")
    for lam in LAMBDAS:
        model = torch.load(args.model_path, map_location=args.device, weights_only=False).to(args.device)
        gates = attach_adaptive_gates(model, dtype, args.device)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        for _ in range(EPOCHS):
            model.train()
            for batch in loader(train_ds, 16, True):
                batch = batch.to(args.device)
                out = model(batch.to_dict(), training=True, compute_force=True)
                fl = (out["forces"] - batch.forces).pow(2).mean()
                el = (out["energy"] - batch.energy).pow(2).mean()
                loss = fl + W_E * el + lam * budget_dweighted(gates)
                opt.zero_grad()
                loss.backward()
                opt.step()
        rmse, bud, dm = eval_model(model, gates, test_ds, args.device)
        gm = " ".join(f"l{l}={dm.get(l, float('nan')):.2f}" for l in sorted(dm))
        print(f"{lam:>8.0e}  {rmse:9.1f}   {bud:8.2f}  {bud / BUDGET_MAX:5.2f}  ({gm})")


if __name__ == "__main__":
    main()
