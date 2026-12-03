#!/usr/bin/env python3
"""Deterministic reproduction of all cross-seed transfer and routing statistics (Table 3 & Sec. 5).

Requires only NumPy and the cached per-frame, per-atom squared force error arrays
`e_s{seed}_L{L}.npy` (shape: [1000 frames, 21 atoms], units: (eV/A)^2 summed over x,y,z).

All bootstrap intervals use paired frame-level resampling (B = 20000, numpy default_rng(0))
so that every number in the paper, poster, and repository comes from this single script.
"""
from __future__ import annotations

import argparse
import os
from itertools import combinations, permutations
import numpy as np

LS = (1, 2, 3)
N_BOOT = 20000
RNG_SEED = 0


def rmse(sq: np.ndarray) -> float:
    """Per-component force RMSE in meV/A (MACE convention)."""
    return float(np.sqrt(np.mean(sq) / 3.0) * 1000.0)


def paired_frame_bootstrap_gain_ci(
    base_sq: np.ndarray,
    policy_sq: np.ndarray,
    n_boot: int = N_BOOT,
    seed: int = RNG_SEED,
) -> tuple[float, float]:
    """95% percentile CI on percentage RMSE gain vs. base_sq via frame resampling."""
    rng = np.random.default_rng(seed)
    n_frames = base_sq.shape[0]
    gains = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n_frames, n_frames)
        b_rmse = rmse(base_sq[idx])
        p_rmse = rmse(policy_sq[idx])
        gains[b] = 100.0 * (b_rmse - p_rmse) / b_rmse
    lo, hi = np.percentile(gains, [2.5, 97.5])
    return float(lo), float(hi)


def agreement_bootstrap_ci(
    choice_a: np.ndarray,
    choice_b: np.ndarray,
    n_ls: int = 3,
    n_boot: int = N_BOOT,
    seed: int = RNG_SEED,
) -> tuple[float, float, float, float, float]:
    """Observed agreement (%), marginal chance (%), excess (%p), and 95% CI on excess."""
    def stats(ca: np.ndarray, cb: np.ndarray) -> tuple[float, float, float]:
        obs = 100.0 * float(np.mean(ca == cb))
        pa = np.array([np.mean(ca == k) for k in range(n_ls)])
        pb = np.array([np.mean(cb == k) for k in range(n_ls)])
        chance = 100.0 * float(np.sum(pa * pb))
        return obs, chance, obs - chance

    obs, chance, diff = stats(choice_a, choice_b)
    rng = np.random.default_rng(seed)
    n_frames = choice_a.shape[0]
    boot_diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n_frames, n_frames)
        _, _, boot_diffs[b] = stats(choice_a[idx], choice_b[idx])
    lo, hi = np.percentile(boot_diffs, [2.5, 97.5])
    return obs, chance, diff, float(lo), float(hi)


def stratified_chance_rates(choice_a: np.ndarray, choice_b: np.ndarray, n_ls: int = 3) -> tuple[float, float]:
    """Chance agreement (%) stratified by atom index (21 strata) and by frame (1000 strata)."""
    n_frames, n_atoms = choice_a.shape
    by_atom = 0.0
    for a in range(n_atoms):
        pa = np.array([np.mean(choice_a[:, a] == k) for k in range(n_ls)])
        pb = np.array([np.mean(choice_b[:, a] == k) for k in range(n_ls)])
        by_atom += float(np.sum(pa * pb))
    by_atom = 100.0 * by_atom / n_atoms

    by_frame = 0.0
    for f in range(n_frames):
        pa = np.array([np.mean(choice_a[f] == k) for k in range(n_ls)])
        pb = np.array([np.mean(choice_b[f] == k) for k in range(n_ls)])
        by_frame += float(np.sum(pa * pb))
    by_frame = 100.0 * by_frame / n_frames
    return by_atom, by_frame


def cross_seed_kfold_identity_gain(
    E: dict[tuple[int, int], np.ndarray],
    seed_a: int,
    seed_b: int,
    k_folds: int,
    seed: int = RNG_SEED,
) -> float:
    """Estimate atom-index policy on (K-1)/K frames of seed_a, score on held-out 1/K frames of seed_b."""
    rng = np.random.default_rng(seed)
    n_frames, n_atoms = E[(seed_a, 2)].shape
    perm = rng.permutation(n_frames)
    folds = np.array_split(perm, k_folds)
    scored = np.empty_like(E[(seed_b, 2)])
    for i in range(k_folds):
        te = folds[i]
        tr = np.concatenate([folds[j] for j in range(k_folds) if j != i])
        pol = np.argmin(np.stack([E[(seed_a, L)][tr].mean(axis=0) for L in LS], axis=0), axis=0)
        for a in range(n_atoms):
            scored[te, a] = E[(seed_b, LS[int(pol[a])])][te, a]
    base = rmse(E[(seed_b, 2)])
    return 100.0 * (base - rmse(scored)) / base


def evaluate_direction(E: dict[tuple[int, int], np.ndarray], seed_a: int, seed_b: int) -> dict:
    stack_a = np.stack([E[(seed_a, L)] for L in LS], axis=0)
    stack_b = np.stack([E[(seed_b, L)] for L in LS], axis=0)
    shape = E[(seed_a, 2)].shape

    fixed_b = {L: rmse(E[(seed_b, L)]) for L in LS}
    base_sq = E[(seed_b, 2)]
    base_rmse = fixed_b[2]

    # 1. Atom-frame cross-seed transfer
    af_idx_a = np.argmin(stack_a, axis=0)
    af_sq_b = np.take_along_axis(stack_b, af_idx_a[None], axis=0)[0]
    af_rmse = rmse(af_sq_b)
    af_gain = 100.0 * (base_rmse - af_rmse) / base_rmse
    af_ci = paired_frame_bootstrap_gain_ci(base_sq, af_sq_b)
    af_fracs = [100.0 * float(np.mean(af_idx_a == k)) for k in range(len(LS))]

    probs_a = np.array([np.mean(af_idx_a == k) for k in range(len(LS))])
    mean_sq_per_L = np.array([np.mean(E[(seed_b, L)]) for L in LS])
    rand_expected_rmse = float(np.sqrt(np.sum(probs_a * mean_sq_per_L) / 3.0) * 1000.0)

    # 2. Atom-index (identity) cross-seed transfer
    pooled_a = stack_a.mean(axis=1)
    id_idx_a = np.argmin(pooled_a, axis=0)
    id_sq_b = np.take_along_axis(stack_b, np.broadcast_to(id_idx_a, shape)[None], axis=0)[0]
    id_rmse = rmse(id_sq_b)
    id_gain = 100.0 * (base_rmse - id_rmse) / base_rmse
    id_ci = paired_frame_bootstrap_gain_ci(base_sq, id_sq_b)
    id_counts = [int(np.sum(id_idx_a == k)) for k in range(len(LS))]

    pooled_b = stack_b.mean(axis=1)
    id_idx_b = np.argmin(pooled_b, axis=0)
    id_same_sq_b = np.take_along_axis(stack_b, np.broadcast_to(id_idx_b, shape)[None], axis=0)[0]
    id_same_rmse = rmse(id_same_sq_b)
    id_same_gain = 100.0 * (base_rmse - id_same_rmse) / base_rmse

    # 3. Clairvoyant same-seed atom-frame oracle on B
    cl_idx_b = np.argmin(stack_b, axis=0)
    cl_sq_b = np.take_along_axis(stack_b, cl_idx_b[None], axis=0)[0]
    cl_rmse = rmse(cl_sq_b)
    cl_gain = 100.0 * (base_rmse - cl_rmse) / base_rmse

    # 4. Restricted candidate set L in {1, 2}
    sub_a = np.stack([E[(seed_a, 1)], E[(seed_a, 2)]], axis=0)
    sub_b = np.stack([E[(seed_b, 1)], E[(seed_b, 2)]], axis=0)
    sub_idx_a = np.argmin(sub_a, axis=0)
    sub_sq_b = np.take_along_axis(sub_b, sub_idx_a[None], axis=0)[0]
    sub_rmse = rmse(sub_sq_b)
    sub_gain = 100.0 * (base_rmse - sub_rmse) / base_rmse
    sub_ci = paired_frame_bootstrap_gain_ci(base_sq, sub_sq_b)

    # 5. Frame-disjoint cross-seed identity transfer (2-fold and 5-fold)
    kf2 = cross_seed_kfold_identity_gain(E, seed_a, seed_b, k_folds=2)
    kf5 = cross_seed_kfold_identity_gain(E, seed_a, seed_b, k_folds=5)

    return {
        "pair": f"{seed_a}->{seed_b}",
        "fixed_b": fixed_b,
        "base_rmse": base_rmse,
        "af_rmse": af_rmse,
        "af_gain": af_gain,
        "af_ci": af_ci,
        "af_fracs": af_fracs,
        "rand_expected_rmse": rand_expected_rmse,
        "id_rmse": id_rmse,
        "id_gain": id_gain,
        "id_ci": id_ci,
        "id_counts": id_counts,
        "id_same_rmse": id_same_rmse,
        "id_same_gain": id_same_gain,
        "cl_rmse": cl_rmse,
        "cl_gain": cl_gain,
        "sub_rmse": sub_rmse,
        "sub_gain": sub_gain,
        "sub_ci": sub_ci,
        "kf2": kf2,
        "kf5": kf5,
    }


def main() -> None:
    default_dir = (
        "data/oracle_cache"
        if os.path.exists("data/oracle_cache")
        else "data/oracle_cache"
    )
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", default=default_dir, help="Directory containing e_s{seed}_L{L}.npy")
    args = parser.parse_args()

    available_seeds = [
        s for s in (1, 2, 3)
        if all(os.path.exists(os.path.join(args.cache_dir, f"e_s{s}_L{L}.npy")) for L in LS)
    ]
    print(f"Found cached seeds in {args.cache_dir}: {available_seeds}")
    E = {
        (s, L): np.load(os.path.join(args.cache_dir, f"e_s{s}_L{L}.npy"))
        for s in available_seeds
        for L in LS
    }

    print("\n=== PER-SEED FIXED-L & CLAIRVOYANT TEST FORCE RMSE (meV/A) ===")
    for s in available_seeds:
        stack_s = np.stack([E[(s, L)] for L in LS], axis=0)
        cl_s = rmse(np.take_along_axis(stack_s, np.argmin(stack_s, axis=0)[None], axis=0)[0])
        base_s = rmse(E[(s, 2)])
        cl_g = 100.0 * (base_s - cl_s) / base_s
        vals = "  ".join(f"L={L}: {rmse(E[(s, L)]):.3f}" for L in LS)
        print(f"  Seed {s}: {vals}  | same-seed clairvoyant: {cl_s:.3f} ({cl_g:+.1f}% vs L=2)")

    print("\n=== PAIRWISE CROSS-SEED TRANSFER RESULTS (Baseline: Fixed L=2 on target seed) ===")
    results = []
    for sa, sb in permutations(available_seeds, 2):
        r = evaluate_direction(E, sa, sb)
        results.append(r)
        print(f"\nDirection Seed {r['pair']}:")
        print(f"  Fixed L=2 baseline RMSE           : {r['base_rmse']:.3f} meV/A "
              f"(L=1: {r['fixed_b'][1]:.3f}, L=3: {r['fixed_b'][3]:.3f})")
        print(f"  Atom-frame transfer RMSE          : {r['af_rmse']:.3f} meV/A | "
              f"Gain {r['af_gain']:+.2f}% (raw {r['af_gain']:+.5f}%) "
              f"95% CI [{r['af_ci'][0]:+.2f}%, {r['af_ci'][1]:+.2f}%]")
        print(f"    L=1/2/3 selection fractions     : "
              f"{r['af_fracs'][0]:.1f}% / {r['af_fracs'][1]:.1f}% / {r['af_fracs'][2]:.1f}% "
              f"(marginal-random expected RMSE: {r['rand_expected_rmse']:.3f})")
        print(f"  Identity (atom-index) router RMSE : {r['id_rmse']:.3f} meV/A | "
              f"Gain {r['id_gain']:+.2f}% 95% CI [{r['id_ci'][0]:+.2f}%, {r['id_ci'][1]:+.2f}%] | "
              f"Atoms L=1/2/3: {r['id_counts'][0]}/{r['id_counts'][1]}/{r['id_counts'][2]}")
        print(f"    Frame-split cross-seed (2/5-fld): {r['kf2']:+.2f}% / {r['kf5']:+.2f}% | "
              f"same-seed optimistic: {r['id_same_gain']:+.2f}%")
        print(f"  Restricted L in {{1,2}} transfer   : {r['sub_rmse']:.3f} meV/A | "
              f"Gain {r['sub_gain']:+.2f}% 95% CI [{r['sub_ci'][0]:+.2f}%, {r['sub_ci'][1]:+.2f}%]")

    af_gains = [r["af_gain"] for r in results]
    id_gains = [r["id_gain"] for r in results]
    sub_gains = [r["sub_gain"] for r in results]
    print("\n=== SUMMARY ACROSS ALL ORDERED DIRECTIONS ===")
    print(f"  Atom-frame gain   : mean {np.mean(af_gains):+.2f}% "
          f"(range [{np.min(af_gains):+.2f}%, {np.max(af_gains):+.2f}%])")
    print(f"  Atom-index gain   : mean {np.mean(id_gains):+.2f}% "
          f"(range [{np.min(id_gains):+.2f}%, {np.max(id_gains):+.2f}%])")
    print(f"  Restricted {{1,2}} : mean {np.mean(sub_gains):+.2f}% "
          f"(range [{np.min(sub_gains):+.2f}%, {np.max(sub_gains):+.2f}%])")

    print("\n=== SYMMETRIC SEED-PAIR SELECTION AGREEMENT ===")
    for sa, sb in combinations(available_seeds, 2):
        ca = np.argmin(np.stack([E[(sa, L)] for L in LS], axis=0), axis=0)
        cb = np.argmin(np.stack([E[(sb, L)] for L in LS], axis=0), axis=0)
        obs, chance, diff, lo, hi = agreement_bootstrap_ci(ca, cb)
        by_atom, by_frame = stratified_chance_rates(ca, cb)

        pa_id = np.argmin(np.stack([E[(sa, L)].mean(axis=0) for L in LS], axis=0), axis=0)
        pb_id = np.argmin(np.stack([E[(sb, L)].mean(axis=0) for L in LS], axis=0), axis=0)
        id_obs = 100.0 * float(np.mean(pa_id == pb_id))
        id_ch = 100.0 * float(sum(np.mean(pa_id == k) * np.mean(pb_id == k) for k in range(len(LS))))

        print(f"  Seeds ({sa}, {sb}):")
        print(f"    Atom-frame agreement : {obs:.2f}% vs marginal chance {chance:.2f}% "
              f"(diff {diff:+.2f}%p, 95% CI [{lo:+.2f}, {hi:+.2f}]%p)")
        print(f"    Stratified chance    : atom-stratified {by_atom:.2f}%, frame-stratified {by_frame:.2f}%")
        print(f"    Atom-index (21 atoms): {id_obs:.1f}% vs marginal chance {id_ch:.1f}%")


if __name__ == "__main__":
    main()
