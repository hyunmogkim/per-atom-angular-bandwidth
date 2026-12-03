#!/usr/bin/env python3
"""Reproduce Tables 1 and 2 (width vs. L comparisons and 3-seed paired t-intervals).

- Table 1 reports exact trainable parameter counts summed from saved ScaleShiftMACE checkpoints
  together with the 1-decimal test force RMSE values recorded in MACE training logs across
  all configurations (since per-atom arrays were cached only for the 128-channel L in {1,2,3} models).
- Table 2 computes 3-seed means, standard deviations, and paired t-intervals (df = 2) directly
  from the unrounded per-atom error arrays `data/oracle_cache/e_s{1,2,3}_L{1,2,3}.npy`, rounding
  only for final display.
"""
from __future__ import annotations

import itertools
import math
import os
import numpy as np

# 1-decimal test force RMSE (meV/A) from MACE training logs (Stage-Two SWA checkpoints)
LOGGED_1DEC = {
    0: {1: 21.3},
    1: {1: 15.9, 2: 14.6, 3: 15.5},
    2: {1: 13.8, 2: 14.0, 3: 15.0},
    3: {1: 14.8, 2: 15.0, 3: 15.0},
}

# Exact trainable parameter counts summed from saved ScaleShiftMACE checkpoints
PARAMS_128 = {0: 549_392, 1: 751_888, 2: 984_720, 3: 1_192_592}

WIDENED = {
    "L=0 (192 ch, 1,147,152 params)": (1_147_152, {2: 19.4, 3: 19.2}),
    "L=1 (156 ch, 1,065,432 params)": (1_065_432, {2: 15.1, 3: 15.1}),
    "L=2 (128 ch,   984,720 params)": (984_720,   {2: 14.0, 3: 15.0}),
}

TCRIT = {1: 12.706204736432095, 2: 4.302652729911275, 3: 3.182446305284263}


def mean(v: list[float]) -> float:
    return sum(v) / len(v)


def sd(v: list[float]) -> float:
    m = mean(v)
    return math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1))


def rmse(sq: np.ndarray) -> float:
    return float(np.sqrt(np.mean(sq) / 3.0) * 1000.0)


def main() -> None:
    cache_dir = (
        "data/oracle_cache"
        if os.path.exists("data/oracle_cache")
        else "repo_staging/data/oracle_cache"
    )
    raw_rmse = {
        L: {s: rmse(np.load(os.path.join(cache_dir, f"e_s{s}_L{L}.npy"))) for s in (1, 2, 3)}
        for L in (1, 2, 3)
    }

    print("=== TABLE 1: ANGULAR RESOLUTION VS. CHANNEL WIDTH (Seeds 2, 3; MACE Log 1-dec) ===")
    ref_p = 984_720
    for label, (n_p, vals) in WIDENED.items():
        pct = 100.0 * (n_p - ref_p) / ref_p
        print(f"  {label:<34} vs L=2: {pct:+5.1f}% | mean RMSE: {mean(list(vals.values())):.2f} meV/A")
    print(f"  [Unrounded array check on Seeds 2,3: L=2 (128ch) = "
          f"{mean([raw_rmse[2][2], raw_rmse[2][3]]):.2f} meV/A; "
          f"L=1 (128ch) = {mean([raw_rmse[1][2], raw_rmse[1][3]]):.2f} meV/A]")

    l1_128_s23 = mean([LOGGED_1DEC[1][2], LOGGED_1DEC[1][3]])
    l1_156_s23 = mean([15.1, 15.1])
    print(f"  Fixed-L width (paired s2,3) L=1 128->156ch: {l1_128_s23:.2f} -> {l1_156_s23:.2f} "
          f"({l1_156_s23 - l1_128_s23:+.2f} meV/A, {1_065_432 / 751_888:.2f}x params)")
    print(f"  Fixed-L width (unpaired s1 vs s2,3) L=0 128->192ch: 21.30 -> 19.30 "
          f"(-2.00 meV/A, {1_147_152 / 549_392:.2f}x params)")

    print("\n=== TABLE 2: THREE-SEED RESULTS & PAIRED GAP TESTS (Unrounded Arrays, 128 ch) ===")
    for L in (1, 2, 3):
        v = [raw_rmse[L][s] for s in (1, 2, 3)]
        seeds_str = ", ".join(f"{x:.2f}" for x in v)
        print(f"  L={L} ({PARAMS_128[L]:>9,} params): seeds=[{seeds_str}] | "
              f"mean={mean(v):.2f} | sd={sd(v):.2f}")

    for la, lb in itertools.combinations((1, 2, 3), 2):
        d = [raw_rmse[la][s] - raw_rmse[lb][s] for s in (1, 2, 3)]
        m, s = mean(d), sd(d)
        se = s / math.sqrt(len(d))
        tc = TCRIT[len(d) - 1]
        s1_gap = d[0]
        print(f"  L={la}->L={lb}: mean={m:+.2f}, 95% CI [{m - tc*se:+.2f}, {m + tc*se:+.2f}], "
              f"seed-1 gap={s1_gap:+.2f} ({abs(s1_gap / m):.1f}x mean)")


if __name__ == "__main__":
    main()
