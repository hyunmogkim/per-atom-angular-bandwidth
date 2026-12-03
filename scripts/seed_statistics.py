#!/usr/bin/env python3
"""Reproduce Tables 1 and 2 (width vs. L comparisons and 3-seed paired t-intervals)."""

from __future__ import annotations

import itertools
import math

# Test force RMSE (meV/A), Stage-Two SWA checkpoints on rMD17 aspirin 1k split-01
RESULTS = {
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

TCRIT = {1: 12.706, 2: 4.303, 3: 3.182}


def mean(v: list[float]) -> float:
    return sum(v) / len(v)


def sd(v: list[float]) -> float:
    m = mean(v)
    return math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1))


def main() -> None:
    print("=== TABLE 1: ANGULAR RESOLUTION VS. CHANNEL WIDTH (Seeds 2, 3) ===")
    ref_p = 984_720
    for label, (n_p, vals) in WIDENED.items():
        pct = 100.0 * (n_p - ref_p) / ref_p
        print(f"  {label:<34} vs L=2: {pct:+5.1f}% | mean RMSE: {mean(list(vals.values())):.2f} meV/A")

    l1_128_s23 = mean([RESULTS[1][2], RESULTS[1][3]])
    l1_156_s23 = mean([15.1, 15.1])
    print(f"  Fixed-L width (paired s2,3) L=1 128->156ch: {l1_128_s23:.2f} -> {l1_156_s23:.2f} "
          f"({l1_156_s23 - l1_128_s23:+.2f} meV/A, {1_065_432 / 751_888:.2f}x params)")
    print(f"  Fixed-L width (unpaired s1 vs s2,3) L=0 128->192ch: 21.30 -> 19.30 "
          f"(-2.00 meV/A, {1_147_152 / 549_392:.2f}x params)")

    print("\n=== TABLE 2: THREE-SEED RESULTS & PAIRED GAP TESTS (128 channels) ===")
    for L in (1, 2, 3):
        v = [RESULTS[L][s] for s in (1, 2, 3)]
        print(f"  L={L} ({PARAMS_128[L]:>9,} params): seeds={v} | mean={mean(v):.2f} | sd={sd(v):.2f}")

    for la, lb in itertools.combinations((1, 2, 3), 2):
        d = [RESULTS[la][s] - RESULTS[lb][s] for s in (1, 2, 3)]
        m, s = mean(d), sd(d)
        se = s / math.sqrt(len(d))
        tc = TCRIT[len(d) - 1]
        s1_gap = RESULTS[la][1] - RESULTS[lb][1]
        print(f"  L={la}->L={lb}: mean={m:+.2f}, 95% CI [{m - tc*se:+.2f}, {m + tc*se:+.2f}], "
              f"seed-1 gap={s1_gap:+.1f} ({abs(s1_gap / m):.1f}x mean)")


if __name__ == "__main__":
    main()
