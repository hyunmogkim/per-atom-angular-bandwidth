#!/usr/bin/env python3
"""Audit frame overlap and MD17 trajectory index proximity between 1k and 10k aspirin splits."""
from __future__ import annotations

import argparse
import bisect
import os
import numpy as np


def parse_first_atom_coords(xyz_path: str) -> list[tuple[float, float, float]]:
    coords = []
    with open(xyz_path) as f:
        while True:
            header = f.readline()
            if not header:
                break
            n_atoms = int(header.strip())
            f.readline()  # comment
            parts = f.readline().split()
            for _ in range(n_atoms - 1):
                f.readline()
            coords.append((round(float(parts[1]), 5), round(float(parts[2]), 5), round(float(parts[3]), 5)))
    return coords


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz", required=True, help="Path to rmd17_aspirin.npz")
    parser.add_argument("--data-dir", required=True, help="Directory containing aspirin*.xyz files")
    args = parser.parse_args()

    d = np.load(args.npz)
    R = d["coords"]
    old_idx = d["old_indices"]
    coord_to_pool = {
        (round(float(R[i, 0, 0]), 5), round(float(R[i, 0, 1]), 5), round(float(R[i, 0, 2]), 5)): i
        for i in range(len(R))
    }

    def map_xyz(name: str) -> list[int]:
        return [coord_to_pool[c] for c in parse_first_atom_coords(os.path.join(args.data_dir, name))]

    tr1 = map_xyz("aspirin_train.xyz")
    te1 = map_xyz("aspirin_test.xyz")
    tr10 = map_xyz("aspirin10k_train.xyz")
    va10 = map_xyz("aspirin10k_valid.xyz")
    te10 = map_xyz("aspirin10k_test.xyz")

    s_tr10, s_va10, s_te10 = set(tr10), set(va10), set(te10)
    in_tr10 = sum(1 for i in te1 if i in s_tr10)
    in_va10 = sum(1 for i in te1 if i in s_va10)
    in_te10 = sum(1 for i in te1 if i in s_te10)
    clean907 = [i for i in te1 if i not in s_tr10 and i not in s_va10]

    print(f"1k test ({len(te1)} frames): {in_tr10} in 10k train, {in_va10} in 10k valid, "
          f"{in_te10} in 10k test -> {len(clean907)} unseen by 10k train/valid.")

    for label, tr_pool in [("1k train (950)", tr1), ("10k train (9500)", tr10)]:
        ts = sorted(int(old_idx[i]) for i in tr_pool)
        dists = []
        for i in clean907:
            t = int(old_idx[i])
            pos = bisect.bisect_left(ts, t)
            best = min(abs(t - ts[p]) for p in (pos - 1, pos) if 0 <= p < len(ts))
            dists.append(best)
        dists.sort()
        med = dists[len(dists) // 2]
        le10 = sum(1 for x in dists if x <= 10)
        print(f"  {label}: median nearest old_indices distance = {med}, <=10 frames = {le10}/{len(clean907)}")


if __name__ == "__main__":
    main()
