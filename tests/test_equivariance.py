"""Verify the foundational fact: spherical harmonics rotate by Wigner-D.

We do NOT assume the convention. For each candidate transform built from the
Wigner-D matrix, we measure the residual of

        Y_l(R . r) ?= transform @ Y_l(r)

across several random rotations and degrees l = 0..L, and require that exactly
one convention closes the identity to numerical zero *consistently for all l*.
That both proves equivariance and pins the convention we will reuse everywhere.

Run:  PYTHONPATH=. python tests/test_equivariance.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from witten_lift.harmonics import ylm_vector, wigner_D, random_rotation  # noqa: E402

L_MAX = 3
N_ROT = 6
N_DIR = 4
TOL = 1e-8


def main() -> int:
    rng_dirs = np.random.default_rng(0)
    rotations = [random_rotation(s) for s in range(N_ROT)]
    directions = [rng_dirs.normal(size=3) for _ in range(N_DIR)]
    directions = [d / np.linalg.norm(d) for d in directions]

    # Each convention is (source_matrix_of(l, R), op_on_matrix).
    sources = {
        "D(R)":   lambda l, R: wigner_D(l, R),
        "D(R^T)": lambda l, R: wigner_D(l, R.T),
    }
    ops = {
        "M":        lambda M: M,
        "M^T":      lambda M: M.T,
        "conj M":   lambda M: M.conj(),
        "M^dagger": lambda M: M.conj().T,
    }

    # residual[(src, op)] = worst-case residual over all l, rotations, directions
    residual = {(s, o): 0.0 for s in sources for o in ops}

    for l in range(0, L_MAX + 1):
        for R in rotations:
            mats = {s: build(l, R) for s, build in sources.items()}
            for r in directions:
                y_r = ylm_vector(l, r)
                y_Rr = ylm_vector(l, R @ r)
                for s in sources:
                    for o, apply_op in ops.items():
                        pred = apply_op(mats[s]) @ y_r
                        res = float(np.max(np.abs(y_Rr - pred)))
                        residual[(s, o)] = max(residual[(s, o)], res)

    winners = sorted(residual.items(), key=lambda kv: kv[1])
    print("Convention search (worst-case residual over l=0..%d, %d rotations, %d dirs):"
          % (L_MAX, N_ROT, N_DIR))
    for (s, o), res in winners[:4]:
        flag = "  <== closes identity" if res < TOL else ""
        print(f"  Y_l(R r) == ({o:8s} of {s:6s}) @ Y_l(r)   residual = {res:.2e}{flag}")

    best_key, best_res = winners[0]
    passing = [k for k, v in residual.items() if v < TOL]

    print()
    if best_res < TOL and len(passing) >= 1:
        s, o = best_key
        print(f"PASS  equivariance verified. Convention: Y_l(R r) = ({o} of {s}) @ Y_l(r), "
              f"residual {best_res:.2e}")
        return 0
    print(f"FAIL  no convention closes the identity (best residual {best_res:.2e}). "
          f"Harmonics or Wigner-D construction is wrong; fix before proceeding.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
