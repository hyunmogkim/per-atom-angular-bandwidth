"""Verify the adaptive-bandwidth gate is (a) equivariant and (b) genuinely adaptive.

Equivariance test: gating must commute with rotation,
    rotate(gate(f)) == gate(rotate(f))
to machine precision, where each degree-l block rotates by the Wigner-D matrix
verified in tests/test_equivariance.py. We use double precision (complex128) so
the tolerance is tight (~1e-12), not single-precision slop.

Adaptivity test: the gates must (i) be invariant under rotation of the input,
and (ii) actually change with the input (otherwise it is not allocating).

Run:  PYTHONPATH=. python tests/test_adaptive_bandwidth.py
"""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from witten_lift.harmonics import wigner_D, random_rotation       # noqa: E402
from witten_lift.adaptive_bandwidth import AdaptiveBandwidthGate   # noqa: E402

IRREPS = [(0, 4), (1, 4), (2, 4), (3, 4)]
B = 3
TOL = 1e-11


def rot_matrices(R):
    """Per-degree feature-rotation matrices, matching the verified convention
    Y_l(R r) = conj(D^l(R)) Y_l(r). Any unitary M works for the gate proof; we
    use the principled one. Returned as complex128 torch tensors keyed by l."""
    mats = {}
    for l, _ in IRREPS:
        mats[l] = torch.tensor(np.conjugate(wigner_D(l, R)), dtype=torch.complex128)
    return mats


def rotate_feature(feature, mats):
    return [torch.einsum("mn,bnc->bmc", mats[l], blk)
            for (l, _), blk in zip(IRREPS, feature)]


def rand_feature(rng):
    return [torch.tensor(rng.normal(size=(B, 2 * l + 1, c))
                         + 1j * rng.normal(size=(B, 2 * l + 1, c)),
                         dtype=torch.complex128)
            for l, c in IRREPS]


def block_max_diff(a, b):
    return max(float(torch.max(torch.abs(x - y))) for x, y in zip(a, b))


def main() -> int:
    torch.manual_seed(0)
    rng = np.random.default_rng(0)

    gate = AdaptiveBandwidthGate(IRREPS).double().eval()

    # --- sanity: rotation matrices are unitary (norm-preserving) ---
    R = random_rotation(7)
    mats = rot_matrices(R)
    unit_err = max(float(torch.max(torch.abs(
        M.conj().T @ M - torch.eye(M.shape[0], dtype=torch.complex128))))
        for M in mats.values())

    f = rand_feature(rng)

    # --- equivariance: rotate(gate(f)) == gate(rotate(f)) ---
    gated_f, gates_f, budget = gate(f)
    f_rot = rotate_feature(f, mats)
    gated_frot, gates_frot, _ = gate(f_rot)
    rotate_then = rotate_feature(gated_f, mats)
    equiv_res = block_max_diff(rotate_then, gated_frot)

    # --- gates invariant under input rotation ---
    gate_inv_res = block_max_diff(gates_f, gates_frot)

    # --- adaptivity: a different input yields different gates ---
    f2 = rand_feature(rng)
    _, gates_f2, _ = gate(f2)
    gate_spread = block_max_diff(gates_f, gates_f2)

    print(f"rotation unitarity error          : {unit_err:.2e}")
    print(f"equivariance residual (rot∘gate vs gate∘rot): {equiv_res:.2e}"
          + ("  <== commutes" if equiv_res < TOL else ""))
    print(f"gate rotation-invariance residual : {gate_inv_res:.2e}")
    print(f"gate input-sensitivity (should be >0): {gate_spread:.2e}")
    print(f"sample gates per degree (input 1, item 0):")
    for (l, _), g in zip(IRREPS, gates_f):
        print(f"    l={l}: {np.array2string(g[0].detach().numpy(), precision=3)}")
    print(f"budget proxy (sum_l (2l+1)*mean gate): {float(budget):.3f}")

    ok = (equiv_res < TOL and gate_inv_res < TOL and gate_spread > 1e-6
          and unit_err < TOL)
    print()
    if ok:
        print(f"PASS  gate is equivariant (residual {equiv_res:.2e}) and adaptive "
              f"(input-sensitivity {gate_spread:.2e}).")
        return 0
    print("FAIL  see residuals above.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
