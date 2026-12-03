"""Complex spherical harmonics and Wigner-D matrices, convention-controlled.

We implement Y_l^m directly from associated Legendre functions so we own every
sign and normalization, then obtain Wigner-D matrix elements from sympy's exact
quantum-spin rotation operator. The *defining* equivariance relation

        Y_l(R . r) = M^l(R) @ Y_l(r)

for the correct transform M (a Wigner-D up to a fixed convention) is verified
numerically in tests/test_equivariance.py. Nothing downstream should be trusted
until that test is green.

Conventions
-----------
- Spherical coords: theta = polar angle from +z in [0, pi], phi = azimuth in
  (-pi, pi] measured from +x toward +y.
- Order within a degree l: m = -l, -l+1, ..., +l, stored at index (l + m).
- Condon-Shortley phase is carried by scipy.special.lpmv for m >= 0; negative m
  uses  Y_l^{-m} = (-1)^m conj(Y_l^m).
- Wigner-D from sympy uses the ZYZ intrinsic Euler convention; we extract the
  matching angles with scipy. The test discovers and pins the exact relation
  (which of {D(R), D(R^T)} and {M, M^T, conj M, M^dagger} closes the identity)
  so we never hand-wave the convention.
"""

from __future__ import annotations

from math import factorial

import numpy as np
from scipy.special import lpmv
from scipy.spatial.transform import Rotation
from sympy.physics.quantum.spin import Rotation as SymRotation


def xyz_to_angles(xyz: np.ndarray) -> tuple[float, float]:
    """Return (theta_polar, phi_azimuth) for a 3-vector. Norm need not be 1."""
    x, y, z = xyz
    r = float(np.linalg.norm(xyz))
    if r == 0.0:
        raise ValueError("zero vector has no direction")
    theta = float(np.arccos(np.clip(z / r, -1.0, 1.0)))
    phi = float(np.arctan2(y, x))
    return theta, phi


def ylm_vector(l: int, xyz: np.ndarray) -> np.ndarray:
    """Complex spherical harmonics Y_l^m(direction of xyz), m = -l..l.

    Returns a length-(2l+1) complex array indexed by (l + m).
    """
    theta, phi = xyz_to_angles(np.asarray(xyz, dtype=float))
    ct = np.cos(theta)
    out = np.zeros(2 * l + 1, dtype=complex)
    for m in range(0, l + 1):
        legendre = lpmv(m, l, ct)  # carries Condon-Shortley (-1)^m
        norm = np.sqrt((2 * l + 1) / (4 * np.pi)
                       * factorial(l - m) / factorial(l + m))
        y_pos = norm * legendre * np.exp(1j * m * phi)
        out[l + m] = y_pos
        if m > 0:
            out[l - m] = ((-1) ** m) * np.conjugate(y_pos)
    return out


def wigner_D(l: int, R: np.ndarray) -> np.ndarray:
    """Exact complex Wigner-D matrix of degree l for rotation matrix R.

    Element [i, j] = D^l_{m, m'}(R) with m = i - l, m' = j - l, using sympy's
    exact rotation operator evaluated at the ZYZ-intrinsic Euler angles of R.
    """
    alpha, beta, gamma = Rotation.from_matrix(np.asarray(R, dtype=float)).as_euler("ZYZ")
    ms = range(-l, l + 1)
    D = np.zeros((2 * l + 1, 2 * l + 1), dtype=complex)
    for i, m in enumerate(ms):
        for j, mp in enumerate(ms):
            val = SymRotation.D(l, m, mp, alpha, beta, gamma).doit()
            D[i, j] = complex(val.evalf())
    return D


def random_rotation(seed: int) -> np.ndarray:
    """A deterministic-by-seed 3x3 proper rotation matrix."""
    return Rotation.random(random_state=seed).as_matrix()
