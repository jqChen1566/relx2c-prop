"""Physical constants and Pauli matrices used across the package."""

import numpy as np
from pyscf import lib

BOHR_PER_ANG = 1.0 / 0.529177210903
# Pre-factor f in Feng et al. Eq.(10): F = f * G, G = r_K / r_K^3, f = 1/(2 c^2).
F_PREF = 0.5 / lib.param.LIGHT_SPEED ** 2

SX = np.array([[0, 1], [1, 0]], dtype=complex)
SY = np.array([[0, -1j], [1j, 0]], dtype=complex)
SZ = np.array([[1, 0], [0, -1]], dtype=complex)
PAULI = (SX, SY, SZ)
I2 = np.eye(2)
# Time-reversal spin matrix U_T = -i sigma_y (T = U_T K for spin-1/2)
UT = np.array([[0, -1], [1, 0]], dtype=complex)
