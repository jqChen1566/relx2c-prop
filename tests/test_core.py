import sys
import warnings

import numpy as np
import pytest
from pyscf import gto, scf

from relx2c_prop.constants import BOHR_PER_ANG, F_PREF, I2, PAULI, lib
from relx2c_prop.hyperfine import (
    adjugate,
    build_hyperfine_operators,
    kramers_doublet_tensor,
    kramers_hamiltonians,
    spin_orbital_ops,
    time_reversal_4c_matrices,
)
from relx2c_prop.integrals import (
    analytic_rinv_d2,
    analytic_ss_w,
    analytic_ss_vzz_derivative,
    fifth_order_ss_available,
    max_basis_exponent,
    second_origin_derivative,
    hyperfine_raw_blocks,
    nuclear_efg_zz,
    vzz_component,
)
from relx2c_prop.picture_change import manual_x2c_odd, x2c_picture_change_odd
from relx2c_prop.response import build_uhf
import relx2c_prop.integrals as integrals_mod


def _oh_sto3g():
    mol = gto.M(atom=[("O", [0, 0, 0]), ("H", [0, 0, 1.8329])],
                basis="sto-3g", unit="Bohr", spin=1, verbose=0)
    mf = scf.UHF(mol).x2c()
    mf.verbose = 0
    mf.kernel()
    return mol, mf


def test_hyperfine_identity_sto3g():
    mol, mf = _oh_sto3g()
    xmol, _ = mf.with_x2c.get_xmol(mol)
    D, C, M = hyperfine_raw_blocks(xmol, 0)
    S = D + D.transpose(0, 1, 3, 2)
    S_an = analytic_rinv_d2(xmol, 0)
    assert np.max(np.abs(S - S_an)) < 1e-10
    # Levi-Civita PSO tensor from D
    assert M.shape == (3, xmol.nao, xmol.nao)
    assert C.shape == (3, 3, xmol.nao, xmol.nao)


def test_manual_picture_change_matches_pyscf():
    mol, mf = _oh_sto3g()
    xmol, contr = mf.with_x2c.get_xmol(mol)
    D, C, M = hyperfine_raw_blocks(xmol, 0)
    ops = spin_orbital_ops(D, C, M)
    p = ops.pso_so  # (3, 2nx, 2nx)
    # GHF-X2C helper on spin-orbital basis
    mfg = scf.GHF(mol).x2c()
    mfg.verbose = 0
    mfg.kernel()
    pc = x2c_picture_change_odd(mfg, p)
    x = mfg.with_x2c.get_xmat()
    r = mfg.with_x2c._get_rmat(x)
    c2 = np.kron(np.eye(2), contr)
    manual = manual_x2c_odd(x, r, p, c2)
    assert np.max(np.abs(pc - manual)) < 1e-10


def test_adjugate_derivative_formula():
    rng = np.random.default_rng(7)
    n = 5
    A = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    A = 0.5 * (A - A.T)  # antisymmetric odd-size matrix is singular
    B = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    adj = adjugate(A)
    assert np.max(np.abs(adj @ A)) < 1e-12
    eps = 1e-6
    deriv = (np.linalg.det(A + eps * B) - np.linalg.det(A - eps * B)) / (2 * eps)
    expected = np.einsum("ij,ji->", adj, B)
    assert abs(deriv - expected) < 1e-8


def test_kramers_doublet_tensor_spin_half_reference():
    # One-electron/two-state Kramers doublet: C0=e1, C1=e2, overlap det=0.
    C0 = np.array([[1.0], [0.0]])
    C1 = np.array([[0.0], [1.0]])
    S = np.eye(2)
    ops = np.zeros((3, 2, 2), dtype=complex)
    ops[0] = np.array([[0.0, 1e-4], [1e-4, 0.0]])
    ops[1] = np.zeros((2, 2), dtype=complex)
    ops[2] = np.array([[2e-4, 0.0], [0.0, -2e-4]])
    res = kramers_doublet_tensor(ops, C0, C1, S)
    H, diag, info = kramers_hamiltonians(ops, C0, C1, S)
    A = res["A"]
    # H[u] = ops[u] for this two-state model
    expected = 2.0 * np.array([[np.einsum("ij,ji->", ops[u], ops[v]) for v in range(3)] for u in range(3)])
    assert np.max(np.abs(A - np.real(expected))) < 1e-15
    assert abs(A[0, 0] - 4e-8) < 1e-15
    assert abs(A[2, 2] - 1.6e-7) < 1e-15
    assert info["det_abs"] < 1e-15


def test_oh_uhf_x2c_hyperfine_regression():
    symbols = ["O", "H"]
    coords = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.97]]) * BOHR_PER_ANG
    mol, mf = build_uhf(coords, symbols, spin=1, basis="x2c-SVPall")
    ops = build_hyperfine_operators(mol, mf, 0)
    P = mf.make_rdm1()
    Pz = P[0] - P[1]
    q_zz = float(np.real(np.einsum("ij,ji->", ops["spin_pc"][2, 2], Pz)))
    assert abs(q_zz - 5.2592122662e-5) < 1e-9
    q_pso = complex(np.einsum("ij,ji->", ops["pso_pc"][2], P[0] + P[1]))
    assert abs(q_pso) < 1e-14
    assert abs(vzz_component(np.diag([-1.0, -1.0, 2.0])) - 2.0) < 1e-12
    assert abs(vzz_component(np.diag([1.0, 1.0, 2.0])) - 2.0 / 3.0) < 1e-12
    assert isinstance(nuclear_efg_zz(mol, 0), float)


def test_time_reversal_4c_matrices_small():
    mol = gto.M(atom=[("H", [0, 0, 0])], basis="sto-3g", verbose=0, spin=1)
    T, Usp, U4 = time_reversal_4c_matrices(mol)
    assert np.max(np.abs(T.conj().T @ T - np.eye(T.shape[1]))) < 1e-14
    assert np.max(np.abs(Usp @ Usp.conj() + np.eye(Usp.shape[0]))) < 1e-14
    assert U4.shape == (2 * Usp.shape[0], 2 * Usp.shape[0])


def test_analytic_ss_operator_sto3g():
    mol, mf = _oh_sto3g()
    xmol, _ = mf.with_x2c.get_xmol(mol)
    W_an = analytic_ss_w(xmol, 0)
    W_fd = second_origin_derivative(xmol, 0, "int1e_prinvp", h=1e-4)
    W_fd = 0.5 * (W_fd + W_fd.transpose(0, 1, 3, 2))
    assert np.max(np.abs(W_an - W_fd)) / np.max(np.abs(W_an)) < 1e-3


def test_analytic_ss_vzz_derivative_auto():
    mol = gto.M(atom="O 0 0 0; H 0 0 1.8; H 0 1.8 0",
                basis="sto-3g", verbose=0)
    if fifth_order_ss_available():
        d_auto, W_auto = analytic_ss_vzz_derivative(mol, 0, method="auto")
    else:
        with pytest.warns(RuntimeWarning, match="unavailable"):
            d_auto, W_auto = analytic_ss_vzz_derivative(mol, 0, method="auto")
    d_fd, W_fd = analytic_ss_vzz_derivative(
        mol, 0, method="origin_fd", h_origin=1e-4)
    assert np.max(np.abs(W_auto - W_fd)) == 0.0
    # Semi-analytic origin FD has O(h^2) error ~5e-7 relative here; if the
    # loaded libcint has the fifth-order integrals auto uses the exact path.
    rel = np.max(np.abs(d_auto - d_fd)) / max(np.max(np.abs(d_fd)), 1e-30)
    assert rel < 1e-5


def test_analytic_ss_auto_refuses_steep_fallback(monkeypatch):
    mol = gto.M(atom="H 0 0 0; H 0 0 0.7",
                basis={"H": [[0, [2.0e6, 1.0]]]}, verbose=0)
    assert max_basis_exponent(mol) >= 1.0e6
    monkeypatch.setattr(integrals_mod, "fifth_order_ss_available", lambda: False)
    with pytest.raises(RuntimeError, match="steep basis"):
        analytic_ss_vzz_derivative(mol, 0, method="auto")
    # Explicit override remains available for callers who accept DP origin FD.
    d_fd, W_fd = analytic_ss_vzz_derivative(
        mol, 0, method="origin_fd", h_origin=1e-4)
    assert d_fd.shape[0] == 2 and W_fd.ndim == 2


def test_bundled_fifth_order_loader():
    from relx2c_prop._native import load_fifth_order_libcint
    if sys.platform == "win32":
        assert load_fifth_order_libcint() is not None
        assert fifth_order_ss_available()
        mol = gto.M(atom="O 0 0 0; H 0 0 1.8; H 0 1.8 0",
                    basis="sto-3g", verbose=0)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            d_an, W_an = analytic_ss_vzz_derivative(mol, 0, method="auto")
        assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]
        d_fd, W_fd = analytic_ss_vzz_derivative(
            mol, 0, method="origin_fd", h_origin=1e-4)
        assert np.max(np.abs(d_an - d_fd)) / max(np.max(np.abs(d_fd)), 1e-30) < 1e-5
