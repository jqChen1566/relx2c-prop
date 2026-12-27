"""Tests for analytic spin-free X2C-RKS derivatives and CPKS EFG gradients."""

import numpy as np
import pytest
from pyscf import dft, gto, scf
from pyscf.dft.gen_grid import Grids

from relx2c_prop.efg import efg_vzz_operator_scalar_pc
from relx2c_prop.integrals import nuclear_efg_zz
from relx2c_prop.property_grad import efg_vzz_raw_operators
from relx2c_prop.rks_grad import (
    rks_x2c_cpks_efg_vzz_property_gradient,
    rks_x2c_efg_vzz_operator_and_derivatives,
    rks_x2c_fock_derivatives,
)

COORDS = np.array([
    [0.0, 0.0, 0.0],
    [1.43, 1.108, 0.0],
    [-1.43, 1.108, 0.0],
])


def _mol(coords, basis="sto-3g"):
    mol = gto.M(
        atom=[("O", coords[0]), ("H", coords[1]), ("H", coords[2])],
        basis=basis, unit="Bohr", spin=0, verbose=0,
    )
    mol.max_memory = 300
    return mol


def _mf(mol, xc="pbe0", grid_obj=None, dm0=None, kernel=True,
        conv_tol=1e-13, conv_tol_grad=1e-9):
    mf = dft.RKS(mol).x2c()
    mf.xc = xc
    mf.max_memory = 300
    mf.conv_tol = conv_tol
    mf.conv_tol_grad = conv_tol_grad
    mf.max_cycle = 150
    mf.verbose = 0
    if grid_obj is not None:
        mf.grids = grid_obj
    if kernel:
        mf.kernel(dm0=dm0)
        assert mf.converged
    return mf


def _fock_at(mol, xc, P0, grids):
    mf = _mf(mol, xc, kernel=False)
    ni = mf._numint
    _, _, vxc = ni.nr_rks(mol, grids, xc, P0, max_memory=300)
    vj, vk = scf.hf.get_jk(mol, P0)
    _, _, hyb = ni.rsh_and_hybrid_coeff(xc, spin=mol.spin)
    return mf.get_hcore(mol) + vj - 0.5 * hyb * vk + vxc


def _W0_anraw(mol, mf, atom_idx=0):
    xmol = mf.with_x2c.get_xmol(mol)[0]
    wll, wss = efg_vzz_raw_operators(xmol, atom_idx)
    O = mf.with_x2c.picture_change(even_operator=(wll, wss))
    return 0.5 * (O + O.T)


@pytest.mark.parametrize("xc", ["pbe0", "b3lyp"])
def test_spin_free_x2c_fock_derivative_vs_finite_difference(xc):
    mol0 = _mol(COORDS)
    mf0 = _mf(mol0, xc, kernel=True)
    P0 = mf0.make_rdm1()
    h1, s1 = rks_x2c_fock_derivatives(mol0, mf0, P0=P0)
    h = 1e-4
    h1_fd = np.zeros_like(h1)
    s1_fd = np.zeros_like(s1)
    for ia in range(3):
        for ic in range(3):
            cp = COORDS.copy(); cm = COORDS.copy()
            cp[ia, ic] += h; cm[ia, ic] -= h
            mp = _mol(cp); mm = _mol(cm)
            gp = Grids(mp); gp.build(with_non0tab=True)
            gm = Grids(mm); gm.build(with_non0tab=True)
            Fp = _fock_at(mp, xc, P0, gp)
            Fm = _fock_at(mm, xc, P0, gm)
            h1_fd[ia, ic] = (Fp - Fm) / (2 * h)
            s1_fd[ia, ic] = (mp.intor("int1e_ovlp") - mm.intor("int1e_ovlp")) / (2 * h)
    assert np.max(np.abs(h1 - h1_fd)) < 1e-5
    assert np.max(np.abs(s1 - s1_fd)) < 1e-8


def test_spin_free_x2c_efg_operator_derivatives_vs_fd():
    mol0 = _mol(COORDS)
    mf0 = _mf(mol0, "pbe0", kernel=False)
    W0, W1 = rks_x2c_efg_vzz_operator_and_derivatives(mol0, mf0, atom_idx=0)
    W0_ref = efg_vzz_operator_scalar_pc(mol0, mf0, 0)
    assert np.max(np.abs(W0 - W0_ref)) < 1e-5
    h = 1e-4
    W1_fd = np.zeros_like(W1)
    for ia in range(3):
        for ic in range(3):
            cp = COORDS.copy(); cm = COORDS.copy()
            cp[ia, ic] += h; cm[ia, ic] -= h
            mp = _mol(cp); mm = _mol(cm)
            Wp = _W0_anraw(mp, _mf(mp, "pbe0", kernel=False))
            Wm = _W0_anraw(mm, _mf(mm, "pbe0", kernel=False))
            W1_fd[ia, ic] = (Wp - Wm) / (2 * h)
    assert np.max(np.abs(W1 - W1_fd)) / np.max(np.abs(W1_fd)) < 1e-6


@pytest.mark.parametrize("xc", ["pbe0", "b3lyp"])
def test_rks_cpks_efg_property_gradient_analytic_vs_fd(xc):
    mol0 = _mol(COORDS)
    mf0 = _mf(mol0, xc, kernel=True, conv_tol=1e-14, conv_tol_grad=1e-10)
    P0 = mf0.make_rdm1()
    g_ana, W0, W1, P1s = rks_x2c_cpks_efg_vzz_property_gradient(
        mol0, mf0, atom_idx=0, P0=P0)
    q0 = float(np.einsum("ij,ji->", W0, P0)) + nuclear_efg_zz(mol0, 0)
    h = 1e-4
    g_fd = np.zeros_like(g_ana)
    for ia in range(3):
        for ic in range(3):
            cp = COORDS.copy(); cm = COORDS.copy()
            cp[ia, ic] += h; cm[ia, ic] -= h
            mp = _mol(cp); mm = _mol(cm)
            mfp = _mf(mp, xc, dm0=P0, conv_tol=1e-14, conv_tol_grad=1e-10)
            mfm = _mf(mm, xc, dm0=P0, conv_tol=1e-14, conv_tol_grad=1e-10)
            qp = float(np.einsum("ij,ji->", _W0_anraw(mp, mfp),
                                 mfp.make_rdm1())) + nuclear_efg_zz(mp, 0)
            qm = float(np.einsum("ij,ji->", _W0_anraw(mm, mfm),
                                 mfm.make_rdm1())) + nuclear_efg_zz(mm, 0)
            g_fd[ia, ic] = (qp - qm) / (2 * h)
    assert abs(q0 - float(np.einsum("ij,ji->", _W0_anraw(mol0, mf0), P0))
               - nuclear_efg_zz(mol0, 0)) < 1e-12
    err = g_ana - g_fd
    assert np.max(np.abs(err)) < 2e-6
    mask = np.abs(g_fd) > 1e-4
    assert np.max(np.abs(err[mask] / g_fd[mask])) < 1e-5
