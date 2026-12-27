import numpy as np
import pytest
from pyscf import dft, gto, scf
from pyscf.dft.gen_grid import Grids

from relx2c_prop.integrals import nuclear_efg_zz
from relx2c_prop.property_grad import efg_vzz_raw_operators
from relx2c_prop.uks_grad import (
    uks_x2c_cpks_efg_vzz_property_gradient,
    uks_x2c_fock_derivatives,
    uks_xc_potential_derivatives,
)

COORDS = np.array([
    [0.0, 0.0, 0.0],
    [1.43, 1.108, 0.0],
    [-1.43, 1.108, 0.0],
])


def _mol(coords, spin=2):
    mol = gto.M(
        atom=[("O", coords[0]), ("H", coords[1]), ("H", coords[2])],
        basis="sto-3g", unit="Bohr", spin=spin, verbose=0,
    )
    mol.max_memory = 300
    return mol


def _mf(mol, xc, dm0=None, kernel=True,
        conv_tol=1e-13, conv_tol_grad=1e-9):
    mf = dft.UKS(mol).x2c()
    mf.xc = xc
    mf.max_memory = 300
    mf.conv_tol = conv_tol
    mf.conv_tol_grad = conv_tol_grad
    mf.max_cycle = 250
    mf.verbose = 0
    if kernel:
        mf.kernel(dm0=dm0)
        assert mf.converged
    return mf


def _W0_anraw(mol, mf):
    xmol = mf.with_x2c.get_xmol(mol)[0]
    wll, wss = efg_vzz_raw_operators(xmol, 0)
    O = mf.with_x2c.picture_change(even_operator=(wll, wss))
    return 0.5 * (O + O.T)


def _total_efg(mol, mf, P):
    return float(np.einsum("ij,ji->", _W0_anraw(mol, mf), P[0] + P[1])) \
        + nuclear_efg_zz(mol, 0)


def _fock_at(mol, xc, P0, grids):
    mf = _mf(mol, xc, kernel=False)
    ni = mf._numint
    _, _, vxc = ni.nr_uks(mol, grids, xc, P0, max_memory=300)
    omega, alpha, hyb = ni.rsh_and_hybrid_coeff(xc, spin=mol.spin)
    vj_tot = scf.hf.get_jk(mol, P0[0] + P0[1])[0]
    out = np.empty((2, mol.nao, mol.nao))
    for s in range(2):
        vk = scf.hf.get_jk(mol, P0[s])[1]
        if omega == 0:
            vk_eff = hyb * vk
        else:
            vk_lr = scf.hf.get_jk(mol, P0[s], omega=omega)[1]
            vk_eff = alpha * vk_lr + hyb * (vk - vk_lr)
        out[s] = mf.get_hcore(mol) + vj_tot - vk_eff + vxc[s]
    return out


@pytest.mark.parametrize("xc", ["svwn", "cam-b3lyp", "scan"])
def test_uks_xc_potential_derivatives_vs_fd(xc):
    mol0 = _mol(COORDS)
    mf0 = _mf(mol0, xc, kernel=True)
    P0 = mf0.make_rdm1()
    grids0 = mf0.grids
    ni = mf0._numint
    d_ana = uks_xc_potential_derivatives(mol0, mf0, P0, grids=grids0)
    h = 1e-4
    fd = np.zeros_like(d_ana)
    for ia in range(3):
        for ic in range(3):
            cp = COORDS.copy(); cm = COORDS.copy()
            cp[ia, ic] += h; cm[ia, ic] -= h
            mp = _mol(cp); mm = _mol(cm)
            gp = Grids(mp); gp.build(with_non0tab=True)
            gm = Grids(mm); gm.build(with_non0tab=True)
            _, _, vp = ni.nr_uks(mp, gp, xc, P0, max_memory=300)
            _, _, vm = ni.nr_uks(mm, gm, xc, P0, max_memory=300)
            fd[:, ia, ic] = (vp - vm) / (2 * h)
    assert np.max(np.abs(d_ana - fd)) / np.max(np.abs(fd)) < 1e-6


def test_uks_fock_derivative_vs_fd():
    mol0 = _mol(COORDS)
    mf0 = _mf(mol0, "pbe0", kernel=True)
    P0 = mf0.make_rdm1()
    h1, s1 = uks_x2c_fock_derivatives(mol0, mf0, P0=P0)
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
            Fp = _fock_at(mp, "pbe0", P0, gp)
            Fm = _fock_at(mm, "pbe0", P0, gm)
            h1_fd[:, ia, ic] = (Fp - Fm) / (2 * h)
            s1_fd[ia, ic] = (mp.intor("int1e_ovlp") - mm.intor("int1e_ovlp")) / (2 * h)
    assert np.max(np.abs(h1 - h1_fd)) < 1e-5
    assert np.max(np.abs(s1 - s1_fd)) < 1e-8


@pytest.mark.parametrize("xc", ["pbe0", "scan"])
def test_uks_cpks_efg_property_gradient_vs_fd(xc):
    atom_ids = [0]
    mol0 = _mol(COORDS)
    mf0 = _mf(mol0, xc, kernel=True, conv_tol=1e-14, conv_tol_grad=1e-10)
    P0 = mf0.make_rdm1()
    h1, s1 = uks_x2c_fock_derivatives(
        mol0, mf0, P0=P0, atom_ids=atom_ids)
    g_ana, W0, W1, P1s = uks_x2c_cpks_efg_vzz_property_gradient(
        mol0, mf0, atom_idx=0, P0=P0, atom_ids=atom_ids,
        h1s=h1, s1s=s1)
    q0 = float(np.einsum("ij,ji->", W0, P0[0] + P0[1])) + nuclear_efg_zz(mol0, 0)
    h = 1e-4
    g_fd = np.zeros_like(g_ana)
    for ic in range(3):
        cp = COORDS.copy(); cm = COORDS.copy()
        cp[0, ic] += h; cm[0, ic] -= h
        mp = _mol(cp); mm = _mol(cm)
        mfp = _mf(mp, xc, dm0=P0, conv_tol=1e-14, conv_tol_grad=1e-10)
        mfm = _mf(mm, xc, dm0=P0, conv_tol=1e-14, conv_tol_grad=1e-10)
        qp = _total_efg(mp, mfp, mfp.make_rdm1())
        qm = _total_efg(mm, mfm, mfm.make_rdm1())
        g_fd[0, ic] = (qp - qm) / (2 * h)
    assert abs(q0 - _total_efg(mol0, mf0, P0)) < 1e-12
    err = g_ana - g_fd
    assert np.max(np.abs(err)) < 3e-6
    mask = np.abs(g_fd) > 1e-4
    if np.any(mask):
        assert np.max(np.abs(err[mask] / g_fd[mask])) < 1e-3
