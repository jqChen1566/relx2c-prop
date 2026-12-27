import numpy as np
import pytest
from pyscf import dft, gto, scf

from relx2c_prop.integrals import nuclear_efg_zz
from relx2c_prop.property_grad import efg_vzz_raw_operators
from relx2c_prop.rohf_grad import (
    rohf_x2c_cpks_efg_vzz_property_gradient,
    rohf_x2c_fock_derivatives,
    roks_x2c_cpks_efg_vzz_property_gradient,
    roks_x2c_fock_derivatives,
)

COORDS = np.array([
    [0.0, 0.0, 0.0],
    [1.43, 1.108, 0.0],
    [-1.43, 1.108, 0.0],
])


def _mol(coords, spin=2):
    mol = gto.M(
        atom=[("O", coords[0]), ("H", coords[1]), ("H", coords[2])],
        basis="sto-3g", unit="Bohr", spin=spin, verbose=0)
    mol.max_memory = 300
    return mol


def _mf(mol, mode, xc=None, dm0=None, level=3, kernel=True):
    if mode == "rohf":
        mf = scf.ROHF(mol).x2c()
    else:
        mf = dft.ROKS(mol).x2c()
        mf.xc = xc
        mf.grids.level = level
        mf.nlcgrids.level = level
    mf.max_memory = 300
    mf.conv_tol = 1e-13
    mf.conv_tol_grad = 1e-8
    mf.max_cycle = 200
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
    return float(np.einsum("ij,ji", _W0_anraw(mol, mf), P[0] + P[1])) \
        + nuclear_efg_zz(mol, 0)


def _fock_at(mol, mode, xc, P0, level=3):
    mf = _mf(mol, mode, xc, level=level, kernel=False)
    if mode == "roks":
        mf.grids.build(with_non0tab=True)
        mf.nlcgrids.build(with_non0tab=True)
    return mf.get_hcore(mol) + mf.get_veff(mol, P0)


def test_rohf_fock_derivatives_vs_fd():
    mol0 = _mol(COORDS)
    mf0 = _mf(mol0, "rohf")
    P0 = mf0.make_rdm1()
    h1, s1 = rohf_x2c_fock_derivatives(mol0, mf0, P0=P0)
    h = 1e-4
    h1_fd = np.zeros_like(h1)
    s1_fd = np.zeros_like(s1)
    for ia in range(3):
        for ic in range(3):
            cp = COORDS.copy(); cm = COORDS.copy()
            cp[ia, ic] += h; cm[ia, ic] -= h
            mp = _mol(cp); mm = _mol(cm)
            Fp = _fock_at(mp, "rohf", None, P0)
            Fm = _fock_at(mm, "rohf", None, P0)
            h1_fd[:, ia, ic] = (Fp - Fm) / (2 * h)
            s1_fd[ia, ic] = (mp.intor("int1e_ovlp") - mm.intor("int1e_ovlp")) / (2 * h)
    assert np.max(np.abs(h1 - h1_fd)) < 1e-5
    assert np.max(np.abs(s1 - s1_fd)) < 1e-8


@pytest.mark.parametrize("xc,level", [
    ("pbe0", 3), ("cam-b3lyp", 3), ("scan", 3), ("wb97x-v", 0),
])
def test_roks_fock_derivatives_vs_fd(xc, level):
    mol0 = _mol(COORDS)
    mf0 = _mf(mol0, "roks", xc, level=level)
    P0 = mf0.make_rdm1()
    h1, s1 = roks_x2c_fock_derivatives(mol0, mf0, P0=P0)
    h = 1e-4
    h1_fd = np.zeros_like(h1)
    for ia in range(3):
        for ic in range(3):
            cp = COORDS.copy(); cm = COORDS.copy()
            cp[ia, ic] += h; cm[ia, ic] -= h
            mp = _mol(cp); mm = _mol(cm)
            Fp = _fock_at(mp, "roks", xc, P0, level)
            Fm = _fock_at(mm, "roks", xc, P0, level)
            h1_fd[:, ia, ic] = (Fp - Fm) / (2 * h)
    assert np.max(np.abs(h1 - h1_fd)) < 5e-6


def test_rohf_cpks_efg_property_gradient_vs_fd():
    atom_ids = [0]
    mol0 = _mol(COORDS)
    mf0 = _mf(mol0, "rohf")
    P0 = mf0.make_rdm1()
    h1, s1 = rohf_x2c_fock_derivatives(mol0, mf0, P0=P0, atom_ids=atom_ids)
    g_ana, W0, W1, P1s = rohf_x2c_cpks_efg_vzz_property_gradient(
        mol0, mf0, atom_idx=0, P0=P0, atom_ids=atom_ids, h1s=h1, s1s=s1)
    h = 1e-4
    g_fd = np.zeros_like(g_ana)
    p1_fd = np.zeros_like(P1s)
    for ic in range(3):
        cp = COORDS.copy(); cm = COORDS.copy()
        cp[0, ic] += h; cm[0, ic] -= h
        mp = _mol(cp); mm = _mol(cm)
        mfp = _mf(mp, "rohf", dm0=P0); mfm = _mf(mm, "rohf", dm0=P0)
        Pp = mfp.make_rdm1(); Pm = mfm.make_rdm1()
        g_fd[0, ic] = (_total_efg(mp, mfp, Pp) - _total_efg(mm, mfm, Pm)) / (2 * h)
        p1_fd[0, ic] = ((Pp[0] + Pp[1]) - (Pm[0] + Pm[1])) / (2 * h)
    assert np.max(np.abs(g_ana - g_fd)) < 3e-6
    rel = [np.linalg.norm(P1s[0, ic] - p1_fd[0, ic]) / np.linalg.norm(p1_fd[0, ic])
           for ic in range(3)]
    assert max(rel) < 2e-4


@pytest.mark.parametrize("xc,level,abs_tol", [
    ("pbe0", 3, 5e-6),
    ("cam-b3lyp", 1, 2e-4),
    ("scan", 1, 3e-4),
    ("wb97x-v", 0, 2e-3),
])
def test_roks_cpks_efg_property_gradient_vs_fd(xc, level, abs_tol):
    atom_ids = [0]
    mol0 = _mol(COORDS)
    mf0 = _mf(mol0, "roks", xc, level=level)
    P0 = mf0.make_rdm1()
    h1, s1 = roks_x2c_fock_derivatives(mol0, mf0, P0=P0, atom_ids=atom_ids)
    g_ana, W0, W1, P1s = roks_x2c_cpks_efg_vzz_property_gradient(
        mol0, mf0, atom_idx=0, P0=P0, atom_ids=atom_ids, h1s=h1, s1s=s1)
    h = 1e-4
    g_fd = np.zeros_like(g_ana)
    p1_fd = np.zeros_like(P1s)
    for ic in range(3):
        cp = COORDS.copy(); cm = COORDS.copy()
        cp[0, ic] += h; cm[0, ic] -= h
        mp = _mol(cp); mm = _mol(cm)
        mfp = _mf(mp, "roks", xc, dm0=P0, level=level)
        mfm = _mf(mm, "roks", xc, dm0=P0, level=level)
        Pp = mfp.make_rdm1(); Pm = mfm.make_rdm1()
        g_fd[0, ic] = (_total_efg(mp, mfp, Pp) - _total_efg(mm, mfm, Pm)) / (2 * h)
        p1_fd[0, ic] = ((Pp[0] + Pp[1]) - (Pm[0] + Pm[1])) / (2 * h)
    assert np.max(np.abs(g_ana - g_fd)) < abs_tol
    rel = [np.linalg.norm(P1s[0, ic] - p1_fd[0, ic]) / np.linalg.norm(p1_fd[0, ic])
           for ic in range(3)]
    assert max(rel) < 5e-3
