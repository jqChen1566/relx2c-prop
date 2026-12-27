import numpy as np
import pytest
from pyscf import dft, gto
from pyscf.dft.gen_grid import Grids

from relx2c_prop.integrals import nuclear_efg_zz
from relx2c_prop.laplacian_mgga import LaplacianNumInt
from relx2c_prop.property_grad import efg_vzz_raw_operators
from relx2c_prop.rks_grad import (
    rks_x2c_cpks_efg_vzz_property_gradient,
    rks_x2c_fock_derivatives,
    rks_xc_potential_derivatives,
    vnlc_potential_derivatives,
)
from relx2c_prop.uks_grad import uks_x2c_fock_derivatives

COORDS = np.array([
    [0.0, 0.0, 0.0],
    [1.43, 1.108, 0.0],
    [-1.43, 1.108, 0.0],
])


def _mol(coords, spin=0):
    mol = gto.M(
        atom=[("O", coords[0]), ("H", coords[1]), ("H", coords[2])],
        basis="sto-3g", unit="Bohr", spin=spin, verbose=0)
    mol.max_memory = 300
    return mol


def _mf(mol, xc, spin=0, dm0=None, level=0, kernel=True, nlc=""):
    mf = dft.RKS(mol).x2c() if spin == 0 else dft.UKS(mol).x2c()
    mf.xc = xc
    if nlc:
        mf.nlc = nlc
    if "cc06" in xc:
        mf._numint = LaplacianNumInt()
    mf.max_memory = 300
    mf.conv_tol = 1e-13
    mf.conv_tol_grad = 1e-8
    mf.max_cycle = 200
    mf.verbose = 0
    mf.grids.level = level
    mf.nlcgrids.level = level
    if kernel:
        mf.kernel(dm0=dm0)
        assert mf.converged
    return mf


def _fock_at(mol, xc, spin, P0, level=0):
    mf = _mf(mol, xc, spin=spin, level=level, kernel=False)
    mf.grids.build(with_non0tab=True)
    mf.nlcgrids.build(with_non0tab=True)
    return mf.get_hcore(mol) + mf.get_veff(mol, P0)


def _W0_anraw(mol, mf):
    xmol = mf.with_x2c.get_xmol(mol)[0]
    wll, wss = efg_vzz_raw_operators(xmol, 0)
    O = mf.with_x2c.picture_change(even_operator=(wll, wss))
    return 0.5 * (O + O.T)


@pytest.mark.parametrize("xc", ["wb97x-v", "wb97m-v"])
def test_nlc_rks_fock_derivative_vs_fd(xc):
    mol0 = _mol(COORDS, spin=0)
    mf0 = _mf(mol0, xc, spin=0)
    P0 = mf0.make_rdm1()
    h1, s1 = rks_x2c_fock_derivatives(mol0, mf0, P0=P0)
    h = 1e-4
    h1_fd = np.zeros_like(h1)
    s1_fd = np.zeros_like(s1)
    for ia in range(3):
        for ic in range(3):
            cp = COORDS.copy(); cm = COORDS.copy()
            cp[ia, ic] += h; cm[ia, ic] -= h
            mp = _mol(cp, spin=0); mm = _mol(cm, spin=0)
            Fp = _fock_at(mp, xc, 0, P0)
            Fm = _fock_at(mm, xc, 0, P0)
            h1_fd[ia, ic] = (Fp - Fm) / (2 * h)
            s1_fd[ia, ic] = (mp.intor("int1e_ovlp") - mm.intor("int1e_ovlp")) / (2 * h)
    assert np.max(np.abs(h1 - h1_fd)) < 5e-6
    assert np.max(np.abs(s1 - s1_fd)) < 1e-8


@pytest.mark.parametrize("xc", ["wb97x-v", "wb97m-v"])
def test_nlc_uks_fock_derivative_vs_fd(xc):
    mol0 = _mol(COORDS, spin=2)
    mf0 = _mf(mol0, xc, spin=2)
    P0 = mf0.make_rdm1()
    h1, s1 = uks_x2c_fock_derivatives(mol0, mf0, P0=P0)
    h = 1e-4
    h1_fd = np.zeros_like(h1)
    for ia in range(3):
        for ic in range(3):
            cp = COORDS.copy(); cm = COORDS.copy()
            cp[ia, ic] += h; cm[ia, ic] -= h
            mp = _mol(cp, spin=2); mm = _mol(cm, spin=2)
            Fp = _fock_at(mp, xc, 2, P0)
            Fm = _fock_at(mm, xc, 2, P0)
            h1_fd[:, ia, ic] = (Fp - Fm) / (2 * h)
    assert np.max(np.abs(h1 - h1_fd)) < 5e-6


def test_nlc_rks_cpks_efg_property_gradient_vs_fd():
    xc = "wb97x-v"
    atom_ids = [0]
    mol0 = _mol(COORDS, spin=0)
    mf0 = _mf(mol0, xc, spin=0)
    P0 = mf0.make_rdm1()
    g_ana, W0, W1, P1s = rks_x2c_cpks_efg_vzz_property_gradient(
        mol0, mf0, atom_idx=0, P0=P0, atom_ids=atom_ids)
    h = 1e-4
    g_fd = np.zeros_like(g_ana)
    p1_fd = np.zeros_like(P1s)
    for ic in range(3):
        cp = COORDS.copy(); cm = COORDS.copy()
        cp[0, ic] += h; cm[0, ic] -= h
        mp = _mol(cp, spin=0); mm = _mol(cm, spin=0)
        mfp = _mf(mp, xc, spin=0, dm0=P0)
        mfm = _mf(mm, xc, spin=0, dm0=P0)
        Pp = mfp.make_rdm1(); Pm = mfm.make_rdm1()
        qp = float(np.einsum("ij,ji", _W0_anraw(mp, mfp), Pp)) + nuclear_efg_zz(mp, 0)
        qm = float(np.einsum("ij,ji", _W0_anraw(mm, mfm), Pm)) + nuclear_efg_zz(mm, 0)
        g_fd[0, ic] = (qp - qm) / (2 * h)
        p1_fd[0, ic] = (Pp - Pm) / (2 * h)
    assert np.max(np.abs(g_ana - g_fd)) < 1.5e-3
    rel = [np.linalg.norm(P1s[0, ic] - p1_fd[0, ic]) / np.linalg.norm(p1_fd[0, ic])
           for ic in range(3)]
    assert max(rel) < 5e-3


def _fixed_grid(mol, level=0):
    g = Grids(mol)
    g.level = level
    g.build()
    return g


@pytest.mark.parametrize("xc,nlc", [("wb97x-v", ""),
                                    ("mgga_xc_cc06", "vv10")])
def test_nlc_fixed_grid_derivatives_vs_fd(xc, nlc):
    mol0 = _mol(COORDS, spin=0)
    mf0 = _mf(mol0, xc, spin=0, nlc=nlc)
    P0 = mf0.make_rdm1()
    ni = mf0._numint
    xc_code = xc if ni.is_nlc(xc) else nlc
    ref_g = _fixed_grid(mol0)
    ref_nlc = _fixed_grid(mol0)
    atom_ids = [0]
    ana_nlc = vnlc_potential_derivatives(
        mol0, mf0, P0, atom_ids=atom_ids, grid_response=False)
    ana_xc = rks_xc_potential_derivatives(
        mol0, mf0, P0, atom_ids=atom_ids, grid_response=False)
    h1, s1 = rks_x2c_fock_derivatives(
        mol0, mf0, P0=P0, atom_ids=atom_ids, grid_response=False)
    h = 1e-4
    fd_nlc = np.zeros_like(ana_nlc)
    fd_xc = np.zeros_like(ana_xc)
    fd_fock = np.zeros_like(h1)
    for ic in range(3):
        cp = COORDS.copy(); cm = COORDS.copy()
        cp[0, ic] += h; cm[0, ic] -= h
        mp = _mol(cp, spin=0); mm = _mol(cm, spin=0)
        _, _, vnp = ni.nr_nlc_vxc(mp, ref_nlc, xc_code, P0, max_memory=300)
        _, _, vnm = ni.nr_nlc_vxc(mm, ref_nlc, xc_code, P0, max_memory=300)
        fd_nlc[0, ic] = (vnp - vnm) / (2 * h)
        _, _, vxp = ni.nr_rks(mp, ref_g, xc, P0)
        _, _, vxm = ni.nr_rks(mm, ref_g, xc, P0)
        fd_xc[0, ic] = (vxp - vxm) / (2 * h) + fd_nlc[0, ic]
        fp = _mf(mp, xc, spin=0, kernel=False, nlc=nlc)
        fm = _mf(mm, xc, spin=0, kernel=False, nlc=nlc)
        fp.grids = ref_g; fp.nlcgrids = ref_nlc
        fm.grids = ref_g; fm.nlcgrids = ref_nlc
        Fp = fp.get_hcore(mp) + fp.get_veff(mp, P0)
        Fm = fm.get_hcore(mm) + fm.get_veff(mm, P0)
        fd_fock[0, ic] = (Fp - Fm) / (2 * h)
    assert np.max(np.abs(ana_nlc - fd_nlc)) < 1e-7
    assert np.max(np.abs(ana_xc - fd_xc)) < 5e-6
    assert np.max(np.abs(h1 - fd_fock)) < 5e-6
    assert np.max(np.abs(s1)) > 0.0
