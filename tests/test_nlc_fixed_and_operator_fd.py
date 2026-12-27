import numpy as np
import pytest
from pyscf import dft, gto
from pyscf.dft.gen_grid import Grids

from relx2c_prop.laplacian_mgga import (
    LaplacianNumInt,
    laplacian_xc_potential_derivatives,
)
from relx2c_prop.rks_grad import (
    rks_x2c_cpks_efg_vzz_property_gradient,
    rks_x2c_efg_vzz_operator_and_derivatives,
    rks_x2c_fock_derivatives,
    rks_xc_potential_derivatives,
    vnlc_potential_derivatives,
)
from relx2c_prop.rohf_grad import roks_x2c_fock_derivatives
from relx2c_prop.uks_grad import (
    uks_x2c_fock_derivatives,
    uks_xc_potential_derivatives,
)

COORDS = np.array([
    [0.0, 0.0, 0.0],
    [1.43, 1.108, 0.0],
    [-1.43, 1.108, 0.0],
])
HYB = "hyb_mgga_xc_b94_hyb"


def _mol(coords, spin=0):
    mol = gto.M(
        atom=[("O", coords[0]), ("H", coords[1]), ("H", coords[2])],
        basis="sto-3g", unit="Bohr", spin=spin, verbose=0)
    mol.max_memory = 300
    return mol


def _mf(mol, mode, xc, nlc="", level=1, dm0=None, kernel=True):
    cls = {"rks": dft.RKS, "uks": dft.UKS, "roks": dft.ROKS}[mode]
    mf = cls(mol).x2c()
    mf.xc = xc
    if nlc:
        mf.nlc = nlc
    mf.max_memory = 300
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-9
    mf.max_cycle = 300
    mf.verbose = 0
    mf.grids.level = level
    mf.nlcgrids.level = level
    if "mgga_xc_cc06" in xc:
        mf._numint = LaplacianNumInt()
    if kernel:
        mf.kernel(dm0=dm0)
        assert mf.converged
    return mf


def _grid(mol, level, non0tab=False):
    g = Grids(mol)
    g.level = level
    g.build(with_non0tab=non0tab)
    return g


@pytest.mark.parametrize("mode,spin", [("uks", 2), ("roks", 2)])
def test_nlc_fixed_grid_fock_derivative_vs_fd_uks_roks(mode, spin):
    xc = "wb97x-v"
    level = 0
    mol0 = _mol(COORDS, spin)
    mf0 = _mf(mol0, mode, xc, level=level)
    P0 = mf0.make_rdm1()
    ni = mf0._numint
    ref_g = _grid(mol0, level)
    ref_nlc = _grid(mol0, level)
    atom_ids = [0]
    if mode == "uks":
        ana_xc = uks_xc_potential_derivatives(
            mol0, mf0, P0, atom_ids=atom_ids, grid_response=False)
        h1, s1 = uks_x2c_fock_derivatives(
            mol0, mf0, P0=P0, atom_ids=atom_ids, grid_response=False)
    else:
        ana_xc = uks_xc_potential_derivatives(
            mol0, mf0, P0, atom_ids=atom_ids, grid_response=False)
        h1, s1 = roks_x2c_fock_derivatives(
            mol0, mf0, P0=P0, atom_ids=atom_ids, grid_response=False)
    h = 1e-4
    fd_xc = np.zeros_like(ana_xc)
    fd_fock = np.zeros_like(h1)
    for ic in range(3):
        cp = COORDS.copy(); cm = COORDS.copy()
        cp[0, ic] += h; cm[0, ic] -= h
        mp = _mol(cp, spin); mm = _mol(cm, spin)
        _, _, vp = ni.nr_uks(mp, ref_g, xc, P0)
        _, _, vm = ni.nr_uks(mm, ref_g, xc, P0)
        _, _, vnp = ni.nr_nlc_vxc(mp, ref_nlc, xc, P0[0] + P0[1],
                                  max_memory=300)
        _, _, vnm = ni.nr_nlc_vxc(mm, ref_nlc, xc, P0[0] + P0[1],
                                  max_memory=300)
        fd_xc[:, 0, ic] = (vp - vm) / (2 * h) + (vnp - vnm) / (2 * h)
        fp = _mf(mp, mode, xc, level=level, kernel=False)
        fm = _mf(mm, mode, xc, level=level, kernel=False)
        fp.grids = ref_g; fp.nlcgrids = ref_nlc
        fm.grids = ref_g; fm.nlcgrids = ref_nlc
        Fp = fp.get_hcore(mp) + fp.get_veff(mp, P0)
        Fm = fm.get_hcore(mm) + fm.get_veff(mm, P0)
        fd_fock[:, 0, ic] = (Fp - Fm) / (2 * h)
    assert np.max(np.abs(ana_xc - fd_xc)) < 5e-6
    assert np.max(np.abs(h1 - fd_fock)) < 5e-6
    assert np.max(np.abs(s1)) > 0.0


def test_laplacian_nlc_fixed_grid_rks_derivatives_vs_fd():
    xc = "mgga_xc_cc06"
    nlc = "vv10"
    level = 0
    mol0 = _mol(COORDS, 0)
    mf0 = _mf(mol0, "rks", xc, nlc=nlc, level=level)
    P0 = mf0.make_rdm1()
    ni = mf0._numint
    ref_g = _grid(mol0, level)
    ref_nlc = _grid(mol0, level)
    atom_ids = [0]
    ana_sem = laplacian_xc_potential_derivatives(
        mol0, mf0, P0, atom_ids=atom_ids, grid_response=False)
    ana_xc = rks_xc_potential_derivatives(
        mol0, mf0, P0, atom_ids=atom_ids, grid_response=False)
    ana_nlc = vnlc_potential_derivatives(
        mol0, mf0, P0, atom_ids=atom_ids, grid_response=False)
    h1, s1 = rks_x2c_fock_derivatives(
        mol0, mf0, P0=P0, atom_ids=atom_ids, grid_response=False)
    h = 1e-4
    fd_sem = np.zeros_like(ana_sem)
    fd_nlc = np.zeros_like(ana_nlc)
    fd_fock = np.zeros_like(h1)
    for ic in range(3):
        cp = COORDS.copy(); cm = COORDS.copy()
        cp[0, ic] += h; cm[0, ic] -= h
        mp = _mol(cp, 0); mm = _mol(cm, 0)
        _, _, vp = ni.nr_rks(mp, ref_g, xc, P0)
        _, _, vm = ni.nr_rks(mm, ref_g, xc, P0)
        fd_sem[0, ic] = (vp - vm) / (2 * h)
        _, _, vnp = ni.nr_nlc_vxc(mp, ref_nlc, nlc, P0, max_memory=300)
        _, _, vnm = ni.nr_nlc_vxc(mm, ref_nlc, nlc, P0, max_memory=300)
        fd_nlc[0, ic] = (vnp - vnm) / (2 * h)
        fp = _mf(mp, "rks", xc, nlc=nlc, level=level, kernel=False)
        fm = _mf(mm, "rks", xc, nlc=nlc, level=level, kernel=False)
        fp.grids = ref_g; fp.nlcgrids = ref_nlc
        fm.grids = ref_g; fm.nlcgrids = ref_nlc
        Fp = fp.get_hcore(mp) + fp.get_veff(mp, P0)
        Fm = fm.get_hcore(mm) + fm.get_veff(mm, P0)
        fd_fock[0, ic] = (Fp - Fm) / (2 * h)
    assert np.max(np.abs(ana_sem - fd_sem)) < 2e-6
    assert np.max(np.abs(ana_nlc - fd_nlc)) < 1e-7
    assert np.max(np.abs(ana_xc - (fd_sem + fd_nlc))) < 5e-6
    assert np.max(np.abs(h1 - fd_fock)) < 5e-6


def test_efg_operator_derivative_analytic_vs_operator_fd():
    mol0 = _mol(COORDS, 0)
    mf0 = dft.RKS(mol0).x2c()
    W0a, W1a = rks_x2c_efg_vzz_operator_and_derivatives(
        mol0, mf0, atom_idx=0, atom_ids=[0])
    W0f, W1f = rks_x2c_efg_vzz_operator_and_derivatives(
        mol0, mf0, atom_idx=0, atom_ids=[0],
        derivative_method="operator_fd", h_geom=1e-4)
    W0auto, W1auto = rks_x2c_efg_vzz_operator_and_derivatives(
        mol0, mf0, atom_idx=0, atom_ids=[0], derivative_method="auto")
    assert np.max(np.abs(W0a - W0f)) < 1e-10
    assert np.max(np.abs(W1a - W1f)) < 5e-6
    assert np.max(np.abs(W0auto - W0a)) < 1e-12
    assert np.max(np.abs(W1auto - W1a)) < 1e-10


def test_cpks_explicit_solver_parameters():
    mol0 = _mol(COORDS, 0)
    mf0 = _mf(mol0, "rks", "pbe0", level=1)
    P0 = mf0.make_rdm1()
    g1, W0, W1, P1 = rks_x2c_cpks_efg_vzz_property_gradient(
        mol0, mf0, atom_idx=0, P0=P0, atom_ids=[0])
    g2, _, _, P2 = rks_x2c_cpks_efg_vzz_property_gradient(
        mol0, mf0, atom_idx=0, P0=P0, atom_ids=[0],
        cpks_max_cycle=100, cpks_tol=1e-9)
    assert np.max(np.abs(g1 - g2)) < 1e-8
    assert np.max(np.abs(P1 - P2)) < 1e-9
