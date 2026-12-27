"""Tests for analytic GHF-X2C derivatives and static CPHF responses (H2O)."""

import numpy as np
import pytest
from pyscf import gto, scf

from relx2c_prop.constants import BOHR_PER_ANG
from relx2c_prop.hyperfine import build_hyperfine_spin_orbital
from relx2c_prop.integrals import nuclear_efg_zz
from relx2c_prop.property_grad import (
    efg_vzz_operator_and_derivatives,
    efg_vzz_operator_value,
    ghf_x2c_efg_vzz_property_gradient,
    ghf_x2c_xr_derivatives,
    hyperfine_operator_and_derivatives,
    hyperfine_operator_value,
)
from relx2c_prop.response import (
    ghf_cphf_hessian,
    ghf_cphf_responses,
    ghf_x2c_geometry_cphf_responses,
)
from relx2c_prop.x2c_grad import (
    ghf_veff_derivatives,
    ghf_x2c_energy_gradient,
    ghf_x2c_fock_derivatives,
    ghf_x2c_hcore_derivatives,
    ghf_x2c_overlap_derivatives,
)

SYMBOLS = ["O", "H", "H"]
COORDS = np.array([
    [0.02, 0.01, 0.0],
    [0.76, 0.59, 0.05],
    [-0.74, 0.58, -0.04],
]) * BOHR_PER_ANG


def _build_ghf_x2c(coords, kernel=True):
    mol = gto.M(
        atom=[(SYMBOLS[i], coords[i]) for i in range(len(SYMBOLS))],
        basis="x2c-SVPall", unit="Bohr", spin=0, verbose=0,
    )
    mol.max_memory = 500
    mf = scf.GHF(mol).x2c()
    mf.max_memory = 500
    mf.verbose = 0
    mf.conv_tol = 1e-12
    mf.max_cycle = 200
    mf.diis_space = 20
    if kernel:
        mf.kernel()
    return mol, mf


@pytest.fixture(scope="module")
def h2o_ref():
    mol, mf = _build_ghf_x2c(COORDS, kernel=True)
    assert mf.converged
    return mol, mf, mf.make_rdm1()


def test_ghf_x2c_derivatives_vs_finite_difference(h2o_ref):
    mol, mf, P0 = h2o_ref
    ia, ic, h = 1, 1, 1e-3
    hc1 = ghf_x2c_hcore_derivatives(mol, atom_ids=[ia])
    v1 = ghf_veff_derivatives(mol, P0, atom_ids=[ia])
    s1 = ghf_x2c_overlap_derivatives(mol, atom_ids=[ia])
    cp = COORDS.copy(); cm = COORDS.copy()
    cp[ia, ic] += h; cm[ia, ic] -= h
    mp, mfp = _build_ghf_x2c(cp, kernel=False)
    mm, mfm = _build_ghf_x2c(cm, kernel=False)
    fd_h = (mfp.get_hcore() - mfm.get_hcore()) / (2 * h)
    fd_s = (mfp.get_ovlp() - mfm.get_ovlp()) / (2 * h)
    fd_v = (mfp.get_veff(mp, P0) - mfm.get_veff(mm, P0)) / (2 * h)
    assert np.max(np.abs(hc1[0, ic] - fd_h)) < 1e-4
    assert np.max(np.abs(v1[0, ic] - fd_v)) < 1e-4
    assert np.max(np.abs(s1[0, ic] - fd_s)) < 1e-5


def test_ghf_x2c_energy_gradient_vs_finite_difference(h2o_ref):
    mol, mf, P0 = h2o_ref
    ia, ic, h = 1, 1, 1e-3
    g_an = ghf_x2c_energy_gradient(mol, mf, P0=P0)
    cp = COORDS.copy(); cm = COORDS.copy()
    cp[ia, ic] += h; cm[ia, ic] -= h
    _, mp = _build_ghf_x2c(cp, kernel=True)
    _, mm = _build_ghf_x2c(cm, kernel=True)
    g_fd = (mp.e_tot - mm.e_tot) / (2 * h)
    assert abs(g_an[ia, ic] - g_fd) < 1e-4


def test_ghf_x2c_cphf_geometry_and_hyperfine(h2o_ref):
    mol, mf, P0 = h2o_ref
    ia, ic, h = 1, 1, 1e-3
    h1_all, s1_all = ghf_x2c_fock_derivatives(mol, mf, P0=P0, atom_ids=[ia])
    h1 = h1_all[0, ic]
    s1 = s1_all[0, ic]
    ops = build_hyperfine_spin_orbital(mol, mf, atom_idx=0)["full_pc"]
    op = ops[2]
    P1s = ghf_cphf_responses(mf, np.stack([h1, op]),
                             np.stack([s1, np.zeros_like(op)]))
    P1_geom, P1_hf = P1s

    cp = COORDS.copy(); cm = COORDS.copy()
    cp[ia, ic] += h; cm[ia, ic] -= h
    _, mp = _build_ghf_x2c(cp, kernel=True)
    _, mm = _build_ghf_x2c(cm, kernel=True)
    Pfd_geom = (mp.make_rdm1() - mm.make_rdm1()) / (2 * h)
    assert np.linalg.norm(P1_geom - Pfd_geom) / np.linalg.norm(Pfd_geom) < 1e-3

    hc0 = mf.get_hcore()
    lam = 0.1
    def run_lam(l):
        m = scf.GHF(mol).x2c()
        m.verbose = 0
        m.conv_tol = 1e-12
        m.max_cycle = 200
        m.diis_space = 20
        m.get_hcore = lambda mol_=None: hc0 + l * op
        m.kernel()
        return m
    mp_hf = run_lam(+lam)
    mm_hf = run_lam(-lam)
    Pfd_hf = (mp_hf.make_rdm1() - mm_hf.make_rdm1()) / (2 * lam)
    assert np.linalg.norm(P1_hf - Pfd_hf) / np.linalg.norm(Pfd_hf) < 1e-4


def test_ghf_x2c_picture_change_operator_derivatives(h2o_ref):
    mol, mf, P0 = h2o_ref
    ia, ic, h = 1, 1, 1e-3
    xr1 = ghf_x2c_xr_derivatives(mol, atom_ids=[ia])
    W0, W1 = efg_vzz_operator_and_derivatives(mol, mf, atom_idx=0, xr=xr1)
    O0, O1 = hyperfine_operator_and_derivatives(mol, mf, atom_idx=0, xr=xr1)
    cp = COORDS.copy(); cm = COORDS.copy()
    cp[ia, ic] += h; cm[ia, ic] -= h
    mp, mfp = _build_ghf_x2c(cp, kernel=True)
    mm, mfm = _build_ghf_x2c(cm, kernel=True)
    fdW = (efg_vzz_operator_value(mp, mfp, 0)
           - efg_vzz_operator_value(mm, mfm, 0)) / (2 * h)
    errW = np.max(np.abs(W1[0, ic] - fdW))
    assert errW / np.max(np.abs(fdW)) < 1e-4
    fdO = (hyperfine_operator_value(mp, mfp, 0)
           - hyperfine_operator_value(mm, mfm, 0)) / (2 * h)
    for u in range(3):
        errO = np.max(np.abs(O1[0, ic, u] - fdO[u]))
        assert errO / np.max(np.abs(fdO[u])) < 1e-4


def test_ghf_x2c_efg_vzz_property_gradient(h2o_ref):
    mol, mf, P0 = h2o_ref
    ia, ic, h = 1, 1, 1e-3
    xr = ghf_x2c_xr_derivatives(mol)
    P1s = ghf_x2c_geometry_cphf_responses(mol, mf, P0=P0, atom_ids=xr["atom_ids"])
    g_an, W0, W1, _ = ghf_x2c_efg_vzz_property_gradient(
        mol, mf, atom_idx=0, P1s=P1s, xr=xr)
    cp = COORDS.copy(); cm = COORDS.copy()
    cp[ia, ic] += h; cm[ia, ic] -= h
    mp, mfp = _build_ghf_x2c(cp, kernel=True)
    mm, mfm = _build_ghf_x2c(cm, kernel=True)
    Wp = efg_vzz_operator_value(mp, mfp, 0)
    Wm = efg_vzz_operator_value(mm, mfm, 0)
    Qp = np.einsum("ij,ji->", Wp, mfp.make_rdm1()).real + nuclear_efg_zz(mp, 0)
    Qm = np.einsum("ij,ji->", Wm, mfm.make_rdm1()).real + nuclear_efg_zz(mm, 0)
    g_fd = (Qp - Qm) / (2 * h)
    assert abs(g_an[ia, ic] - g_fd) / abs(g_fd) < 1e-3


def test_ghf_cphf_hessian_and_zero_mode_projection(h2o_ref):
    mol, mf, P0 = h2o_ref
    A = ghf_cphf_hessian(mf)
    assert np.max(np.abs(A - A.T)) < 1e-10
    h1, s1 = ghf_x2c_fock_derivatives(mol, mf, P0=P0, atom_ids=[1])
    P_dir = ghf_cphf_responses(mf, h1[0, 1], s1[0, 1], hessian=A)
    # H2O has no zero modes; a tiny cutoff must leave the response unchanged.
    P_proj = ghf_cphf_responses(
        mf, h1[0, 1], s1[0, 1], hessian=A, zero_mode_cutoff=1e-10)
    assert np.max(np.abs(P_dir - P_proj)) < 1e-10
