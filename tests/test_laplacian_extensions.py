import numpy as np
import pytest
from pyscf import dft, gto
from pyscf.dft import numint
from pyscf.dft.gen_grid import Grids

from relx2c_prop.integrals import nuclear_efg_zz
from relx2c_prop.laplacian_mgga import (
    LaplacianNumInt,
    eval_xc_laplacian,
    is_laplacian_xc,
    laplacian_xc_potential_derivatives,
)
from relx2c_prop.property_grad import efg_vzz_raw_operators
from relx2c_prop.rks_grad import (
    rks_x2c_cpks_efg_vzz_property_gradient,
    rks_x2c_fock_derivatives,
    rks_xc_potential_derivatives,
    vnlc_potential_derivatives,
)
from relx2c_prop.rohf_grad import (
    roks_x2c_cpks_efg_vzz_property_gradient,
    roks_x2c_fock_derivatives,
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
    mf._numint = LaplacianNumInt()
    if kernel:
        mf.kernel(dm0=dm0)
        assert mf.converged
    return mf


def _grid(mol, level):
    g = Grids(mol)
    g.level = level
    g.build(with_non0tab=True)
    return g


def _fock_at(mol, mode, xc, nlc, level, P0):
    mf = _mf(mol, mode, xc, nlc, level, kernel=False)
    mf.grids = _grid(mol, level)
    if nlc:
        mf.nlcgrids = _grid(mol, level)
    return mf.get_hcore(mol) + mf.get_veff(mol, P0)


def _W0(mol, mf):
    xmol = mf.with_x2c.get_xmol(mol)[0]
    wll, wss = efg_vzz_raw_operators(xmol, 0)
    O = mf.with_x2c.picture_change(even_operator=(wll, wss))
    return 0.5 * (O + O.T)


def _total_efg(mol, mf, P):
    pt = P if P.ndim == 2 else P[0] + P[1]
    return float(np.einsum("ij,ji", _W0(mol, mf), pt)) + nuclear_efg_zz(mol, 0)


def test_hybrid_laplacian_metadata_and_nlc_skip():
    for xc in ["hyb_mgga_xc_b94_hyb", "hyb_mgga_xc_b98"]:
        assert is_laplacian_xc(xc)
        ni = numint.NumInt()
        assert ni.is_hybrid_xc(xc)
        omega, alpha, hyb = ni.rsh_and_hybrid_coeff(xc, 0)
        assert omega == 0.0
        assert abs(alpha - hyb) < 1e-12
        assert hyb > 0.0
    rho6 = np.vstack([
        np.linspace(0.2, 0.4, 8),
        np.linspace(-0.01, 0.01, 8),
        np.linspace(0.02, -0.02, 8),
        np.linspace(0.005, -0.005, 8),
        np.linspace(-0.03, 0.03, 8),
        np.linspace(0.1, 0.3, 8),
    ])
    for xc in ["mgga_xc_cc06", HYB]:
        base = eval_xc_laplacian(xc, rho6, spin=0, deriv=2)
        comb = eval_xc_laplacian(xc + " + vv10", rho6, spin=0, deriv=2)
        for key in base:
            assert np.max(np.abs(base[key] - comb[key])) < 1e-12


def test_hybrid_laplacian_scf_rks_uks_roks():
    for mode, spin, xc in [
        ("rks", 0, "hyb_mgga_xc_b94_hyb"),
        ("rks", 0, "hyb_mgga_xc_b98"),
        ("uks", 2, "hyb_mgga_xc_b94_hyb"),
        ("roks", 2, "hyb_mgga_xc_b94_hyb"),
    ]:
        mf = _mf(_mol(COORDS, spin), mode, xc, level=1)
        assert np.isfinite(mf.e_tot)


def test_laplacian_nlc_scf_and_combined_notation():
    mol = _mol(COORDS, 0)
    for xc in ["mgga_xc_cc06", "mgga_x_scanl", HYB]:
        a = _mf(mol, "rks", xc, "vv10", 0)
        b = _mf(mol, "rks", xc + " + vv10", "", 0)
        assert a.do_nlc() and b.do_nlc()
        assert abs(a.e_tot - b.e_tot) < 1e-8
        off = _mf(mol, "rks", xc, "", 0)
        assert abs(a.e_tot - off.e_tot) > 1e-3


def test_laplacian_nlc_scf_uks_roks():
    u = _mf(_mol(COORDS, 2), "uks", "mgga_xc_cc06", "vv10", 0)
    r = _mf(_mol(COORDS, 2), "roks", "mgga_xc_cc06", "vv10", 0)
    assert abs(u.e_tot - r.e_tot) < 1e-4


def test_hybrid_laplacian_xc_derivative_vs_fd_rks():
    mol0 = _mol(COORDS, 0)
    mf0 = _mf(mol0, "rks", HYB, level=1)
    P0 = mf0.make_rdm1()
    ni = mf0._numint
    ana = rks_xc_potential_derivatives(mol0, mf0, P0, atom_ids=[0])
    h = 1e-4
    fd = np.zeros_like(ana)
    for ic in range(3):
        cp = COORDS.copy(); cm = COORDS.copy()
        cp[0, ic] += h; cm[0, ic] -= h
        mp = _mol(cp, 0); mm = _mol(cm, 0)
        _, _, vp = ni.nr_rks(mp, _grid(mp, 1), HYB, P0)
        _, _, vm = ni.nr_rks(mm, _grid(mm, 1), HYB, P0)
        fd[0, ic] = (vp - vm) / (2 * h)
    assert np.max(np.abs(ana - fd)) < 1e-6


def test_hybrid_laplacian_fock_derivative_vs_fd_rks():
    mol0 = _mol(COORDS, 0)
    mf0 = _mf(mol0, "rks", HYB, level=1)
    P0 = mf0.make_rdm1()
    h1, s1 = rks_x2c_fock_derivatives(mol0, mf0, P0=P0, atom_ids=[0])
    h = 1e-4
    fd = np.zeros_like(h1)
    for ic in range(3):
        cp = COORDS.copy(); cm = COORDS.copy()
        cp[0, ic] += h; cm[0, ic] -= h
        mp = _mol(cp, 0); mm = _mol(cm, 0)
        Fp = _fock_at(mp, "rks", HYB, "", 1, P0)
        Fm = _fock_at(mm, "rks", HYB, "", 1, P0)
        fd[0, ic] = (Fp - Fm) / (2 * h)
    assert np.max(np.abs(h1 - fd)) < 5e-6
    assert np.max(np.abs(s1)) > 0.0


def test_hybrid_laplacian_cpks_kernel_vs_fd_rks():
    mol = _mol(COORDS, 0)
    mf = _mf(mol, "rks", HYB, level=1)
    P0 = mf.make_rdm1()
    rng = np.random.default_rng(5)
    d = rng.normal(size=P0.shape)
    d = 0.5 * (d + d.T)
    va = mf.gen_response(mf.mo_coeff, mf.mo_occ, hermi=1)(d)
    eps = 1e-5
    vp = mf.get_veff(mol, P0 + eps * d)
    vm = mf.get_veff(mol, P0 - eps * d)
    fd = (vp - vm) / (2 * eps)
    assert np.max(np.abs(va - fd)) < 1e-6


@pytest.mark.parametrize("mode,spin", [("rks", 0), ("roks", 2)])
def test_hybrid_laplacian_cpks_efg_gradient_vs_fd(mode, spin):
    mol0 = _mol(COORDS, spin)
    mf0 = _mf(mol0, mode, HYB, level=1)
    P0 = mf0.make_rdm1()
    if mode == "rks":
        g_ana, W0, W1, P1 = rks_x2c_cpks_efg_vzz_property_gradient(
            mol0, mf0, atom_idx=0, P0=P0, atom_ids=[0])
    else:
        g_ana, W0, W1, P1 = roks_x2c_cpks_efg_vzz_property_gradient(
            mol0, mf0, atom_idx=0, P0=P0, atom_ids=[0])
    h = 1e-4
    g_fd = np.zeros_like(g_ana)
    p1_fd = np.zeros_like(P1)
    for ic in range(3):
        cp = COORDS.copy(); cm = COORDS.copy()
        cp[0, ic] += h; cm[0, ic] -= h
        mp = _mol(cp, spin); mm = _mol(cm, spin)
        mfp = _mf(mp, mode, HYB, level=1, dm0=P0)
        mfm = _mf(mm, mode, HYB, level=1, dm0=P0)
        Pp = mfp.make_rdm1(); Pm = mfm.make_rdm1()
        g_fd[0, ic] = (_total_efg(mp, mfp, Pp) -
                       _total_efg(mm, mfm, Pm)) / (2 * h)
        if spin == 0:
            p1_fd[0, ic] = (Pp - Pm) / (2 * h)
        else:
            p1_fd[0, ic] = ((Pp[0] + Pp[1]) - (Pm[0] + Pm[1])) / (2 * h)
    assert np.max(np.abs(g_ana - g_fd)) < 3e-5
    rel = [np.linalg.norm(P1[0, ic] - p1_fd[0, ic]) /
           np.linalg.norm(p1_fd[0, ic]) for ic in range(3)]
    assert max(rel) < 1e-4


def test_laplacian_nlc_potential_derivatives_vs_fd_rks():
    xc = "mgga_xc_cc06"
    nlc = "vv10"
    level = 0
    mol0 = _mol(COORDS, 0)
    mf0 = _mf(mol0, "rks", xc, nlc, level)
    P0 = mf0.make_rdm1()
    ni = mf0._numint
    ana_sem = laplacian_xc_potential_derivatives(mol0, mf0, P0, atom_ids=[0])
    ana_nlc = vnlc_potential_derivatives(mol0, mf0, P0, atom_ids=[0])
    h = 1e-4
    fd_sem = np.zeros_like(ana_sem)
    fd_nlc = np.zeros_like(ana_nlc)
    for ic in range(3):
        cp = COORDS.copy(); cm = COORDS.copy()
        cp[0, ic] += h; cm[0, ic] -= h
        mp = _mol(cp, 0); mm = _mol(cm, 0)
        _, _, vp = ni.nr_rks(mp, _grid(mp, level), xc, P0)
        _, _, vm = ni.nr_rks(mm, _grid(mm, level), xc, P0)
        fd_sem[0, ic] = (vp - vm) / (2 * h)
        _, _, vnp = ni.nr_nlc_vxc(mp, _grid(mp, level), nlc, P0,
                                  max_memory=300)
        _, _, vnm = ni.nr_nlc_vxc(mm, _grid(mm, level), nlc, P0,
                                  max_memory=300)
        fd_nlc[0, ic] = (vnp - vnm) / (2 * h)
    assert np.max(np.abs(ana_sem - fd_sem)) < 2e-6
    assert np.max(np.abs(ana_nlc - fd_nlc)) < 2e-5


def test_laplacian_nlc_fock_derivative_vs_fd_rks():
    xc = "mgga_xc_cc06"
    nlc = "vv10"
    level = 0
    mol0 = _mol(COORDS, 0)
    mf0 = _mf(mol0, "rks", xc, nlc, level)
    P0 = mf0.make_rdm1()
    h1, s1 = rks_x2c_fock_derivatives(mol0, mf0, P0=P0, atom_ids=[0])
    h = 1e-4
    fd = np.zeros_like(h1)
    for ic in range(3):
        cp = COORDS.copy(); cm = COORDS.copy()
        cp[0, ic] += h; cm[0, ic] -= h
        mp = _mol(cp, 0); mm = _mol(cm, 0)
        Fp = _fock_at(mp, "rks", xc, nlc, level, P0)
        Fm = _fock_at(mm, "rks", xc, nlc, level, P0)
        fd[0, ic] = (Fp - Fm) / (2 * h)
    assert np.max(np.abs(h1 - fd)) < 1e-5
    assert np.max(np.abs(s1)) > 0.0


def test_laplacian_nlc_cpks_kernel_vs_fd_rks():
    mol = _mol(COORDS, 0)
    mf = _mf(mol, "rks", "mgga_xc_cc06", "vv10", 0)
    P0 = mf.make_rdm1()
    rng = np.random.default_rng(6)
    d = rng.normal(size=P0.shape)
    d = 0.5 * (d + d.T)
    va = mf.gen_response(mf.mo_coeff, mf.mo_occ, hermi=1)(d)
    eps = 1e-5
    vp = mf.get_veff(mol, P0 + eps * d)
    vm = mf.get_veff(mol, P0 - eps * d)
    fd = (vp - vm) / (2 * eps)
    assert np.max(np.abs(va - fd)) < 2e-6


def test_laplacian_nlc_cpks_efg_gradient_vs_fd_rks():
    xc = "mgga_xc_cc06"
    nlc = "vv10"
    level = 0
    mol0 = _mol(COORDS, 0)
    mf0 = _mf(mol0, "rks", xc, nlc, level)
    P0 = mf0.make_rdm1()
    g_ana, W0, W1, P1 = rks_x2c_cpks_efg_vzz_property_gradient(
        mol0, mf0, atom_idx=0, P0=P0, atom_ids=[0])
    h = 1e-4
    g_fd = np.zeros_like(g_ana)
    p1_fd = np.zeros_like(P1)
    for ic in range(3):
        cp = COORDS.copy(); cm = COORDS.copy()
        cp[0, ic] += h; cm[0, ic] -= h
        mp = _mol(cp, 0); mm = _mol(cm, 0)
        mfp = _mf(mp, "rks", xc, nlc, level, dm0=P0)
        mfm = _mf(mm, "rks", xc, nlc, level, dm0=P0)
        Pp = mfp.make_rdm1(); Pm = mfm.make_rdm1()
        g_fd[0, ic] = (_total_efg(mp, mfp, Pp) -
                       _total_efg(mm, mfm, Pm)) / (2 * h)
        p1_fd[0, ic] = (Pp - Pm) / (2 * h)
    assert np.max(np.abs(g_ana - g_fd)) < 1e-4
    rel = [np.linalg.norm(P1[0, ic] - p1_fd[0, ic]) /
           np.linalg.norm(p1_fd[0, ic]) for ic in range(3)]
    assert max(rel) < 1e-4
