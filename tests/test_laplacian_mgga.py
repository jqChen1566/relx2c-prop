import numpy as np
import pytest
from pyscf import dft, gto
from pyscf.dft import libxc
from pyscf.dft.gen_grid import Grids

from relx2c_prop.integrals import nuclear_efg_zz
from relx2c_prop.laplacian_mgga import (
    LaplacianNumInt,
    eval_xc_laplacian,
    is_laplacian_xc,
)
from relx2c_prop.property_grad import efg_vzz_raw_operators
from relx2c_prop.rks_grad import (
    rks_x2c_cpks_efg_vzz_property_gradient,
    rks_x2c_fock_derivatives,
    rks_xc_potential_derivatives,
)
from relx2c_prop.rohf_grad import (
    roks_x2c_cpks_efg_vzz_property_gradient,
    roks_x2c_fock_derivatives,
)
from relx2c_prop.uks_grad import (
    uks_xc_potential_derivatives,
)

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


def _mf(mol, mode, xc, level=1, dm0=None):
    cls = {"rks": dft.RKS, "uks": dft.UKS, "roks": dft.ROKS}[mode]
    mf = cls(mol).x2c()
    mf.xc = xc
    mf.max_memory = 300
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-9
    mf.max_cycle = 300
    mf.verbose = 0
    mf.grids.level = level
    mf._numint = LaplacianNumInt()
    mf.kernel(dm0=dm0)
    assert mf.converged
    return mf


def _W0(mol, mf):
    xmol = mf.with_x2c.get_xmol(mol)[0]
    wll, wss = efg_vzz_raw_operators(xmol, 0)
    O = mf.with_x2c.picture_change(even_operator=(wll, wss))
    return 0.5 * (O + O.T)


def _total_efg(mol, mf, P):
    pt = P if P.ndim == 2 else P[0] + P[1]
    return float(np.einsum("ij,ji", _W0(mol, mf), pt)) + nuclear_efg_zz(mol, 0)


def test_eval_xc_laplacian_matches_pyscf_scan():
    rng = np.random.default_rng(0)
    n = 4
    rho = np.abs(rng.normal(size=n)) + 0.15
    gx = rng.normal(size=n) * 0.02
    gy = rng.normal(size=n) * 0.02
    gz = rng.normal(size=n) * 0.02
    tau = np.abs(rng.normal(size=n)) * 0.1 + 0.05
    lapl = np.zeros(n)
    rho5 = np.vstack([rho, gx, gy, gz, tau])
    exc, vxc, _, _ = libxc.eval_xc("scan", rho5, spin=0, deriv=1)
    out = eval_xc_laplacian("scan", np.vstack([rho, gx, gy, gz, lapl, tau]),
                            spin=0, deriv=1)
    assert np.max(np.abs(out["zk"] - exc)) < 1e-12
    assert np.max(np.abs(out["vrho"] - vxc[0])) < 1e-12
    assert np.max(np.abs(out["vsigma"] - vxc[1])) < 1e-12
    assert np.max(np.abs(out["vtau"] - vxc[3])) < 1e-12

    ra = np.abs(rng.normal(size=n)) * 0.5 + 0.05
    rb = np.abs(rng.normal(size=n)) * 0.3 + 0.02
    ga = [rng.normal(size=n) * 0.01 for _ in range(3)]
    gb = [rng.normal(size=n) * 0.01 for _ in range(3)]
    ta = np.abs(rng.normal(size=n)) * 0.05 + 0.02
    tb = np.abs(rng.normal(size=n)) * 0.05 + 0.02
    rho5a = np.vstack([ra, ga[0], ga[1], ga[2], ta])
    rho5b = np.vstack([rb, gb[0], gb[1], gb[2], tb])
    exc, vxc, _, _ = libxc.eval_xc("scan", (rho5a, rho5b), spin=1, deriv=1)
    out = eval_xc_laplacian(
        "scan", (np.vstack([ra, ga[0], ga[1], ga[2], np.zeros(n), ta]),
                 np.vstack([rb, gb[0], gb[1], gb[2], np.zeros(n), tb])),
        spin=1, deriv=1)
    assert np.max(np.abs(out["zk"] - exc)) < 1e-12
    assert np.max(np.abs(out["vrho"] - vxc[0])) < 1e-12
    assert np.max(np.abs(out["vsigma"] - vxc[1])) < 1e-12
    assert np.max(np.abs(out["vtau"] - vxc[3])) < 1e-12


def test_laplacian_scf_rks_uks_roks():
    assert is_laplacian_xc("mgga_xc_cc06")
    assert is_laplacian_xc("mgga_x_scanl")
    assert not is_laplacian_xc("scan")
    energies = {}
    for mode, spin, xc in [
        ("rks", 0, "mgga_xc_cc06"), ("rks", 0, "mgga_x_scanl"),
        ("uks", 2, "mgga_xc_cc06"), ("roks", 2, "mgga_xc_cc06"),
    ]:
        mf = _mf(_mol(COORDS, spin), mode, xc)
        assert np.isfinite(mf.e_tot)
        energies[(mode, xc)] = mf.e_tot
    assert abs(energies[("rks", "mgga_xc_cc06")] +
               energies[("rks", "mgga_x_scanl")]) > 1e-3


@pytest.mark.parametrize("xc", ["mgga_xc_cc06", "mgga_x_scanl"])
def test_laplacian_potential_derivative_vs_fd_rks(xc):
    mol0 = _mol(COORDS, spin=0)
    mf0 = _mf(mol0, "rks", xc)
    P0 = mf0.make_rdm1()
    ni = mf0._numint
    ana = rks_xc_potential_derivatives(mol0, mf0, P0)
    h = 1e-4
    fd = np.zeros_like(ana)
    for ia in range(3):
        for ic in range(3):
            cp = COORDS.copy(); cm = COORDS.copy()
            cp[ia, ic] += h; cm[ia, ic] -= h
            mp = _mol(cp, spin=0); mm = _mol(cm, spin=0)
            gp = Grids(mp); gp.level = 1; gp.build(with_non0tab=True)
            gm = Grids(mm); gm.level = 1; gm.build(with_non0tab=True)
            _, _, vp = ni.nr_rks(mp, gp, xc, P0)
            _, _, vm = ni.nr_rks(mm, gm, xc, P0)
            fd[ia, ic] = (vp - vm) / (2 * h)
    assert np.max(np.abs(ana - fd)) < 1e-6


def test_laplacian_potential_derivative_vs_fd_uks():
    xc = "mgga_xc_cc06"
    mol0 = _mol(COORDS, spin=2)
    mf0 = _mf(mol0, "uks", xc)
    P0 = mf0.make_rdm1()
    ni = mf0._numint
    ana = uks_xc_potential_derivatives(mol0, mf0, P0)
    h = 1e-4
    fd = np.zeros_like(ana)
    for ia in range(3):
        for ic in range(3):
            cp = COORDS.copy(); cm = COORDS.copy()
            cp[ia, ic] += h; cm[ia, ic] -= h
            mp = _mol(cp, spin=2); mm = _mol(cm, spin=2)
            gp = Grids(mp); gp.level = 1; gp.build(with_non0tab=True)
            gm = Grids(mm); gm.level = 1; gm.build(with_non0tab=True)
            _, _, vp = ni.nr_uks(mp, gp, xc, P0)
            _, _, vm = ni.nr_uks(mm, gm, xc, P0)
            fd[:, ia, ic] = (vp - vm) / (2 * h)
    assert np.max(np.abs(ana - fd)) < 1e-6


def test_laplacian_cpks_kernel_vs_fd():
    xc = "mgga_xc_cc06"
    mol = _mol(COORDS, spin=0)
    mf = _mf(mol, "rks", xc)
    P0 = mf.make_rdm1()
    rng = np.random.default_rng(1)
    d = rng.normal(size=P0.shape); d = d + d.T
    vresp = mf.gen_response(mf.mo_coeff, mf.mo_occ, singlet=None, hermi=1)
    va = vresp(d)
    eps = 1e-5
    vp = mf.get_veff(mol, P0 + eps * d)
    vm = mf.get_veff(mol, P0 - eps * d)
    fd = (vp - vm) / (2 * eps)
    assert np.max(np.abs(va - fd)) < 1e-6


@pytest.mark.parametrize("mode,spin", [("rks", 0), ("roks", 2)])
def test_laplacian_cpks_efg_gradient_vs_fd(mode, spin):
    xc = "mgga_xc_cc06"
    atom_ids = [0]
    mol0 = _mol(COORDS, spin=spin)
    mf0 = _mf(mol0, mode, xc)
    P0 = mf0.make_rdm1()
    if mode == "rks":
        h1, s1 = rks_x2c_fock_derivatives(mol0, mf0, P0=P0, atom_ids=atom_ids)
        g_ana, W0, W1, P1 = rks_x2c_cpks_efg_vzz_property_gradient(
            mol0, mf0, atom_idx=0, P0=P0, atom_ids=atom_ids, h1s=h1, s1s=s1)
    else:
        h1, s1 = roks_x2c_fock_derivatives(mol0, mf0, P0=P0, atom_ids=atom_ids)
        g_ana, W0, W1, P1 = roks_x2c_cpks_efg_vzz_property_gradient(
            mol0, mf0, atom_idx=0, P0=P0, atom_ids=atom_ids, h1s=h1, s1s=s1)
    h = 1e-4
    g_fd = np.zeros_like(g_ana)
    p1_fd = np.zeros_like(P1)
    for ic in range(3):
        cp = COORDS.copy(); cm = COORDS.copy()
        cp[0, ic] += h; cm[0, ic] -= h
        mp = _mol(cp, spin=spin); mm = _mol(cm, spin=spin)
        mfp = _mf(mp, mode, xc, dm0=P0)
        mfm = _mf(mm, mode, xc, dm0=P0)
        Pp = mfp.make_rdm1(); Pm = mfm.make_rdm1()
        g_fd[0, ic] = (_total_efg(mp, mfp, Pp) - _total_efg(mm, mfm, Pm)) / (2 * h)
        if spin == 0:
            p1_fd[0, ic] = (Pp - Pm) / (2 * h)
        else:
            p1_fd[0, ic] = ((Pp[0] + Pp[1]) - (Pm[0] + Pm[1])) / (2 * h)
    assert np.max(np.abs(g_ana - g_fd)) < 3e-5
    rel = [np.linalg.norm(P1[0, ic] - p1_fd[0, ic]) / np.linalg.norm(p1_fd[0, ic])
           for ic in range(3)]
    assert max(rel) < 1e-4
