import numpy as np
import pytest
from pyscf import dft, gto
from pyscf.dft import numint
from pyscf.dft.gen_grid import Grids

from relx2c_prop.integrals import nuclear_efg_zz
from relx2c_prop.laplacian_mgga import (
    LaplacianNumInt,
    is_laplacian_xc,
)
from relx2c_prop.property_grad import efg_vzz_raw_operators
from relx2c_prop.rks_grad import (
    rks_x2c_cpks_efg_vzz_property_gradient,
    rks_x2c_fock_derivatives,
    rks_xc_potential_derivatives,
)

H2O = np.array([
    [0.0, 0.0, 0.0],
    [1.43, 1.108, 0.0],
    [-1.43, 1.108, 0.0],
])
HBR = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 2.673]])
HI = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 3.041]])
R_PO = 1.7461377 / 0.529177210903
TH_PO = np.deg2rad(90.61046)
H2PO = np.array([[0.0, 0.0, 0.0], [R_PO, 0.0, 0.0],
                 [R_PO * np.cos(TH_PO), R_PO * np.sin(TH_PO), 0.0]])
XC_BR3P86 = "hyb_mgga_xc_br3p86"
XC_EDMGGAH = "hyb_mgga_xc_edmggah"
XC_B94 = "hyb_mgga_xc_b94_hyb"
XC_CUSTOM = "0.25*HF + 0.75*mgga_x_scanl, mgga_c_scanl"
XC_CUSTOM_CC06 = "0.20*HF + 0.80*mgga_xc_cc06"
XC_CUSTOM_RSH = "RSH(0.2;0.1;0.3) + 0.8*mgga_x_scanl, mgga_c_scanl"


def _mol(symbols, coords, basis, spin=0):
    atom = [(symbols[i], coords[i]) for i in range(len(symbols))]
    mol = gto.M(atom=atom, basis=basis, unit="Bohr", spin=spin, verbose=0)
    mol.max_memory = 500
    return mol


def _mf(mol, mode, xc, nlc="", level=1, dm0=None, kernel=True):
    cls = {"rks": dft.RKS, "uks": dft.UKS, "roks": dft.ROKS}[mode]
    mf = cls(mol).x2c()
    mf.xc = xc
    if nlc:
        mf.nlc = nlc
    mf.max_memory = 500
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


def _W0(mol, mf, atom_idx):
    xmol = mf.with_x2c.get_xmol(mol)[0]
    wll, wss = efg_vzz_raw_operators(xmol, atom_idx)
    O = mf.with_x2c.picture_change(even_operator=(wll, wss))
    return 0.5 * (O + O.T)


def _total_efg(mol, mf, P, atom_idx):
    pt = P if P.ndim == 2 else P[0] + P[1]
    return float(np.einsum("ij,ji", _W0(mol, mf, atom_idx), pt)) + nuclear_efg_zz(mol, atom_idx)


def test_other_hybrid_laplacian_metadata():
    ni = numint.NumInt()
    for xc, hyb in [
        (XC_BR3P86, 0.22),
        (XC_EDMGGAH, 0.22),
        (XC_B94, 0.154),
        ("hyb_mgga_xc_b98", 0.1985),
    ]:
        assert is_laplacian_xc(xc)
        assert ni.is_hybrid_xc(xc)
        omega, alpha, h = ni.rsh_and_hybrid_coeff(xc, 0)
        assert omega == 0.0
        assert abs(alpha - hyb) < 1e-12
        assert abs(h - hyb) < 1e-12
    for xc, hyb in [(XC_CUSTOM, 0.25), (XC_CUSTOM_CC06, 0.20)]:
        assert is_laplacian_xc(xc)
        assert ni.is_hybrid_xc(xc)
        omega, alpha, h = ni.rsh_and_hybrid_coeff(xc, 0)
        assert omega == 0.0
        assert abs(alpha - hyb) < 1e-12
        assert abs(h - hyb) < 1e-12
    assert is_laplacian_xc(XC_CUSTOM_RSH)
    assert ni.is_hybrid_xc(XC_CUSTOM_RSH)
    omega, alpha, h = ni.rsh_and_hybrid_coeff(XC_CUSTOM_RSH, 0)
    assert abs(omega - 0.3) < 1e-12
    assert abs(alpha - 0.2) < 1e-12
    assert abs(h - 0.3) < 1e-12


def test_other_hybrid_laplacian_scf_rks_uks_roks():
    mol_r = _mol(["O", "H", "H"], H2O, "sto-3g", 0)
    mol_u = _mol(["O", "H", "H"], H2O, "sto-3g", 2)
    for xc in [XC_BR3P86, XC_EDMGGAH]:
        assert np.isfinite(_mf(mol_r, "rks", xc, level=1).e_tot)
        assert np.isfinite(_mf(mol_u, "uks", xc, level=1).e_tot)
        assert np.isfinite(_mf(mol_u, "roks", xc, level=1).e_tot)


def test_custom_hf_laplacian_scf():
    mol = _mol(["O", "H", "H"], H2O, "sto-3g", 0)
    for xc in [XC_CUSTOM, XC_CUSTOM_CC06, XC_CUSTOM_RSH]:
        mf = _mf(mol, "rks", xc, level=1)
        assert np.isfinite(mf.e_tot)


@pytest.mark.parametrize("xc", [XC_BR3P86, XC_EDMGGAH])
def test_other_hybrid_laplacian_xc_derivative_vs_fd(xc):
    mol0 = _mol(["O", "H", "H"], H2O, "sto-3g", 0)
    mf0 = _mf(mol0, "rks", xc, level=1)
    P0 = mf0.make_rdm1()
    ni = mf0._numint
    ana = rks_xc_potential_derivatives(mol0, mf0, P0, atom_ids=[0])
    h = 1e-4
    fd = np.zeros_like(ana)
    for ic in range(3):
        cp = H2O.copy(); cm = H2O.copy()
        cp[0, ic] += h; cm[0, ic] -= h
        mp = _mol(["O", "H", "H"], cp, "sto-3g", 0)
        mm = _mol(["O", "H", "H"], cm, "sto-3g", 0)
        _, _, vp = ni.nr_rks(mp, _grid(mp, 1), xc, P0)
        _, _, vm = ni.nr_rks(mm, _grid(mm, 1), xc, P0)
        fd[0, ic] = (vp - vm) / (2 * h)
    assert np.max(np.abs(ana - fd)) < 1e-6


@pytest.mark.parametrize("xc", [XC_CUSTOM, XC_CUSTOM_RSH])
def test_custom_hf_laplacian_fock_derivative_vs_fd(xc):
    mol0 = _mol(["O", "H", "H"], H2O, "sto-3g", 0)
    mf0 = _mf(mol0, "rks", xc, level=1)
    P0 = mf0.make_rdm1()
    h1, s1 = rks_x2c_fock_derivatives(mol0, mf0, P0=P0, atom_ids=[0])
    h = 1e-4
    fd = np.zeros_like(h1)
    for ic in range(3):
        cp = H2O.copy(); cm = H2O.copy()
        cp[0, ic] += h; cm[0, ic] -= h
        mp = _mol(["O", "H", "H"], cp, "sto-3g", 0)
        mm = _mol(["O", "H", "H"], cm, "sto-3g", 0)
        Fp = _fock_at(mp, "rks", xc, "", 1, P0)
        Fm = _fock_at(mm, "rks", xc, "", 1, P0)
        fd[0, ic] = (Fp - Fm) / (2 * h)
    assert np.max(np.abs(h1 - fd)) < 5e-6
    assert np.max(np.abs(s1)) > 0.0


def test_custom_hf_laplacian_cpks_kernel_vs_fd():
    mol = _mol(["O", "H", "H"], H2O, "sto-3g", 0)
    mf = _mf(mol, "rks", XC_CUSTOM, level=1)
    P0 = mf.make_rdm1()
    rng = np.random.default_rng(31)
    d = rng.normal(size=P0.shape)
    d = 0.5 * (d + d.T)
    va = mf.gen_response(mf.mo_coeff, mf.mo_occ, hermi=1)(d)
    eps = 1e-5
    vp = mf.get_veff(mol, P0 + eps * d)
    vm = mf.get_veff(mol, P0 - eps * d)
    fd = (vp - vm) / (2 * eps)
    assert np.max(np.abs(va - fd)) < 1e-6


@pytest.mark.parametrize("basis,xc", [("x2c-SVPall", XC_CUSTOM), ("x2c-TZVPall", XC_B94)])
def test_larger_basis_laplacian_fock_derivative_vs_fd(basis, xc):
    mol0 = _mol(["O", "H", "H"], H2O, basis, 0)
    mf0 = _mf(mol0, "rks", xc, level=0)
    P0 = mf0.make_rdm1()
    h1, s1 = rks_x2c_fock_derivatives(mol0, mf0, P0=P0, atom_ids=[0])
    h = 1e-4
    fd = np.zeros_like(h1)
    for ic in range(3):
        cp = H2O.copy(); cm = H2O.copy()
        cp[0, ic] += h; cm[0, ic] -= h
        mp = _mol(["O", "H", "H"], cp, basis, 0)
        mm = _mol(["O", "H", "H"], cm, basis, 0)
        Fp = _fock_at(mp, "rks", xc, "", 0, P0)
        Fm = _fock_at(mm, "rks", xc, "", 0, P0)
        fd[0, ic] = (Fp - Fm) / (2 * h)
    assert np.max(np.abs(h1 - fd)) < 5e-6
    assert np.max(np.abs(s1)) > 0.0


def test_larger_basis_laplacian_cpks_efg_gradient_vs_fd():
    basis = "x2c-SVPall"
    mol0 = _mol(["O", "H", "H"], H2O, basis, 0)
    mf0 = _mf(mol0, "rks", XC_B94, level=0)
    P0 = mf0.make_rdm1()
    g_ana, W0, W1, P1 = rks_x2c_cpks_efg_vzz_property_gradient(
        mol0, mf0, atom_idx=0, P0=P0, atom_ids=[0])
    h = 1e-4
    g_fd = np.zeros_like(g_ana)
    p1_fd = np.zeros_like(P1)
    for ic in range(3):
        cp = H2O.copy(); cm = H2O.copy()
        cp[0, ic] += h; cm[0, ic] -= h
        mp = _mol(["O", "H", "H"], cp, basis, 0)
        mm = _mol(["O", "H", "H"], cm, basis, 0)
        mfp = _mf(mp, "rks", XC_B94, level=0, dm0=P0)
        mfm = _mf(mm, "rks", XC_B94, level=0, dm0=P0)
        Pp = mfp.make_rdm1(); Pm = mfm.make_rdm1()
        g_fd[0, ic] = (_total_efg(mp, mfp, Pp, 0) -
                       _total_efg(mm, mfm, Pm, 0)) / (2 * h)
        p1_fd[0, ic] = (Pp - Pm) / (2 * h)
    assert np.max(np.abs(g_ana - g_fd)) < 3e-5
    rel = [np.linalg.norm(P1[0, ic] - p1_fd[0, ic]) /
           np.linalg.norm(p1_fd[0, ic]) for ic in range(3)]
    assert max(rel) < 1e-4


def test_larger_basis_laplacian_nlc_fock_derivative_vs_fd():
    basis = "x2c-SVPall"
    xc = "mgga_xc_cc06"
    nlc = "vv10"
    mol0 = _mol(["O", "H", "H"], H2O, basis, 0)
    mf0 = _mf(mol0, "rks", xc, nlc, level=0)
    P0 = mf0.make_rdm1()
    h1, s1 = rks_x2c_fock_derivatives(mol0, mf0, P0=P0, atom_ids=[0])
    h = 1e-4
    fd = np.zeros_like(h1)
    for ic in range(3):
        cp = H2O.copy(); cm = H2O.copy()
        cp[0, ic] += h; cm[0, ic] -= h
        mp = _mol(["O", "H", "H"], cp, basis, 0)
        mm = _mol(["O", "H", "H"], cm, basis, 0)
        Fp = _fock_at(mp, "rks", xc, nlc, 0, P0)
        Fm = _fock_at(mm, "rks", xc, nlc, 0, P0)
        fd[0, ic] = (Fp - Fm) / (2 * h)
    assert np.max(np.abs(h1 - fd)) < 1e-5
    assert np.max(np.abs(s1)) > 0.0


def test_heavy_element_laplacian_scf():
    mf_br = _mf(_mol(["Br", "H"], HBR, "x2c-SVPall", 0), "rks", XC_B94, level=0)
    assert np.isfinite(mf_br.e_tot)
    mf_i = _mf(_mol(["I", "H"], HI, "x2c-SVPall", 0), "rks", XC_CUSTOM, level=0)
    assert np.isfinite(mf_i.e_tot)
    mf_po = _mf(_mol(["Po", "H", "H"], H2PO, "x2c-SVPall", 0), "rks", XC_B94, level=0)
    assert np.isfinite(mf_po.e_tot)


def test_heavy_element_laplacian_fock_derivative_vs_fd():
    coords0 = HBR
    mol0 = _mol(["Br", "H"], coords0, "x2c-SVPall", 0)
    mf0 = _mf(mol0, "rks", XC_B94, level=0)
    P0 = mf0.make_rdm1()
    h1, s1 = rks_x2c_fock_derivatives(mol0, mf0, P0=P0, atom_ids=[0])
    h = 1e-4
    fd = np.zeros_like(h1)
    for ic in range(3):
        cp = coords0.copy(); cm = coords0.copy()
        cp[0, ic] += h; cm[0, ic] -= h
        mp = _mol(["Br", "H"], cp, "x2c-SVPall", 0)
        mm = _mol(["Br", "H"], cm, "x2c-SVPall", 0)
        Fp = _fock_at(mp, "rks", XC_B94, "", 0, P0)
        Fm = _fock_at(mm, "rks", XC_B94, "", 0, P0)
        fd[0, ic] = (Fp - Fm) / (2 * h)
    assert np.max(np.abs(h1 - fd)) < 5e-6
    assert np.max(np.abs(s1)) > 0.0


def test_heavy_element_laplacian_cpks_efg_gradient_vs_fd():
    basis = "x2c-SVPall"
    coords0 = HBR
    mol0 = _mol(["Br", "H"], coords0, basis, 0)
    mf0 = _mf(mol0, "rks", XC_B94, level=0)
    P0 = mf0.make_rdm1()
    g_ana, W0, W1, P1 = rks_x2c_cpks_efg_vzz_property_gradient(
        mol0, mf0, atom_idx=0, P0=P0, atom_ids=[0])
    h = 1e-4
    g_fd = np.zeros_like(g_ana)
    p1_fd = np.zeros_like(P1)
    for ic in range(3):
        cp = coords0.copy(); cm = coords0.copy()
        cp[0, ic] += h; cm[0, ic] -= h
        mp = _mol(["Br", "H"], cp, basis, 0)
        mm = _mol(["Br", "H"], cm, basis, 0)
        mfp = _mf(mp, "rks", XC_B94, level=0, dm0=P0)
        mfm = _mf(mm, "rks", XC_B94, level=0, dm0=P0)
        Pp = mfp.make_rdm1(); Pm = mfm.make_rdm1()
        g_fd[0, ic] = (_total_efg(mp, mfp, Pp, 0) -
                       _total_efg(mm, mfm, Pm, 0)) / (2 * h)
        p1_fd[0, ic] = (Pp - Pm) / (2 * h)
    assert np.max(np.abs(g_ana - g_fd)) < 1e-4
    rel = [np.linalg.norm(P1[0, ic] - p1_fd[0, ic]) /
           np.linalg.norm(p1_fd[0, ic]) for ic in range(3)]
    assert max(rel) < 1e-4
