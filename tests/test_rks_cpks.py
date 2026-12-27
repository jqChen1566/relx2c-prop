"""RKS-X2C CPKS property-gradient validation with exchange-correlation kernels."""

import numpy as np
import pytest
from pyscf import dft, gto

from relx2c_prop.efg import efg_vzz_operator_scalar_pc
from relx2c_prop.integrals import nuclear_efg_zz
from relx2c_prop.response import rks_cpks_responses

COORDS = np.array([
    [0.0, 0.0, 0.0],
    [1.43, 1.108, 0.0],
    [-1.43, 1.108, 0.0],
])


def _mol(coords):
    return gto.M(
        atom=[("O", coords[0]), ("H", coords[1]), ("H", coords[2])],
        basis="sto-3g", unit="Bohr", spin=0, verbose=0,
    )


def _mf(mol, xc, kernel=True):
    mf = dft.RKS(mol).x2c()
    mf.xc = xc
    mf.conv_tol = 1e-11
    mf.max_cycle = 100
    mf.verbose = 0
    if kernel:
        mf.kernel()
        assert mf.converged
    return mf


def _fock_fixed(mol, P0, xc):
    mf = _mf(mol, xc, kernel=False)
    return mf.get_hcore(mol) + mf.get_veff(mol, dm=P0)


@pytest.mark.parametrize("xc", ["pbe0", "b3lyp"])
def test_rks_cpks_property_gradient_vs_finite_difference(xc):
    mol0 = _mol(COORDS)
    mf0 = _mf(mol0, xc, kernel=True)
    P0 = mf0.make_rdm1()
    W0 = efg_vzz_operator_scalar_pc(mol0, mf0, 0)
    h = 1e-4
    ia, ic = 0, 1
    cp = COORDS.copy(); cm = COORDS.copy()
    cp[ia, ic] += h; cm[ia, ic] -= h
    molp = _mol(cp); molm = _mol(cm)
    F1 = (_fock_fixed(molp, P0, xc) - _fock_fixed(molm, P0, xc)) / (2 * h)
    S1 = (molp.intor("int1e_ovlp") - molm.intor("int1e_ovlp")) / (2 * h)
    W1 = (efg_vzz_operator_scalar_pc(molp, _mf(molp, xc, kernel=False), 0)
          - efg_vzz_operator_scalar_pc(molm, _mf(molm, xc, kernel=False), 0)) / (2 * h)
    P1 = rks_cpks_responses(mf0, F1, S1)[0]

    mfp = _mf(molp, xc, kernel=True)
    mfm = _mf(molm, xc, kernel=True)
    Pp = mfp.make_rdm1(); Pm = mfm.make_rdm1()
    Pfd = (Pp - Pm) / (2 * h)
    assert np.linalg.norm(P1 - Pfd) / np.linalg.norm(Pfd) < 1e-4

    g_el = float(np.einsum("ij,ji->", W1, P0) + np.einsum("ij,ji->", W0, P1))
    g_nuc = (nuclear_efg_zz(molp, 0) - nuclear_efg_zz(molm, 0)) / (2 * h)
    g_an = g_el + g_nuc
    qp = float(np.einsum("ij,ji->", efg_vzz_operator_scalar_pc(molp, mfp, 0), Pp)) + nuclear_efg_zz(molp, 0)
    qm = float(np.einsum("ij,ji->", efg_vzz_operator_scalar_pc(molm, mfm, 0), Pm)) + nuclear_efg_zz(molm, 0)
    g_fd = (qp - qm) / (2 * h)
    assert abs(g_an - g_fd) / abs(g_fd) < 1e-4
