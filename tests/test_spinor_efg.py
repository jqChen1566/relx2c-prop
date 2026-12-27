"""Regression tests for the corrected spin-dependent spinor EFG operator."""

import numpy as np
import pytest
from pyscf import gto, scf
from pyscf.x2c.x2c import _uncontract_mol

from relx2c_prop.constants import I2
from relx2c_prop.integrals import nuclear_efg_zz
from relx2c_prop.property_grad import (
    efg_vzz_operator_and_derivatives,
    efg_vzz_operator_value,
    efg_vzz_raw_operators,
    efg_vzz_spinor_raw_operators,
    ghf_x2c_xr_derivatives,
)

ATOM = [("O", [0.0, 0.0, 0.0]),
        ("H", [0.0, 0.757, 0.586]),
        ("H", [0.0, -0.757, 0.586])]


def _h2o_uncontracted():
    mol = gto.M(atom=ATOM, basis="sto-3g", unit="Angstrom",
                spin=0, verbose=0)
    xmol, _ = _uncontract_mol(mol)
    xmol.verbose = 0
    return xmol


def test_spinor_efg_raw_blocks_spin_dependent():
    xmol = _h2o_uncontracted()
    wll, wss = efg_vzz_spinor_raw_operators(xmol, 0, h_origin=1e-5)
    assert wll.shape == (42, 42)
    assert wss.shape == (42, 42)
    assert np.max(np.abs(wll - wll.conj().T)) < 1e-12
    assert np.max(np.abs(wss - wss.conj().T)) < 1e-12
    wll_spatial, wss_spatial = efg_vzz_raw_operators(xmol, 0)
    # The spin-free LL lift is equivalent to the spinor LL transform.
    ll_ref = np.kron(I2, wll_spatial)
    ll_rel = np.max(np.abs(wll - ll_ref)) / np.max(np.abs(ll_ref))
    assert ll_rel < 1e-5
    # The corrected SS block is dominated by spin-dependent imaginary terms
    # absent from the legacy kron(I2, spatial) lift.
    ss_ref = np.kron(I2, wss_spatial)
    assert np.max(np.abs(wss - ss_ref)) > 0.9 * np.max(np.abs(wss))
    assert np.max(np.abs(wss.imag)) > 0.9 * np.max(np.abs(wss))


def test_spinor_efg_operator_value_h2o_reference():
    xmol = _h2o_uncontracted()
    mf = scf.GHF(xmol).x2c()
    mf.with_x2c.xuncontract = False
    mf.verbose = 0
    mf.conv_tol = 1e-10
    mf.kernel()
    assert mf.converged
    dm = mf.make_rdm1()
    nuc = nuclear_efg_zz(xmol, 0)
    O = efg_vzz_operator_value(xmol, mf, 0)
    vzz = float(np.einsum("ij,ji->", O, dm).real) + nuc
    # Corrected spin-orbit GHF-X2C reference on uncontracted STO-3G water
    # with the electrostatic sign of the electronic EFG block.
    assert abs(vzz - 0.21148716759538927) < 1e-6
    O_legacy = efg_vzz_operator_value(xmol, mf, 0, spinor=False)
    vzz_legacy = float(np.einsum("ij,ji->", O_legacy, dm).real) + nuc
    assert abs(vzz - vzz_legacy) < 1e-4


def test_spinor_efg_operator_derivatives_match_fd():
    xmol = _h2o_uncontracted()
    ia, ic, h = 1, 1, 1e-3
    xr = ghf_x2c_xr_derivatives(xmol, atom_ids=[ia])
    W0, W1 = efg_vzz_operator_and_derivatives(
        xmol, None, atom_idx=0, xr=xr, h_geom=h)
    coords = np.asarray(xmol.atom_coords(unit="Bohr"), dtype=float)
    cp = coords.copy(); cm = coords.copy()
    cp[ia, ic] += h
    cm[ia, ic] -= h

    def value_at(c):
        m = xmol.copy()
        m.set_geom_(c, unit="Bohr")
        return efg_vzz_operator_value(m, None, atom_idx=0)

    fdW = (value_at(cp) - value_at(cm)) / (2.0 * h)
    err = np.max(np.abs(W1[0, ic] - fdW))
    assert err / np.max(np.abs(fdW)) < 1e-6
