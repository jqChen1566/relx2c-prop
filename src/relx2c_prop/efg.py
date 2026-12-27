"""X2C picture-change EFG operators for scalar and spin-orbital (GHF) bases."""

import numpy as np
from pyscf import lib

from .constants import I2
from .integrals import second_origin_derivative, vzz_component
from .picture_change import x2c_picture_change_even


def efg_operators_xmol(xmol, atom_idx, h=1e-4):
    """Raw EFG LL and scaled SS blocks in the X2C working basis.

    Returns full 3x3 component arrays w_ll (3,3,n,n) and w_ss (3,3,n,n), with
    w_ss already multiplied by (1/(2c))^2.
    """
    w_ll = second_origin_derivative(xmol, atom_idx, "int1e_rinv", h=h)
    w_ss = second_origin_derivative(xmol, atom_idx, "int1e_prinvp", h=h)
    w_ll = 0.5 * (w_ll + w_ll.transpose(0, 1, 3, 2))
    w_ss = 0.5 * (w_ss + w_ss.transpose(0, 1, 3, 2))
    c = 0.5 / lib.param.LIGHT_SPEED
    return -w_ll, -w_ss * c * c


def efg_vzz_operator_scalar_pc(mol, mf, atom_idx, h=1e-4):
    """Picture-changed scalar-space EFG Vzz operator (mol basis)."""
    xmol, _ = mf.with_x2c.get_xmol(mol)
    nx = xmol.nao
    w_ll, w_ss = efg_operators_xmol(xmol, atom_idx, h=h)
    out = x2c_picture_change_even(
        mf, w_ll.reshape(9, nx, nx), w_ss.reshape(9, nx, nx)
    ).reshape(3, 3, mol.nao, mol.nao)
    out = 0.5 * (out + out.transpose(0, 1, 3, 2))
    return vzz_component(out)


def efg_vzz_operator_spinorbital_pc(mol, mf, atom_idx, h=1e-4):
    """Picture-changed spin-orbital EFG Vzz operator (GHF-X2C, 2n x 2n mol basis)."""
    xmol, _ = mf.with_x2c.get_xmol(mol)
    nx = xmol.nao
    w_ll, w_ss = efg_operators_xmol(xmol, atom_idx, h=h)
    Vll = np.stack([np.kron(I2, w_ll[a, b]) for a in range(3) for b in range(3)])
    Vss = np.stack([np.kron(I2, w_ss[a, b]) for a in range(3) for b in range(3)])
    out = x2c_picture_change_even(mf, Vll, Vss).reshape(
        3, 3, 2 * mol.nao, 2 * mol.nao)
    out = 0.5 * (out + out.conj().transpose(0, 1, 3, 2))
    return vzz_component(out)
