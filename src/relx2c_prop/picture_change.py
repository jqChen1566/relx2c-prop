"""X2C picture-change wrappers for even and odd property operators."""

import numpy as np


def x2c_picture_change_even(mf, v_ll, w_ss):
    """Picture change of even operator [[v_ll, 0], [0, w_ss]].

    Inputs are matrices in the (uncontracted) X2C basis expected by
    `mf.with_x2c.picture_change`; leading component axes are supported.
    """
    return mf.with_x2c.picture_change(even_operator=(v_ll, w_ss))


def x2c_picture_change_odd(mf, p_ul):
    """Picture change of odd operator [[0, p_ul], [p_ul^dagger, 0]]."""
    return mf.with_x2c.picture_change(even_operator=(None, None), odd_operator=p_ul)


def _dag(a):
    return np.swapaxes(a.conj(), -1, -2)


def manual_x2c_odd(x, r, p, contr=None):
    """Explicit odd-operator X2C transform r^dag (X^dag p^dag + p X) r.

    Parameters
    ----------
    x, r : ndarray (n, n)
        X2C X and renormalization R matrices (complex allowed).
    p : ndarray (..., n, n)
        Upper-right (UL) block in the X2C working basis.
    contr : ndarray (n, m), optional
        Contraction matrix from the X2C working basis to the target basis.
    """
    x = np.asarray(x)
    r = np.asarray(r)
    p = np.asarray(p)
    h = np.einsum("ij,...jk->...ik", _dag(x), _dag(p)) + np.einsum("...ij,jk->...ik", p, x)
    out = np.einsum("ij,...jk,kl->...il", _dag(r), h, r)
    if contr is not None:
        contr = np.asarray(contr)
        out = np.einsum("pi,...pq,qj->...ij", contr.conj(), out, contr)
    return out
