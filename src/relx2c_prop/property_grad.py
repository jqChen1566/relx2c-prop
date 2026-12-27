"""Analytic nuclear derivatives of GHF-X2C picture-changed property operators.

The X2C picture-change map for a raw block operator in the uncontracted
spin-orbital basis is

    even:  O = R^dag (V_LL + X^dag W_SS X) R
    odd:   O = R^dag (X^dag P^dag + P X) R

with X and R obtained from the same spin-orbital X2C generalized eigenproblem as
the GHF-X2C hcore Hamiltonian.  This module provides:

- `ghf_x2c_xr_derivatives`: X0/R0 and analytic X1/R1 for selected atoms;
- `picture_change_even_with_derivatives`,
  `picture_change_odd_with_derivatives`: values and nuclear derivatives of the
  picture-changed operators in the contracted spin-orbital basis;
- analytic/semi-analytic nuclear derivatives of the raw EFG Vzz (LL analytic,
  SS fully analytic when fifth-order libcint rinv integrals are exposed,
  otherwise analytic basis-center derivative plus origin-only central
  difference, as in `integrals.analytic_ss_vzz_derivative`) and magnetic
  hyperfine (odd) blocks;
- `efg_vzz_operator_and_derivatives`,
  `hyperfine_operator_and_derivatives`, and helpers assembling the
  orbital-relaxed property gradient
  d<O>/dR = Tr[(dO/dR) P0] + Tr[O (dP/dR)] using analytic CPHF density
  responses.
"""

import numpy as np
import scipy.linalg
from pyscf import gto, lib
from pyscf.symm import sph
from pyscf.x2c import x2c

from .constants import F_PREF, I2, PAULI
from .integrals import (
    analytic_rinv_d2,
    analytic_ll_derivatives,
    analytic_ss_w,
    analytic_ss_vzz_derivative,
    hyperfine_raw_blocks,
    second_origin_derivative,
    vzz_component,
    LEVI_CIVITA,
)
from .x2c_grad import (
    C_LIGHT,
    _block_diag,
    _r_and_deriv,
    constituent_derivatives,
    constituent_matrices,
)


def _dag(a):
    return np.swapaxes(a.conj(), -1, -2)


def _contract(C, op):
    if C is None:
        return op
    return np.einsum("pi,...pq,qj->...ij", C, op, C)


def ghf_x2c_xr_derivatives(mol, atom_ids=None, verbose=False):
    """Return X0/R0 and analytic nuclear derivatives X1/R1 for GHF-X2C.

    The matrices are in the uncontracted spin-orbital X2C working basis.  The
    returned dict also carries the contraction block `contr_block` mapping the
    working basis to the user's contracted spin-orbital basis.
    """
    if atom_ids is None:
        atom_ids = list(range(mol.natm))
    else:
        atom_ids = list(atom_ids)
    helper = x2c.SpinOrbitalX2CHelper(mol)
    xmol, contr = helper.get_xmol(mol)
    S, T, V, W = constituent_matrices(xmol)
    nso = S.shape[0]
    c = C_LIGHT
    h0 = np.zeros((2 * nso, 2 * nso), dtype=complex)
    m0 = np.zeros_like(h0)
    h0[:nso, :nso] = V
    h0[:nso, nso:] = T
    h0[nso:, :nso] = T
    h0[nso:, nso:] = W / (4 * c * c) - T
    m0[:nso, :nso] = S
    m0[nso:, nso:] = T / (2 * c * c)

    e0, c0 = scipy.linalg.eigh(h0, m0)
    cl0 = c0[:nso, nso:]
    cs0 = c0[nso:, nso:]
    X0 = scipy.linalg.solve(cl0.T, cs0.T).T
    s_nesc0 = S + X0.conj().T @ (T @ X0) * (0.5 / (c * c))
    R0, _ = _r_and_deriv(S, s_nesc0, np.zeros_like(S), np.zeros_like(S))

    if verbose:
        x_ref = helper.get_xmat(xmol)
        print("X0 vs helper.get_xmat", np.max(np.abs(X0 - x_ref)))

    if contr is not None:
        C_t = _block_diag(contr)
    elif helper.basis is not None:
        s22 = xmol.intor_symmetric("int1e_ovlp")
        s21 = gto.intor_cross("int1e_ovlp", xmol, mol)
        C_t = _block_diag(lib.cho_solve(s22, s21))
    else:
        C_t = None

    epq = e0[:, None] - e0[None, :]
    degen_mask = np.abs(epq) < 1e-7
    epq[degen_mask] = 1e200
    x1_list = np.empty((len(atom_ids), 3, nso, nso), dtype=complex)
    r1_list = np.empty_like(x1_list)
    for iia, ia in enumerate(atom_ids):
        S1, T1, V1, W1 = constituent_derivatives(xmol, ia)
        h1_ao = np.zeros((3, 2 * nso, 2 * nso), dtype=complex)
        m1_ao = np.zeros_like(h1_ao)
        for ic in range(3):
            h1_ao[ic, :nso, :nso] = V1[ic]
            h1_ao[ic, :nso, nso:] = T1[ic]
            h1_ao[ic, nso:, :nso] = T1[ic]
            h1_ao[ic, nso:, nso:] = W1[ic] / (4 * c * c) - T1[ic]
            m1_ao[ic, :nso, :nso] = S1[ic]
            m1_ao[ic, nso:, nso:] = T1[ic] / (2 * c * c)

        h1_mo = lib.einsum("pi,xpq,qj->xij", c0.conj(), h1_ao, c0)
        s1_mo = lib.einsum("pi,xpq,qj->xij", c0.conj(), m1_ao, c0)
        f1 = h1_mo[:, :, nso:] - s1_mo[:, :, nso:] * e0[nso:][None, None, :]
        c1 = f1 / -epq[:, nso:][None, :, :]
        c1_ao = lib.einsum("pq,xqi->xpi", c0, c1)
        cl1 = c1_ao[:, :nso, :]
        cs1 = c1_ao[:, nso:, :]
        x1 = np.empty((3, nso, nso), dtype=complex)
        for ic in range(3):
            tmp = cs1[ic] - X0 @ cl1[ic]
            x1[ic] = scipy.linalg.solve(cl0.T, tmp.T).T

        t0x0 = T @ X0 * (0.5 / (c * c))
        s_nesc1 = np.empty((3, nso, nso), dtype=complex)
        for ic in range(3):
            term = x1[ic].conj().T @ t0x0
            s_nesc1[ic] = (term + term.conj().T
                           + X0.conj().T @ m1_ao[ic, nso:, nso:] @ X0
                           + S1[ic])
        for ic in range(3):
            _, R1 = _r_and_deriv(S, s_nesc0, S1[ic], s_nesc1[ic])
            r1_list[iia, ic] = R1
        x1_list[iia] = x1

    return {
        "x0": X0, "r0": R0, "x1": x1_list, "r1": r1_list,
        "helper": helper, "xmol": xmol, "contr_block": C_t,
        "S": S, "T": T, "V": V, "W": W, "nso": nso,
        "atom_ids": atom_ids, "e0": e0, "c0": c0,
    }


def _xr_value_data(mol):
    """X0/R0 and contraction for geometry-only property values (no X1/R1)."""
    helper = x2c.SpinOrbitalX2CHelper(mol)
    xmol, contr = helper.get_xmol(mol)
    S, T, V, W = constituent_matrices(xmol)
    nso = S.shape[0]
    c = C_LIGHT
    h0 = np.zeros((2 * nso, 2 * nso), dtype=complex)
    m0 = np.zeros_like(h0)
    h0[:nso, :nso] = V
    h0[:nso, nso:] = T
    h0[nso:, :nso] = T
    h0[nso:, nso:] = W / (4 * c * c) - T
    m0[:nso, :nso] = S
    m0[nso:, nso:] = T / (2 * c * c)
    e0, c0 = scipy.linalg.eigh(h0, m0)
    cl0 = c0[:nso, nso:]
    cs0 = c0[nso:, nso:]
    X0 = scipy.linalg.solve(cl0.T, cs0.T).T
    s_nesc0 = S + X0.conj().T @ (T @ X0) * (0.5 / (c * c))
    R0, _ = _r_and_deriv(S, s_nesc0, np.zeros_like(S), np.zeros_like(S))
    if contr is not None:
        C_t = _block_diag(contr)
    elif helper.basis is not None:
        s22 = xmol.intor_symmetric("int1e_ovlp")
        s21 = gto.intor_cross("int1e_ovlp", xmol, mol)
        C_t = _block_diag(lib.cho_solve(s22, s21))
    else:
        C_t = None
    return {"x0": X0, "r0": R0, "helper": helper, "xmol": xmol,
            "contr_block": C_t, "S": S, "T": T, "V": V, "W": W, "nso": nso}


def _pc_even_matrix(x0, r0, vll, vss):
    h = vll + _dag(x0) @ vss @ x0
    return _dag(r0) @ h @ r0


def _pc_even_deriv_matrix(x0, r0, x1, r1, vll, vss, dvll, dvss):
    h = vll + _dag(x0) @ vss @ x0
    h1 = (dvll + _dag(x1) @ vss @ x0 + _dag(x0) @ dvss @ x0
          + _dag(x0) @ vss @ x1)
    return _dag(r1) @ h @ r0 + _dag(r0) @ h1 @ r0 + _dag(r0) @ h @ r1


def picture_change_even_with_derivatives(xr, vll, vss, dvll, dvss):
    """Picture-changed even operator and its nuclear derivatives (contracted).

    vll, vss : ndarray (..., n, n) in the uncontracted spin-orbital basis.
    dvll, dvss : ndarray (natom, 3, ..., n, n) matching xr['atom_ids'].
    Returns (op0[..., m, m], op1[natom, 3, ..., m, m]).
    """
    x0, r0, x1, r1 = xr["x0"], xr["r0"], xr["x1"], xr["r1"]
    natm, ncoord = x1.shape[:2]
    lead = vll.shape[:-2]
    n = vll.shape[-1]
    m_lead = int(np.prod(lead)) if len(lead) else 1
    vllm = vll.reshape(m_lead, n, n)
    vssm = vss.reshape(m_lead, n, n)
    dvllm = dvll.reshape(natm, ncoord, m_lead, n, n)
    dvssm = dvss.reshape(natm, ncoord, m_lead, n, n)
    out0 = np.empty((m_lead, n, n), dtype=complex)
    out1 = np.empty((natm, ncoord, m_lead, n, n), dtype=complex)
    for iop in range(m_lead):
        out0[iop] = _pc_even_matrix(x0, r0, vllm[iop], vssm[iop])
        for ia in range(natm):
            for ic in range(ncoord):
                out1[ia, ic, iop] = _pc_even_deriv_matrix(
                    x0, r0, x1[ia, ic], r1[ia, ic],
                    vllm[iop], vssm[iop], dvllm[ia, ic, iop], dvssm[ia, ic, iop])
    C = xr["contr_block"]
    out0 = _contract(C, out0)
    out1 = _contract(C, out1)
    out0 = out0.reshape(lead + out0.shape[-2:])
    out1 = out1.reshape((natm, ncoord) + lead + out1.shape[-2:])
    return out0, out1


def _pc_odd_matrix(x0, r0, p):
    h = _dag(x0) @ _dag(p) + p @ x0
    return _dag(r0) @ h @ r0


def _pc_odd_deriv_matrix(x0, r0, x1, r1, p, dp):
    h = _dag(x0) @ _dag(p) + p @ x0
    h1 = (_dag(x1) @ _dag(p) + _dag(x0) @ _dag(dp) + dp @ x0 + p @ x1)
    return _dag(r1) @ h @ r0 + _dag(r0) @ h1 @ r0 + _dag(r0) @ h @ r1


def picture_change_odd_with_derivatives(xr, p, dp):
    """Picture-changed odd operator and its nuclear derivatives (contracted).

    p : ndarray (..., n, n) upper-right block in the uncontracted spin-orbital basis.
    dp : ndarray (natom, 3, ..., n, n) matching xr['atom_ids'].
    """
    x0, r0, x1, r1 = xr["x0"], xr["r0"], xr["x1"], xr["r1"]
    natm, ncoord = x1.shape[:2]
    lead = p.shape[:-2]
    n = p.shape[-1]
    m_lead = int(np.prod(lead)) if len(lead) else 1
    pm = p.reshape(m_lead, n, n)
    dpm = dp.reshape(natm, ncoord, m_lead, n, n)
    out0 = np.empty((m_lead, n, n), dtype=complex)
    out1 = np.empty((natm, ncoord, m_lead, n, n), dtype=complex)
    for iop in range(m_lead):
        out0[iop] = _pc_odd_matrix(x0, r0, pm[iop])
        for ia in range(natm):
            for ic in range(ncoord):
                out1[ia, ic, iop] = _pc_odd_deriv_matrix(
                    x0, r0, x1[ia, ic], r1[ia, ic],
                    pm[iop], dpm[ia, ic, iop])
    C = xr["contr_block"]
    out0 = _contract(C, out0)
    out1 = _contract(C, out1)
    out0 = out0.reshape(lead + out0.shape[-2:])
    out1 = out1.reshape((natm, ncoord) + lead + out1.shape[-2:])
    return out0, out1


def efg_vzz_raw_operators(xmol, atom_idx):
    """Raw EFG Vzz LL/SS spatial blocks in the uncontracted basis.

    The returned electronic blocks carry the electrostatic sign, i.e. the
    electronic EFG contribution is ``Tr(W_e P)`` with ``W_e`` having the
    opposite sign to the positive-definite kernel ``d^2(1/r)``, so that the
    physical total is ``nuclear_efg_zz + Tr(W_e P)``.
    """
    c2 = (0.5 / lib.param.LIGHT_SPEED) ** 2
    w_ll_vzz = -vzz_component(analytic_rinv_d2(xmol, atom_idx))
    w_ss_vzz = -vzz_component(analytic_ss_w(xmol, atom_idx)) * c2
    return w_ll_vzz, w_ss_vzz


def efg_vzz_raw_operators_and_derivatives(xmol, atom_idx, h_origin=1e-4):
    """Raw EFG Vzz LL/SS spatial blocks and their nuclear derivatives."""
    w_ll_vzz, w_ss_vzz = efg_vzz_raw_operators(xmol, atom_idx)
    dw_ll = analytic_ll_derivatives(xmol, atom_idx)
    dw_ll_vzz = -(2.0 * dw_ll[:, :, 2, 2] - dw_ll[:, :, 0, 0]
                  - dw_ll[:, :, 1, 1]) / 3.0
    c2 = (0.5 / lib.param.LIGHT_SPEED) ** 2
    dw_ss_vzz_raw, _ = analytic_ss_vzz_derivative(
        xmol, atom_idx, h_origin=h_origin)
    dw_ss_vzz = -dw_ss_vzz_raw * c2
    return w_ll_vzz, w_ss_vzz, dw_ll_vzz, dw_ss_vzz


def efg_vzz_spinor_raw_operators(xmol, atom_idx, h_origin=1e-5):
    """Raw spin-dependent EFG Vzz LL/SS blocks in the spin-orbital basis.

    The four-component EFG small-component block is
    ``c^2 <sigma.p mu | r_K^{-1} | sigma.p nu>`` and contains spin-dependent
    spin-orbit cross components.  It therefore cannot be obtained by lifting
    the spin-free spatial ``int1e_prinvp`` block with ``kron(I2, W)``.

    Both LL and SS origin-second-derivative tensors are evaluated directly in
    the spinor RKB basis using ``int1e_rinv_spinor`` and
    ``int1e_sprinvsp_spinor``, contracted to Vzz, Hermitized, and transformed
    to the PySCF spin-orbital working basis with
    ``T = vstack(sph2spinor_coeff(xmol))``::

        wll_so = T wll_sp T^dag
        wss_so = T (c^2 wss_sp) T^dag

    Returns two Hermitian ``(2*nao, 2*nao)`` complex arrays ``(wll_so, wss_so)``.
    ``h_origin=1e-5`` bohr is the validated default for origin central
    differences; steep heavy-element bases may show 0.005-0.01 a.u. drift over
    1e-4..3e-6 bohr in origin finite-difference step scans.
    """
    c2 = (0.5 / lib.param.LIGHT_SPEED) ** 2
    wll_sp = -vzz_component(second_origin_derivative(
        xmol, atom_idx, "int1e_rinv_spinor", h=h_origin))
    wss_sp = -vzz_component(second_origin_derivative(
        xmol, atom_idx, "int1e_sprinvsp_spinor", h=h_origin))
    wll_sp = 0.5 * (wll_sp + _dag(wll_sp))
    wss_sp = 0.5 * (wss_sp + _dag(wss_sp)) * c2
    ca, cb = sph.sph2spinor_coeff(xmol)
    T = np.vstack([ca, cb])
    wll_so = T @ wll_sp @ _dag(T)
    wss_so = T @ wss_sp @ _dag(T)
    return 0.5 * (wll_so + _dag(wll_so)), 0.5 * (wss_so + _dag(wss_so))


def _efg_vzz_spinor_raw_derivatives_fd(xmol, atom_ids, atom_idx,
                                       h_origin=1e-5, h_geom=1e-3):
    """Geometry central-difference derivatives of raw spinor EFG blocks.

    Returns ``(dwll, dwss)`` with shape
    ``(len(atom_ids), 3, 2*nao, 2*nao)``.  Only raw spinor integral blocks are
    finite-differenced; the X2C X/R and picture-change derivatives are handled
    analytically by ``ghf_x2c_xr_derivatives``/`picture_change_even_with_derivatives`.
    """
    coords0 = np.asarray(xmol.atom_coords(unit="Bohr"), dtype=float)
    n2 = 2 * xmol.nao
    dwll = np.empty((len(atom_ids), 3, n2, n2), dtype=complex)
    dwss = np.empty_like(dwll)
    for iia, ia in enumerate(atom_ids):
        for ic in range(3):
            cp = coords0.copy()
            cm = coords0.copy()
            cp[ia, ic] += h_geom
            cm[ia, ic] -= h_geom
            xp = xmol.copy()
            xm = xmol.copy()
            xp.set_geom_(cp, unit="Bohr")
            xm.set_geom_(cm, unit="Bohr")
            wll_p, wss_p = efg_vzz_spinor_raw_operators(
                xp, atom_idx, h_origin=h_origin)
            wll_m, wss_m = efg_vzz_spinor_raw_operators(
                xm, atom_idx, h_origin=h_origin)
            dwll[iia, ic] = (wll_p - wll_m) / (2.0 * h_geom)
            dwss[iia, ic] = (wss_p - wss_m) / (2.0 * h_geom)
    return dwll, dwss


def efg_vzz_spinor_operator_value(mol, mf=None, atom_idx=0, h_origin=1e-5):
    """GHF-X2C picture-changed EFG Vzz with the spin-dependent spinor SS block.

    When ``mf`` is an X2C mean-field object, its cached ``with_x2c`` helper
    (``get_xmol`` and ``picture_change``) is reused; this avoids rebuilding the
    X2C generalized eigenproblem and is essential for large heavy-element
    systems.  With ``mf=None`` the X0/R0 problem is rebuilt directly.
    """
    if mf is not None and hasattr(mf, "with_x2c"):
        xmol = mf.with_x2c.get_xmol(mol)[0]
        wll, wss = efg_vzz_spinor_raw_operators(
            xmol, atom_idx, h_origin=h_origin)
        O = mf.with_x2c.picture_change(even_operator=(wll, wss))
        return 0.5 * (O + O.conj().T)
    xr = _xr_value_data(mol)
    wll, wss = efg_vzz_spinor_raw_operators(
        xr["xmol"], atom_idx, h_origin=h_origin)
    O = _contract(xr["contr_block"], _pc_even_matrix(
        xr["x0"], xr["r0"], wll, wss))
    return 0.5 * (O + O.conj().T)


def efg_vzz_operator_value(mol, mf=None, atom_idx=0, h_origin=None,
                           spinor=True):
    """GHF-X2C picture-changed EFG Vzz operator value (no derivative).

    ``spinor=True`` (default) uses the complete spin-dependent spinor SS
    operator.  ``spinor=False`` retains the legacy spin-free ``int1e_prinvp``
    lift for historical comparisons; the two differ strongly for heavy atoms.
    """
    if h_origin is None:
        h_origin = 1e-5 if spinor else 1e-4
    if spinor:
        return efg_vzz_spinor_operator_value(
            mol, mf=mf, atom_idx=atom_idx, h_origin=h_origin)
    if mf is not None and hasattr(mf, "with_x2c"):
        xmol = mf.with_x2c.get_xmol(mol)[0]
        wll, wss = efg_vzz_raw_operators(xmol, atom_idx)
        O = mf.with_x2c.picture_change(
            even_operator=(np.kron(I2, wll), np.kron(I2, wss)))
        return 0.5 * (O + O.conj().T)
    xr = _xr_value_data(mol)
    wll, wss = efg_vzz_raw_operators(xr["xmol"], atom_idx)
    Vll = np.kron(I2, wll)
    Vss = np.kron(I2, wss)
    O = _contract(xr["contr_block"], _pc_even_matrix(
        xr["x0"], xr["r0"], Vll, Vss))
    return 0.5 * (O + O.conj().T)


def efg_vzz_operator_and_derivatives(mol, mf, atom_idx=0, h_origin=None,
                                     xr=None, spinor=True, h_geom=1e-3):
    """GHF-X2C picture-changed EFG Vzz operator and its nuclear derivatives.

    Returns (W0, W1) in the contracted spin-orbital basis (2*nao_mol x 2*nao_mol),
    with W1 indexed [atom/coord matching xr['atom_ids'], 3, ...].

    With ``spinor=True`` (default), the corrected spin-dependent spinor SS
    operator is used; its raw spinor block is differentiated by central
    differences in nuclear geometry (``h_geom``) while X/R and picture-change
    derivatives remain analytic.  ``spinor=False`` retains the legacy
    spin-free analytic LL/SS path.  ``h_origin`` defaults to 1e-5 (spinor) or
    1e-4 (spin-free).
    """
    if xr is None:
        xr = ghf_x2c_xr_derivatives(mol)
    if h_origin is None:
        h_origin = 1e-5 if spinor else 1e-4
    xmol = xr["xmol"]
    sel = list(xr["atom_ids"])
    if spinor:
        wll, wss = efg_vzz_spinor_raw_operators(
            xmol, atom_idx, h_origin=h_origin)
        dwll_all, dwss_all = _efg_vzz_spinor_raw_derivatives_fd(
            xmol, sel, atom_idx, h_origin=h_origin, h_geom=h_geom)
        O0, O1 = picture_change_even_with_derivatives(
            xr, wll, wss, dwll_all, dwss_all)
    else:
        wll, wss, dwll, dwss = efg_vzz_raw_operators_and_derivatives(
            xmol, atom_idx, h_origin=h_origin)
        n = xmol.nao
        Vll = np.kron(I2, wll)
        Vss = np.kron(I2, wss)
        natm = dwll.shape[0]
        dVll = np.empty((natm, 3, 2 * n, 2 * n), dtype=complex)
        dVss = np.empty_like(dVll)
        for ia in range(natm):
            for ic in range(3):
                dVll[ia, ic] = np.kron(I2, dwll[ia, ic])
                dVss[ia, ic] = np.kron(I2, dwss[ia, ic])
        dVll = dVll[sel]
        dVss = dVss[sel]
        O0, O1 = picture_change_even_with_derivatives(
            xr, Vll, Vss, dVll, dVss)
    O0 = 0.5 * (O0 + O0.conj().T)
    O1 = 0.5 * (O1 + _dag(O1))
    return O0, O1


def hyperfine_raw_derivatives(xmol, atom_idx):
    """Analytic nuclear derivatives of the raw hyperfine D[v,u] blocks.

    The returned array has shape (natm, 3, 3, 3, n, n):
    [atom, cart_derivative, v, u, mu, nu].  Basis-center derivatives use the
    fourth-order integrals int1e_ipiprinvip and int1e_ipipiprinv; translation
    invariance supplies the derivative for the origin atom atom_idx.
    """
    origin = xmol.atom_coord(atom_idx, unit="Bohr")
    m = xmol.copy()
    m.set_rinv_origin(origin)
    n = m.nao
    natm = m.natm
    taab = m.intor("int1e_ipiprinvip", comp=27).reshape(3, 3, 3, n, n)
    taaa = m.intor("int1e_ipipiprinv", comp=27).reshape(3, 3, 3, n, n)
    aos = m.aoslice_by_atom()
    B = np.zeros((natm, 3, 3, 3, n, n))
    for iatom in range(natm):
        mask = np.zeros(n, dtype=bool)
        mask[aos[iatom, 2]:aos[iatom, 3]] = True
        mask_mu = mask[:, None]
        mask_nu = mask[None, :]
        for ic in range(3):
            for v in range(3):
                for u in range(3):
                    row = taab[ic, v, u] + taab[v, u, ic].T
                    col = taab[ic, u, v].T + taaa[ic, v, u].T
                    B[iatom, ic, v, u] = (-row * mask_mu
                                          - col * mask_nu)
    dD = B.copy()
    dD[atom_idx] = -np.sum(np.delete(B, atom_idx, axis=0), axis=0)
    return dD


def hyperfine_raw_blocks_and_derivatives(xmol, atom_idx):
    """Raw (D, C, M) hyperfine blocks and their nuclear derivatives."""
    D, C, M = hyperfine_raw_blocks(xmol, atom_idx)
    dD = hyperfine_raw_derivatives(xmol, atom_idx)
    natm = dD.shape[0]
    trD1 = dD[:, :, 0, 0] + dD[:, :, 1, 1] + dD[:, :, 2, 2]
    dC = np.empty_like(dD)
    for v in range(3):
        for u in range(3):
            dC[:, :, v, u] = dD[:, :, v, u]
            if v == u:
                dC[:, :, v, u] = dC[:, :, v, u] - trD1
    dM = np.empty((natm, 3, 3) + D.shape[-2:], dtype=D.dtype)
    for u in range(3):
        acc = np.zeros_like(dD[:, :, 0, 0])
        for a in range(3):
            for b in range(3):
                if LEVI_CIVITA[u, a, b] != 0.0:
                    acc += LEVI_CIVITA[u, a, b] * dD[:, :, a, b]
        dM[:, :, u] = acc
    return D, C, M, dD, dC, dM


def hyperfine_operator_value(mol, mf=None, atom_idx=0):
    """GHF-X2C picture-changed full hyperfine operators (value only)."""
    xr = _xr_value_data(mol)
    xmol = xr["xmol"]
    D, C, M = hyperfine_raw_blocks(xmol, atom_idx)
    n = xmol.nao
    nso = 2 * n
    P_raw = np.zeros((3, nso, nso), dtype=complex)
    for u in range(3):
        P_raw[u] += np.kron(I2, (-1j * F_PREF) * M[u])
        for v in range(3):
            P_raw[u] += np.kron(PAULI[v], F_PREF * C[v, u])
    out = []
    for u in range(3):
        O = _contract(xr["contr_block"],
                      _pc_odd_matrix(xr["x0"], xr["r0"], P_raw[u]))
        out.append(0.5 * (O + O.conj().T))
    return np.asarray(out)


def hyperfine_operator_and_derivatives(mol, mf, atom_idx=0, xr=None):
    """GHF-X2C picture-changed magnetic hyperfine operators and derivatives.

    Returns (O0, O1), where O0[u] is the full hyperfine operator for nuclear
    moment component u (3, nso_cont, nso_cont) and O1 has shape
    (natom, 3, 3, nso_cont, nso_cont) matching xr['atom_ids'].
    """
    if xr is None:
        xr = ghf_x2c_xr_derivatives(mol)
    xmol = xr["xmol"]
    D, C, M, dD, dC, dM = hyperfine_raw_blocks_and_derivatives(xmol, atom_idx)
    n = xmol.nao
    nso = 2 * n
    natm = dD.shape[0]
    P_raw = np.zeros((3, nso, nso), dtype=complex)
    dP_raw = np.zeros((natm, 3, 3, nso, nso), dtype=complex)
    for u in range(3):
        pso = np.kron(I2, (-1j * F_PREF) * M[u])
        P_raw[u] += pso
        for ia in range(natm):
            for ic in range(3):
                dP_raw[ia, ic, u] += np.kron(
                    I2, (-1j * F_PREF) * dM[ia, ic, u])
        for v in range(3):
            spin = np.kron(PAULI[v], F_PREF * C[v, u])
            P_raw[u] += spin
            for ia in range(natm):
                for ic in range(3):
                    dP_raw[ia, ic, u] += np.kron(
                        PAULI[v], F_PREF * dC[ia, ic, v, u])
    sel = list(xr["atom_ids"])
    dP_raw = dP_raw[sel]
    O0, O1 = picture_change_odd_with_derivatives(xr, P_raw, dP_raw)
    O0 = 0.5 * (O0 + _dag(O0))
    O1 = 0.5 * (O1 + _dag(O1))
    return O0, O1


def nuclear_efg_vzz_derivatives(mol, atom_idx):
    """Analytic nuclear derivative of the point-nuclear EFG Vzz at atom_idx."""
    coords = mol.atom_coords(unit="Bohr")
    z = mol.atom_charges()
    natm = mol.natm
    out = np.zeros((natm, 3))
    for j in range(natm):
        if j == atom_idx:
            continue
        d = coords[atom_idx] - coords[j]
        r = np.linalg.norm(d)
        ez = np.zeros(3); ez[2] = 1.0
        grad_d = ((6.0 * d[2] * ez + 3.0 * d) / r**5
                  - 15.0 * d[2]**2 * d / r**7)
        out[atom_idx] += z[j] * grad_d
        out[j] -= z[j] * grad_d
    return out


def orbital_relaxed_property_gradient(W0, W1, P0, P1s):
    """d Tr(W P)/dR = Tr[(dW/dR) P0] + Tr[W (dP/dR)] for scalar W.

    W1 and P1s have shape (natom, 3, n, n).  Returns a real array (natom, 3).
    """
    g_op = np.einsum("...ij,ji->...", W1, P0).real
    g_rho = np.einsum("ij,...ji->...", W0, P1s).real
    return g_op + g_rho


def ghf_x2c_efg_vzz_property_gradient(mol, mf, atom_idx=0, P1s=None,
                                      include_nuclear=True, h_origin=None,
                                      xr=None, spinor=True, h_geom=1e-3):
    """Orbital-relaxed GHF-X2C EFG Vzz property gradient d<Vzz>/dR.

    Returns (gradient[natom,3], W0, W1, P1s).  `P1s` are static CPHF density
    responses to nuclear displacements (analytic h1/s1 and overlap derivatives).
    ``spinor`` and ``h_geom`` are forwarded to
    ``efg_vzz_operator_and_derivatives``.
    """
    if xr is None:
        xr = ghf_x2c_xr_derivatives(mol, atom_ids=list(range(mol.natm)))
    if P1s is None:
        from .response import ghf_x2c_geometry_cphf_responses
        P1s = ghf_x2c_geometry_cphf_responses(
            mol, mf, atom_ids=xr["atom_ids"])
    W0, W1 = efg_vzz_operator_and_derivatives(
        mol, mf, atom_idx=atom_idx, h_origin=h_origin, xr=xr,
        spinor=spinor, h_geom=h_geom)
    P0 = mf.make_rdm1()
    g = orbital_relaxed_property_gradient(W0, W1, P0, P1s)
    if include_nuclear:
        g = g + nuclear_efg_vzz_derivatives(mol, atom_idx)[xr["atom_ids"]]
    return g, W0, W1, P1s


def ghf_x2c_hyperfine_property_gradients(mol, mf, atom_idx=0,
                                         components=(0, 1, 2), P1s=None,
                                         xr=None):
    """Orbital-relaxed GHF-X2C magnetic hyperfine property gradients.

    Returns (gradients[len(components), natom, 3], O0, O1, P1s), where O0[u]
    is the full picture-changed hyperfine operator for nuclear component u and
    gradients are d Tr(O_u P)/dR.
    """
    if xr is None:
        xr = ghf_x2c_xr_derivatives(mol, atom_ids=list(range(mol.natm)))
    if P1s is None:
        from .response import ghf_x2c_geometry_cphf_responses
        P1s = ghf_x2c_geometry_cphf_responses(
            mol, mf, atom_ids=xr["atom_ids"])
    O0, O1 = hyperfine_operator_and_derivatives(
        mol, mf, atom_idx=atom_idx, xr=xr)
    P0 = mf.make_rdm1()
    grads = np.empty((len(components), len(xr["atom_ids"]), 3))
    for i, u in enumerate(components):
        g_op = np.einsum("...ij,ji->...", O1[:, :, u], P0).real
        g_rho = np.einsum("ij,...ji->...", O0[u], P1s).real
        grads[i] = g_op + g_rho
    return grads, O0, O1, P1s
