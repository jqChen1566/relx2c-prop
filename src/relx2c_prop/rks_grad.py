"""Analytic nuclear derivatives for spin-free X2C-RKS and CPKS property gradients.

The Fock-derivative assembly targets closed-shell RKS references built with
PySCF's spin-free X2C helper (``dft.RKS(mol).x2c()``).  One-electron X2C
hcore derivatives and two-electron Coulomb/exchange integral derivatives are
analytic; the GGA exchange-correlation potential derivative is analytic at
fixed reference density.  By default it also includes the atom-centred Becke
grid coordinate and weight response, matching a displaced-geometry SCF; with
``grid_response=False`` the grid is held fixed, matching the convention of
PySCF's default RKS nuclear gradients (``Gradients.grid_response = False``).
The XC response kernel itself is handled analytically by
:func:`relx2c_prop.response.rks_cpks_responses` through ``mf.gen_response``.
Non-local VV10/NLC potential derivatives follow the same ``grid_response``
switch: ``True`` uses PySCF's nlcgrid-response kernel and ``False`` holds the
nlcgrid coordinates and weights fixed (:mod:`relx2c_prop.nlc_grad`).
"""

from types import SimpleNamespace

import numpy as np
import scipy.linalg
from pyscf import gto, lib
from pyscf.grad.rks import grids_response_cc
from pyscf.x2c import sfx2c1e_grad
from pyscf.x2c.sfx2c1e import SpinFreeX2CHelper

from .property_grad import (
    efg_vzz_raw_operators,
    efg_vzz_raw_operators_and_derivatives,
    nuclear_efg_vzz_derivatives,
    orbital_relaxed_property_gradient,
    picture_change_even_with_derivatives,
)
from .response import rks_cpks_responses
from .x2c_grad import _r_and_deriv, _two_e_derivative_tensor

C_LIGHT = lib.param.LIGHT_SPEED

__all__ = [
    "spin_free_x2c_xr_derivatives",
    "spin_free_overlap_derivatives",
    "spin_free_two_e_potential_derivatives",
    "vnlc_potential_derivatives",
    "rks_xc_potential_derivatives",
    "rks_gga_xc_potential_derivatives",
    "rks_x2c_fock_derivatives",
    "rks_x2c_efg_vzz_operator_and_derivatives",
    "rks_x2c_cpks_efg_vzz_property_gradient",
]


def spin_free_x2c_xr_derivatives(mol, atom_ids=None, helper=None):
    """Spin-free X2C decoupling matrices X0/R0 and analytic X1/R1.

    The returned dict mirrors :func:`relx2c_prop.property_grad.ghf_x2c_xr_derivatives`
    for the one-component (spin-free) X2C transformation in the uncontracted
    working basis ``xmol``.  ``contr_block`` maps that basis to the user's
    orbital basis.
    """
    if atom_ids is None:
        atom_ids = list(range(mol.natm))
    else:
        atom_ids = list(atom_ids)
    if helper is None:
        helper = SpinFreeX2CHelper(mol)
    if "ATOM" in str(helper.approx).upper():
        raise NotImplementedError(
            "atomic-approximation spin-free X2C derivatives are not implemented")
    xmol, contr = helper.get_xmol(mol)
    S = xmol.intor_symmetric("int1e_ovlp")
    T = xmol.intor_symmetric("int1e_kin")
    V = xmol.intor_symmetric("int1e_nuc")
    W = xmol.intor_symmetric("int1e_pnucp")
    n = S.shape[0]
    c = C_LIGHT
    h0 = np.zeros((2 * n, 2 * n))
    m0 = np.zeros_like(h0)
    h0[:n, :n] = V
    h0[:n, n:] = T
    h0[n:, :n] = T
    h0[n:, n:] = W * (0.25 / c**2) - T
    m0[:n, :n] = S
    m0[n:, n:] = T * (0.5 / c**2)
    e0, c0 = scipy.linalg.eigh(h0, m0)
    cl0 = c0[:n, n:]
    cs0 = c0[n:, n:]
    X0 = scipy.linalg.solve(cl0.T, cs0.T).T
    t0x0 = (T @ X0) * (0.5 / c**2)
    s_nesc0 = S + X0.T @ t0x0
    R0, _ = _r_and_deriv(S, s_nesc0, np.zeros_like(S), np.zeros_like(S))
    c_fw0 = np.vstack((R0, X0 @ R0))
    h0_fw_half = h0 @ c_fw0

    if contr is not None:
        C_t = contr
    elif helper.basis is not None:
        s22 = xmol.intor_symmetric("int1e_ovlp")
        s21 = gto.intor_cross("int1e_ovlp", xmol, mol)
        C_t = lib.cho_solve(s22, s21)
    else:
        C_t = None

    epq = e0[:, None] - e0[None, :]
    degen = np.abs(epq) < 1e-7
    epq[degen] = 1e200

    s1_raw = xmol.intor("int1e_ipovlp", comp=3)
    t1_raw = xmol.intor("int1e_ipkin", comp=3)
    v1_raw = xmol.intor("int1e_ipnuc", comp=3)
    w1_raw = xmol.intor("int1e_ippnucp", comp=3)
    aoslices = xmol.aoslice_by_atom()
    x1_list = np.empty((len(atom_ids), 3, n, n))
    r1_list = np.empty_like(x1_list)
    for iia, ia in enumerate(atom_ids):
        i0, i1 = aoslices[ia][2:4]
        z = xmol.atom_charge(ia)
        with xmol.with_rinv_at_nucleus(ia):
            rinv1 = -z * xmol.intor("int1e_iprinv", comp=3)
            prinvp1 = -z * xmol.intor("int1e_ipprinvp", comp=3)
        rinv1[:, i0:i1, :] -= v1_raw[:, i0:i1, :]
        prinvp1[:, i0:i1, :] -= w1_raw[:, i0:i1, :]
        S1 = np.empty((3, n, n))
        T1 = np.empty_like(S1)
        V1 = np.empty_like(S1)
        W1 = np.empty_like(S1)
        for ic in range(3):
            scc = np.zeros((n, n))
            tcc = np.zeros((n, n))
            scc[i0:i1, :] = -s1_raw[ic, i0:i1, :]
            scc[:, i0:i1] -= s1_raw[ic, i0:i1, :].T
            tcc[i0:i1, :] = -t1_raw[ic, i0:i1, :]
            tcc[:, i0:i1] -= t1_raw[ic, i0:i1, :].T
            S1[ic] = scc
            T1[ic] = tcc
            V1[ic] = rinv1[ic] + rinv1[ic].T
            W1[ic] = prinvp1[ic] + prinvp1[ic].T
        h1_ao = np.zeros((3, 2 * n, 2 * n))
        m1_ao = np.zeros_like(h1_ao)
        for ic in range(3):
            h1_ao[ic, :n, :n] = V1[ic]
            h1_ao[ic, :n, n:] = T1[ic]
            h1_ao[ic, n:, :n] = T1[ic]
            h1_ao[ic, n:, n:] = W1[ic] * (0.25 / c**2) - T1[ic]
            m1_ao[ic, :n, :n] = S1[ic]
            m1_ao[ic, n:, n:] = T1[ic] * (0.5 / c**2)
        h1_mo = np.einsum("pi,xpq,qj->xij", c0, h1_ao, c0)
        s1_mo = np.einsum("pi,xpq,qj->xij", c0, m1_ao, c0)
        f1 = h1_mo[:, :, n:] - s1_mo[:, :, n:] * e0[n:][None, None, :]
        c1 = f1 / -epq[None, :, n:]
        c1_ao = np.einsum("pq,xqi->xpi", c0, c1)
        cl1 = c1_ao[:, :n]
        cs1 = c1_ao[:, n:]
        x1 = np.empty((3, n, n))
        for ic in range(3):
            tmp = cs1[ic] - X0 @ cl1[ic]
            x1[ic] = scipy.linalg.solve(cl0.T, tmp.T).T
        s_nesc1 = np.empty((3, n, n))
        for ic in range(3):
            term = x1[ic].T @ t0x0
            s_nesc1[ic] = (term + term.T
                           + X0.T @ m1_ao[ic, n:, n:] @ X0
                           + S1[ic])
            _, r1_list[iia, ic] = _r_and_deriv(
                S, s_nesc0, S1[ic], s_nesc1[ic])
        x1_list[iia] = x1
    return {
        "x0": X0, "r0": R0, "x1": x1_list, "r1": r1_list,
        "helper": helper, "xmol": xmol, "contr_block": C_t,
        "S": S, "T": T, "V": V, "W": W, "nso": n,
        "atom_ids": atom_ids, "e0": e0, "c0": c0,
        "h0": h0, "h0_fw_half": h0_fw_half, "c_fw0": c_fw0,
    }


def spin_free_overlap_derivatives(mol, atom_ids=None):
    """Analytic nuclear derivatives of the AO overlap matrix.

    Returns an array of shape ``(len(atom_ids), 3, nao, nao)``.
    """
    if atom_ids is None:
        atom_ids = list(range(mol.natm))
    else:
        atom_ids = list(atom_ids)
    nao = mol.nao
    s1_sp = mol.intor("int1e_ipovlp", comp=3)
    out = np.zeros((len(atom_ids), 3, nao, nao))
    aoslices = mol.aoslice_by_atom()
    for k, ia in enumerate(atom_ids):
        i0, i1 = aoslices[ia][2:4]
        for ic in range(3):
            scc = np.zeros((nao, nao))
            scc[i0:i1, :] = -s1_sp[ic, i0:i1, :]
            scc[:, i0:i1] -= s1_sp[ic, i0:i1, :].T
            out[k, ic] = scc
    return out


def spin_free_two_e_potential_derivatives(mol, P0, atom_ids=None, hyb=0.0,
                                          omega=0.0, alpha=None):
    """Analytic derivative of the closed-shell 2e potential.

    For ``omega == 0`` the potential is ``J - 0.5*hyb*K``.  For ``omega != 0``
    it follows PySCF's range-separated hybrid convention
    ``J - 0.5*(alpha*K_LR(omega) + hyb*(K_full - K_LR(omega)))``, where
    ``alpha`` is the long-range exchange fraction.  ``P0`` is the RKS total
    density matrix; returns ``(len(atom_ids), 3, nao, nao)``.
    """
    if atom_ids is None:
        atom_ids = list(range(mol.natm))
    else:
        atom_ids = list(atom_ids)
    if alpha is None:
        alpha = hyb
    nao = mol.nao
    P0 = np.asarray(P0)
    out = np.zeros((len(atom_ids), 3, nao, nao))
    for k, ia in enumerate(atom_ids):
        dI = _two_e_derivative_tensor(mol, ia)
        dJ = np.einsum("xpqrs,rs->xpq", dI, P0)
        dK = np.einsum("xprqs,rs->xpq", dI, P0)
        if omega == 0.0:
            out[k] = dJ - 0.5 * hyb * dK
        else:
            dI_lr = _two_e_derivative_tensor(mol, ia, omega=omega)
            dK_lr = np.einsum("xprqs,rs->xpq", dI_lr, P0)
            out[k] = dJ - 0.5 * (alpha * dK_lr + hyb * (dK - dK_lr))
    return out


def vnlc_potential_derivatives(mol, mf, P_total, atom_ids=None,
                               max_memory=None, grid_response=True):
    """Analytic derivative of the VV10/NLC potential matrix at fixed density.

    PySCF's ``pyscf.hessian.rks._get_vnlc_deriv1`` implements the analytic
    first derivative of the non-local correlation potential at a fixed density
    matrix.  This wrapper passes an arbitrary spin-summed density matrix
    ``P_total`` through a square-root natural-orbital factorization so that it
    applies unchanged to closed-shell RKS and spin-unrestricted UKS/ROKS
    references.  With ``grid_response=True`` the nlcgrid coordinate and weight
    response is included; with ``grid_response=False`` the nlcgrid is held
    fixed at its reference coordinates and weights, matching the fixed-grid
    convention used by the Becke-grid XC derivative path.

    Returns an array of shape ``(len(atom_ids), 3, nao, nao)``.
    """
    if atom_ids is None:
        atom_ids = list(range(mol.natm))
    else:
        atom_ids = list(atom_ids)
    if not mf.do_nlc():
        return np.zeros((len(atom_ids), 3, mol.nao, mol.nao))
    from pyscf.hessian.rks import _get_vnlc_deriv1
    P_total = np.asarray(P_total, dtype=float)
    P_total = 0.5 * (P_total + P_total.T)
    w, V = np.linalg.eigh(P_total)
    coeff = V * np.sqrt(np.maximum(w, 0.0) / 2.0)[None, :]
    occ = np.ones(coeff.shape[1])
    if max_memory is None:
        max_memory = max(2000.0, float(getattr(mf, "max_memory", 2000.0)))
    hessobj = SimpleNamespace(mol=mol, base=mf)
    if grid_response:
        v1 = _get_vnlc_deriv1(hessobj, coeff, occ, max_memory)
    else:
        from .nlc_grad import vnlc_deriv1_fixed
        v1 = vnlc_deriv1_fixed(hessobj, coeff, occ, max_memory)
    return np.asarray(v1)[atom_ids]


def rks_xc_potential_derivatives(mol, mf, P0, atom_ids=None, grids=None,
                                 blksize=2000, grid_response=True):
    """Analytic derivative of the RKS LDA/GGA/MGGA/NLC XC potential matrix.

    Differentiates ``V_xc[P0; R]`` with respect to nuclear coordinates at
    fixed density matrix ``P0``.  The formula uses the second functional
    derivative of the XC energy density (``deriv=2`` from
    ``NumInt.eval_xc_eff``) contracted with basis-response densities and, for
    GGA/MGGA, their gradients and kinetic-energy density.  With
    ``grid_response=True`` (default), the derivatives of the atom-centred
    Becke grid coordinates and weights are also included, matching the grid of
    a displaced-geometry RKS calculation.  With ``grid_response=False``, grid
    coordinates and weights are held fixed at the reference geometry.  LDA,
    GGA and MGGA functionals (including range-separated GGA hybrids such as
    CAM-B3LYP, wB97X, wB97X-V and wB97M-V) are supported.  Laplacian-dependent
    meta-GGAs, including built-in and custom (HF/RSH) hybrid laplacian
    meta-GGAs and their combination with NLC, are delegated to
    :func:`relx2c_prop.laplacian_mgga.laplacian_xc_potential_derivatives`;
    the exact-exchange part is supplied separately by
    :func:`rks_x2c_fock_derivatives` through ``rsh_and_hybrid_coeff``.
    Non-local correlation (VV10/NLC, ``mf.do_nlc()`` true) is added
    analytically from PySCF's NLC potential-derivative kernel on
    ``mf.nlcgrids``; ``grid_response=False`` holds the nlcgrid fixed at the
    reference geometry, matching the fixed-grid Becke-grid convention.

    Returns an array of shape ``(len(atom_ids), 3, nao, nao)``.
    """
    if atom_ids is None:
        atom_ids = list(range(mol.natm))
    else:
        atom_ids = list(atom_ids)
    ni = mf._numint
    xc = mf.xc
    xctype = ni._xc_type(xc)
    if xctype not in ("LDA", "GGA", "MGGA"):
        raise NotImplementedError(
            "analytic RKS XC potential derivatives support LDA/GGA/MGGA "
            f"functionals; got {xctype}")
    from .laplacian_mgga import is_laplacian_xc, laplacian_xc_potential_derivatives
    if is_laplacian_xc(xc):
        out = laplacian_xc_potential_derivatives(
            mol, mf, P0, atom_ids=atom_ids, grids=grids,
            grid_response=grid_response)
        if mf.do_nlc():
            out += vnlc_potential_derivatives(
                mol, mf, P0, atom_ids=atom_ids, grid_response=grid_response)
        return out
    if grids is None:
        grids = mf.grids
    if grids.coords is None:
        grids.build(with_non0tab=True)
    nao = mol.nao
    P0 = np.asarray(P0)
    make_rho, _, _ = ni._gen_rho_evaluator(mol, P0, 1, False, grids)
    aoslices = mol.aoslice_by_atom()
    on_atom = np.zeros((len(atom_ids), nao))
    for k, ia in enumerate(atom_ids):
        p0, p1 = aoslices[ia][2:4]
        on_atom[k, p0:p1] = 1.0
    hidx = {(0, 0): 0, (0, 1): 1, (0, 2): 2,
            (1, 1): 3, (1, 2): 4, (2, 2): 5}
    out = np.zeros((len(atom_ids), 3, nao, nao))

    if xctype == "LDA":
        def add_block(coords, weight, weight1, owner):
            ao = ni.eval_ao(mol, coords, deriv=1)
            phi = ao[0]
            gphi = ao[1:4]
            rho = make_rho(0, phi, None, xctype)
            _, vxc, fxc = ni.eval_xc_eff(
                xc, rho, deriv=2, xctype=xctype, spin=0)[:3]
            v0 = vxc[0]
            f00 = fxc[0, 0]

            def lda_response(dphi):
                drho = (
                    np.einsum("mn,pm,pn->p", P0, dphi, phi)
                    + np.einsum("mn,pm,pn->p", P0, phi, dphi))
                dv0 = f00 * drho
                term1 = np.einsum("p,pm,pn->mn", weight * dv0, phi, phi)
                term2 = np.einsum("p,pm,pn->mn", weight * v0, dphi, phi)
                return term1 + term2 + term2.T

            for k in range(len(atom_ids)):
                on = on_atom[k]
                for x in range(3):
                    dphi = -gphi[x] * on[None, :]
                    out[k, x] += lda_response(dphi)

            if weight1 is not None:
                for k, ia in enumerate(atom_ids):
                    for x in range(3):
                        w1 = weight1[ia, x]
                        if not np.any(w1):
                            continue
                        out[k, x] += np.einsum(
                            "p,pm,pn->mn", w1 * v0, phi, phi)

            if owner is not None and owner in atom_ids:
                k = atom_ids.index(owner)
                for x in range(3):
                    out[k, x] += lda_response(gphi[x])
    elif xctype == "GGA":
        def add_block(coords, weight, weight1, owner):
            ao = ni.eval_ao(mol, coords, deriv=2)
            phi = ao[0]
            gphi = ao[1:4]
            hphi = ao[4:10]
            rho = make_rho(0, ao[:4], None, xctype)
            _, vxc, fxc = ni.eval_xc_eff(
                xc, rho, deriv=2, xctype=xctype, spin=0)[:3]
            q = (0.5 * vxc[0][:, None] * phi
                 + np.einsum("ap,apm->pm", vxc[1:4], gphi))

            def density_derivatives(dphi, dgphi):
                drho = np.empty((4, phi.shape[0]))
                drho[0] = (
                    np.einsum("mn,pm,pn->p", P0, dphi, phi)
                    + np.einsum("mn,pm,pn->p", P0, phi, dphi))
                for a in range(3):
                    drho[1 + a] = (
                        np.einsum("mn,pm,pn->p", P0, dgphi[a], phi)
                        + np.einsum("mn,pm,pn->p", P0, dphi, gphi[a])
                        + np.einsum("mn,pm,pn->p", P0, gphi[a], dphi)
                        + np.einsum("mn,pm,pn->p", P0, phi, dgphi[a]))
                dv = np.einsum("abp,bp->ap", fxc, drho)
                dq = (0.5 * dv[0][:, None] * phi
                      + 0.5 * vxc[0][:, None] * dphi
                      + np.einsum("ap,apm->pm", dv[1:4], gphi))
                for a in range(3):
                    dq += vxc[1 + a][:, None] * dgphi[a]
                dmat = np.einsum("p,pm,pn->mn", weight, dphi, q)
                dmat += np.einsum("p,pm,pn->mn", weight, phi, dq)
                return dmat + dmat.T

            for k in range(len(atom_ids)):
                on = on_atom[k]
                for x in range(3):
                    dphi = -gphi[x] * on[None, :]
                    dgphi = np.empty_like(gphi)
                    for a in range(3):
                        dgphi[a] = (
                            -hphi[hidx[(min(a, x), max(a, x))]]
                            * on[None, :])
                    out[k, x] += density_derivatives(dphi, dgphi)

            if weight1 is not None:
                for k, ia in enumerate(atom_ids):
                    for x in range(3):
                        w1 = weight1[ia, x]
                        if not np.any(w1):
                            continue
                        m = np.einsum("p,pm,pn->mn", w1, phi, q)
                        out[k, x] += m + m.T

            if owner is not None and owner in atom_ids:
                k = atom_ids.index(owner)
                for x in range(3):
                    dphi = gphi[x]
                    dgphi = np.empty_like(gphi)
                    for a in range(3):
                        dgphi[a] = hphi[hidx[(min(a, x), max(a, x))]]
                    drho = np.empty((4, phi.shape[0]))
                    drho[0] = rho[1 + x]
                    for a in range(3):
                        drho[1 + a] = (
                            np.einsum("mn,pm,pn->p", P0, dgphi[a], phi)
                            + np.einsum("mn,pm,pn->p", P0, dphi, gphi[a])
                            + np.einsum("mn,pm,pn->p", P0, gphi[a], dphi)
                            + np.einsum("mn,pm,pn->p", P0, phi, dgphi[a]))
                    dv = np.einsum("abp,bp->ap", fxc, drho)
                    dq = (0.5 * dv[0][:, None] * phi
                          + 0.5 * vxc[0][:, None] * dphi
                          + np.einsum("ap,apm->pm", dv[1:4], gphi))
                    for a in range(3):
                        dq += vxc[1 + a][:, None] * dgphi[a]
                    dmat = np.einsum("p,pm,pn->mn", weight, dphi, q)
                    dmat += np.einsum("p,pm,pn->mn", weight, phi, dq)
                    out[k, x] += dmat + dmat.T
    elif xctype == "MGGA":
        def add_block(coords, weight, weight1, owner):
            ao = ni.eval_ao(mol, coords, deriv=2)
            phi = ao[0]
            gphi = ao[1:4]
            hphi = ao[4:10]
            rho = make_rho(0, ao[:4], None, xctype)
            _, vxc, fxc = ni.eval_xc_eff(
                xc, rho, deriv=2, xctype=xctype, spin=0)[:3]
            v0 = vxc[0]
            va = vxc[1:4]
            vt = vxc[4]
            q = (0.5 * v0[:, None] * phi
                 + np.einsum("ap,apm->pm", va, gphi))

            def density_derivatives(dphi, dgphi):
                drho = np.empty((5, phi.shape[0]))
                drho[0] = (
                    np.einsum("mn,pm,pn->p", P0, dphi, phi)
                    + np.einsum("mn,pm,pn->p", P0, phi, dphi))
                for a in range(3):
                    drho[1 + a] = (
                        np.einsum("mn,pm,pn->p", P0, dgphi[a], phi)
                        + np.einsum("mn,pm,pn->p", P0, dphi, gphi[a])
                        + np.einsum("mn,pm,pn->p", P0, gphi[a], dphi)
                        + np.einsum("mn,pm,pn->p", P0, phi, dgphi[a]))
                drho[4] = 0.5 * sum(
                    np.einsum("mn,pm,pn->p", P0, dgphi[a], gphi[a])
                    + np.einsum("mn,pm,pn->p", P0, gphi[a], dgphi[a])
                    for a in range(3))
                dv = np.einsum("abp,bp->ap", fxc, drho)
                dq = (0.5 * dv[0][:, None] * phi
                      + 0.5 * v0[:, None] * dphi
                      + np.einsum("ap,apm->pm", dv[1:4], gphi))
                for a in range(3):
                    dq += va[a][:, None] * dgphi[a]
                dmat = np.einsum("p,pm,pn->mn", weight, dphi, q)
                dmat += np.einsum("p,pm,pn->mn", weight, phi, dq)
                dmat += dmat.T
                dmat += sum(
                    np.einsum("p,pm,pn->mn", 0.5 * weight * dv[4],
                              gphi[a], gphi[a])
                    for a in range(3))
                term2 = sum(
                    np.einsum("p,pm,pn->mn", 0.5 * weight * vt,
                              dgphi[a], gphi[a])
                    for a in range(3))
                return dmat + term2 + term2.T

            for k in range(len(atom_ids)):
                on = on_atom[k]
                for x in range(3):
                    dphi = -gphi[x] * on[None, :]
                    dgphi = np.empty_like(gphi)
                    for a in range(3):
                        dgphi[a] = (
                            -hphi[hidx[(min(a, x), max(a, x))]]
                            * on[None, :])
                    out[k, x] += density_derivatives(dphi, dgphi)

            if weight1 is not None:
                for k, ia in enumerate(atom_ids):
                    for x in range(3):
                        w1 = weight1[ia, x]
                        if not np.any(w1):
                            continue
                        m = np.einsum("p,pm,pn->mn", w1, phi, q)
                        out[k, x] += m + m.T
                        out[k, x] += sum(
                            np.einsum("p,pm,pn->mn",
                                      0.5 * w1 * vt, gphi[a], gphi[a])
                            for a in range(3))

            if owner is not None and owner in atom_ids:
                k = atom_ids.index(owner)
                for x in range(3):
                    dphi = gphi[x]
                    dgphi = np.empty_like(gphi)
                    for a in range(3):
                        dgphi[a] = hphi[hidx[(min(a, x), max(a, x))]]
                    drho = np.empty((5, phi.shape[0]))
                    drho[0] = rho[1 + x]
                    for a in range(3):
                        drho[1 + a] = (
                            np.einsum("mn,pm,pn->p", P0, dgphi[a], phi)
                            + np.einsum("mn,pm,pn->p", P0, dphi, gphi[a])
                            + np.einsum("mn,pm,pn->p", P0, gphi[a], dphi)
                            + np.einsum("mn,pm,pn->p", P0, phi, dgphi[a]))
                    drho[4] = 0.5 * sum(
                        np.einsum("mn,pm,pn->p", P0, dgphi[a], gphi[a])
                        + np.einsum("mn,pm,pn->p", P0, gphi[a], dgphi[a])
                        for a in range(3))
                    dv = np.einsum("abp,bp->ap", fxc, drho)
                    dq = (0.5 * dv[0][:, None] * phi
                          + 0.5 * v0[:, None] * dphi
                          + np.einsum("ap,apm->pm", dv[1:4], gphi))
                    for a in range(3):
                        dq += va[a][:, None] * dgphi[a]
                    dmat = np.einsum("p,pm,pn->mn", weight, dphi, q)
                    dmat += np.einsum("p,pm,pn->mn", weight, phi, dq)
                    dmat += dmat.T
                    dmat += sum(
                        np.einsum("p,pm,pn->mn", 0.5 * weight * dv[4],
                                  gphi[a], gphi[a])
                        for a in range(3))
                    term2 = sum(
                        np.einsum("p,pm,pn->mn", 0.5 * weight * vt,
                                  dgphi[a], gphi[a])
                        for a in range(3))
                    out[k, x] += dmat + term2 + term2.T

    if grid_response:
        for owner, (coords, weight, weight1) in enumerate(
                grids_response_cc(grids)):
            add_block(coords, weight, weight1, owner)
    else:
        coords_all = grids.coords
        weights_all = grids.weights
        ngrids = coords_all.shape[0]
        for p0 in range(0, ngrids, blksize):
            p1 = min(ngrids, p0 + blksize)
            add_block(coords_all[p0:p1], weights_all[p0:p1], None, None)
    if mf.do_nlc():
        out += vnlc_potential_derivatives(
            mol, mf, P0, atom_ids=atom_ids, grid_response=grid_response)
    return 0.5 * (out + out.transpose(0, 1, 3, 2))


rks_gga_xc_potential_derivatives = rks_xc_potential_derivatives


def rks_x2c_fock_derivatives(mol, mf, P0=None, atom_ids=None, grids=None,
                             hyb=None, grid_response=True):
    """Analytic derivatives of the X2C-RKS Fock matrix at fixed density.

    Returns ``(h1, s1)`` with shape ``(len(atom_ids), 3, nao, nao)`` where
    ``h1 = d/dR [hcore_x2c + veff(P0)]`` at fixed reference density and
    ``s1 = dS/dR``.  Supports closed-shell X2C-RKS references with LDA/GGA/MGGA
    XC functionals, including full-range and range-separated hybrids
    (``omega`` from ``rsh_and_hybrid_coeff``).  ``grid_response`` controls the
    Becke grid
    coordinate/weight response in the XC potential derivative (default True,
    matching a displaced-geometry SCF).
    """
    if atom_ids is None:
        atom_ids = list(range(mol.natm))
    else:
        atom_ids = list(atom_ids)
    if P0 is None:
        P0 = mf.make_rdm1()
    if not hasattr(mf, "with_x2c"):
        raise ValueError("mf must be a spin-free X2C RKS object (RKS(mol).x2c())")
    ni = mf._numint
    omega, alpha, hyb0 = ni.rsh_and_hybrid_coeff(mf.xc, spin=mol.spin)
    if hyb is None:
        hyb = hyb0
    else:
        alpha = hyb
    hgen = sfx2c1e_grad.hcore_grad_generator(mf.with_x2c, mol)
    nao = mol.nao
    hcore1 = np.empty((len(atom_ids), 3, nao, nao))
    for k, ia in enumerate(atom_ids):
        hcore1[k] = hgen(ia)
    s1 = spin_free_overlap_derivatives(mol, atom_ids=atom_ids)
    v1 = spin_free_two_e_potential_derivatives(
        mol, P0, atom_ids=atom_ids, hyb=hyb, omega=omega, alpha=alpha)
    xc1 = rks_xc_potential_derivatives(
        mol, mf, P0, atom_ids=atom_ids, grids=grids,
        grid_response=grid_response)
    return hcore1 + v1 + xc1, s1


def rks_x2c_efg_vzz_operator_and_derivatives(mol, mf=None, atom_idx=0,
                                             h_origin=1e-4, atom_ids=None,
                                             xr=None, derivative_method="auto",
                                             h_geom=1e-4):
    """Spin-free X2C EFG Vzz operator and its nuclear derivatives.

    Returns ``(W0, W1)`` in the contracted scalar AO basis with shapes
    ``(nao, nao)`` and ``(len(atom_ids), 3, nao, nao)``.  ``W0`` uses the raw
    analytic LL/SS Vzz blocks; it agrees with
    :func:`relx2c_prop.efg.efg_vzz_operator_scalar_pc` (which uses an origin
    finite difference) to ~1e-7 in matrix elements for the validated H2O
    bases.  ``W1`` combines the analytic raw-operator derivatives with the
    analytic X2C X1/R1 and picture-change derivatives.

    ``derivative_method="auto"`` (default) uses the analytic fifth-order raw
    SS operator derivative when it is well conditioned.  For steep bases
    whose fifth-order SS derivative is rejected as ill-conditioned by
    :func:`relx2c_prop.integrals.analytic_ss_vzz_derivative`, ``auto`` falls
    back to a central finite difference of the scalar X2C EFG operator
    ``W0`` in the nuclear geometry (step ``h_geom``; no SCF or CPKS finite
    differences).  ``derivative_method="analytic"`` forces the analytic path
    and ``"operator_fd"`` forces the operator finite-difference path.
    """
    if atom_ids is None:
        atom_ids = list(range(mol.natm))
    else:
        atom_ids = list(atom_ids)
    if derivative_method not in ("auto", "analytic", "operator_fd"):
        raise ValueError(
            "derivative_method must be 'auto', 'analytic' or 'operator_fd'")
    helper = mf.with_x2c if (mf is not None and hasattr(mf, "with_x2c")) else None
    if helper is None:
        helper = SpinFreeX2CHelper(mol)
    xmol_test = xr["xmol"] if xr is not None else helper.get_xmol(mol)[0]

    use_operator_fd = derivative_method == "operator_fd"
    if not use_operator_fd:
        try:
            w_ll, w_ss, dw_ll, dw_ss = efg_vzz_raw_operators_and_derivatives(
                xmol_test, atom_idx, h_origin=h_origin)
        except RuntimeError as exc:
            if derivative_method == "analytic" or "ill-conditioned" not in str(exc):
                raise
            use_operator_fd = True
        else:
            use_operator_fd = False

    if use_operator_fd:
        def _w0_at(m):
            h = helper.copy()
            h.mol = m
            xmol_m = h.get_xmol(m)[0]
            wll_m, wss_m = efg_vzz_raw_operators(xmol_m, atom_idx)
            O = h.picture_change(even_operator=(wll_m, wss_m))
            return (0.5 * (O + O.T)).real

        W0 = _w0_at(mol)
        coords = np.asarray(mol.atom_coords(unit="Bohr"), dtype=float)
        nao = mol.nao
        W1 = np.empty((len(atom_ids), 3, nao, nao), dtype=float)
        for iia, ia in enumerate(atom_ids):
            for ic in range(3):
                cp = coords.copy(); cm = coords.copy()
                cp[ia, ic] += h_geom; cm[ia, ic] -= h_geom
                mp = mol.copy(); mp.set_geom_(cp, unit="Bohr")
                mm = mol.copy(); mm.set_geom_(cm, unit="Bohr")
                W1[iia, ic] = (_w0_at(mp) - _w0_at(mm)) / (2.0 * h_geom)
        return W0, W1

    if xr is None:
        xr = spin_free_x2c_xr_derivatives(mol, atom_ids=atom_ids,
                                          helper=helper)
    sel = list(atom_ids)
    out0, out1 = picture_change_even_with_derivatives(
        xr, w_ll, w_ss, dw_ll[sel], dw_ss[sel])
    W0 = (0.5 * (out0 + out0.T)).real
    W1 = (0.5 * (out1 + out1.transpose(0, 1, 3, 2))).real
    return W0, W1


def rks_x2c_cpks_efg_vzz_property_gradient(mol, mf, atom_idx=0, P0=None,
                                           atom_ids=None, h_origin=1e-4,
                                           grids=None, h1s=None, s1s=None,
                                           W0=None, W1=None, xr=None,
                                           grid_response=True,
                                           cpks_max_cycle=100, cpks_tol=1e-11,
                                           w1_method="auto", w1_h_geom=1e-4):
    """Orbital-relaxed X2C-RKS EFG Vzz property gradient via analytic CPKS.

    Returns ``(gradient, W0, W1, P1s)`` where ``gradient`` has shape
    ``(len(atom_ids), 3)``, ``W0`` is ``(nao, nao)``, ``W1`` is
    ``(len(atom_ids), 3, nao, nao)`` and ``P1s`` is the static CPKS density
    response with shape ``(len(atom_ids), 3, nao, nao)``.  ``grid_response``
    is forwarded to :func:`rks_x2c_fock_derivatives`.  ``w1_method`` and
    ``w1_h_geom`` are forwarded to
    :func:`rks_x2c_efg_vzz_operator_and_derivatives`; ``cpks_max_cycle`` and
    ``cpks_tol`` control the static CPKS solver.
    """
    if atom_ids is None:
        atom_ids = list(range(mol.natm))
    else:
        atom_ids = list(atom_ids)
    if P0 is None:
        P0 = mf.make_rdm1()
    nao = mol.nao
    if h1s is None or s1s is None:
        h1s, s1s = rks_x2c_fock_derivatives(
            mol, mf, P0=P0, atom_ids=atom_ids, grids=grids,
            grid_response=grid_response)
    if W0 is None or W1 is None:
        W0, W1 = rks_x2c_efg_vzz_operator_and_derivatives(
            mol, mf, atom_idx=atom_idx, h_origin=h_origin,
            atom_ids=atom_ids, xr=xr, derivative_method=w1_method,
            h_geom=w1_h_geom)
    npert = len(atom_ids) * 3
    P1s_flat = rks_cpks_responses(
        mf, np.asarray(h1s).reshape(npert, nao, nao),
        np.asarray(s1s).reshape(npert, nao, nao),
        max_cycle=cpks_max_cycle, tol=cpks_tol)
    P1s = P1s_flat.reshape(len(atom_ids), 3, nao, nao)
    g_el = orbital_relaxed_property_gradient(W0, W1, P0, P1s)
    g_nuc = nuclear_efg_vzz_derivatives(mol, atom_idx)[atom_ids]
    return g_el + g_nuc, W0, W1, P1s
