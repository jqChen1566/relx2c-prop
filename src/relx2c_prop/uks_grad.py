import numpy as np
from pyscf.grad.rks import grids_response_cc
from pyscf.scf import ucphf
from pyscf.x2c import sfx2c1e_grad

from .property_grad import (
    nuclear_efg_vzz_derivatives,
    orbital_relaxed_property_gradient,
)
from .response import gen_vind_uhf
from .rks_grad import (
    rks_x2c_efg_vzz_operator_and_derivatives,
    spin_free_overlap_derivatives,
    vnlc_potential_derivatives,
)
from .x2c_grad import _two_e_derivative_tensor

__all__ = [
    "uks_xc_potential_derivatives",
    "uks_two_e_potential_derivatives",
    "uks_x2c_fock_derivatives",
    "uks_cpks_density_responses",
    "uks_x2c_cpks_efg_vzz_property_gradient",
]


def uks_xc_potential_derivatives(mol, mf, P0, atom_ids=None, grids=None,
                                 blksize=2000, grid_response=True):
    """Analytic derivative of the UKS LDA/GGA/MGGA/NLC XC potential matrices.

    Spin-polarized generalization of ``rks_xc_potential_derivatives``.  Returns
    an array of shape ``(2, len(atom_ids), 3, nao, nao)`` where the first axis
    labels alpha/beta potentials.  Laplacian-dependent meta-GGAs, including
    built-in and custom (HF/RSH) hybrid laplacian meta-GGAs and their
    combination with NLC, are delegated to
    :func:`relx2c_prop.laplacian_mgga.laplacian_xc_potential_derivatives`.
    NLC (VV10) functionals add the same total-density NLC potential derivative
    to both spin blocks, evaluated on ``mf.nlcgrids``; ``grid_response=True``
    includes the nlcgrid coordinate/weight response and ``grid_response=False``
    holds the nlcgrid fixed at the reference geometry.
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
            "analytic UKS XC potential derivatives support LDA/GGA/MGGA "
            f"functionals; got {xctype}")
    from .laplacian_mgga import is_laplacian_xc, laplacian_xc_potential_derivatives
    if is_laplacian_xc(xc):
        out = laplacian_xc_potential_derivatives(
            mol, mf, P0, atom_ids=atom_ids, grids=grids,
            grid_response=grid_response)
        if mf.do_nlc():
            nlc1 = vnlc_potential_derivatives(
                mol, mf, P0[0] + P0[1], atom_ids=atom_ids,
                grid_response=grid_response)
            out[0] += nlc1
            out[1] += nlc1
        return out
    if grids is None:
        grids = mf.grids
    if grids.coords is None:
        grids.build(with_non0tab=True)
    nao = mol.nao
    P0 = np.asarray(P0)
    if P0.shape != (2, nao, nao):
        raise ValueError("P0 must have shape (2, nao, nao) for UKS")
    make_rho_a = ni._gen_rho_evaluator(mol, P0[0], 1, False, grids)[0]
    make_rho_b = ni._gen_rho_evaluator(mol, P0[1], 1, False, grids)[0]
    aoslices = mol.aoslice_by_atom()
    on_atom = np.zeros((len(atom_ids), nao))
    for k, ia in enumerate(atom_ids):
        p0, p1 = aoslices[ia][2:4]
        on_atom[k, p0:p1] = 1.0
    hidx = {(0, 0): 0, (0, 1): 1, (0, 2): 2,
            (1, 1): 3, (1, 2): 4, (2, 2): 5}
    out = np.zeros((2, len(atom_ids), 3, nao, nao))

    if xctype == "LDA":
        def add_block(coords, weight, weight1, owner):
            ao = ni.eval_ao(mol, coords, deriv=1)
            phi = ao[0]
            gphi = ao[1:4]
            rho_a = make_rho_a(0, phi, None, xctype)
            rho_b = make_rho_b(0, phi, None, xctype)
            _, vxc, fxc = ni.eval_xc_eff(
                xc, (rho_a, rho_b), deriv=2, xctype=xctype, spin=1)[:3]

            def response(dphi):
                drho = np.empty((2, 1, phi.shape[0]))
                for s in range(2):
                    Ps = P0[s]
                    drho[s, 0] = (
                        np.einsum("mn,pm,pn->p", Ps, dphi, phi)
                        + np.einsum("mn,pm,pn->p", Ps, phi, dphi))
                dv = np.einsum("avbwp,bwp->avp", fxc, drho)
                for s in range(2):
                    term1 = np.einsum(
                        "p,pm,pn->mn", weight * dv[s, 0], phi, phi)
                    term2 = np.einsum(
                        "p,pm,pn->mn", weight * vxc[s, 0], dphi, phi)
                    out[s, k, x] += term1 + term2 + term2.T

            for k in range(len(atom_ids)):
                on = on_atom[k]
                for x in range(3):
                    response(-gphi[x] * on[None, :])

            if weight1 is not None:
                for k, ia in enumerate(atom_ids):
                    for x in range(3):
                        w1 = weight1[ia, x]
                        if not np.any(w1):
                            continue
                        for s in range(2):
                            out[s, k, x] += np.einsum(
                                "p,pm,pn->mn", w1 * vxc[s, 0], phi, phi)

            if owner is not None and owner in atom_ids:
                k = atom_ids.index(owner)
                for x in range(3):
                    response(gphi[x])
    else:
        def add_block(coords, weight, weight1, owner):
            ao = ni.eval_ao(mol, coords, deriv=2)
            phi = ao[0]
            gphi = ao[1:4]
            hphi = ao[4:10]
            rho_a = make_rho_a(0, ao[:4], None, xctype)
            rho_b = make_rho_b(0, ao[:4], None, xctype)
            _, vxc, fxc = ni.eval_xc_eff(
                xc, (rho_a, rho_b), deriv=2, xctype=xctype, spin=1)[:3]
            q = (0.5 * np.einsum("sp,pm->spm", vxc[:, 0], phi)
                 + np.einsum("sap,apm->spm", vxc[:, 1:4], gphi))
            nvar = 5 if xctype == "MGGA" else 4

            def spin_drho(Ps, dphi, dgphi):
                drho = np.empty((nvar, phi.shape[0]))
                drho[0] = (
                    np.einsum("mn,pm,pn->p", Ps, dphi, phi)
                    + np.einsum("mn,pm,pn->p", Ps, phi, dphi))
                for a in range(3):
                    drho[1 + a] = (
                        np.einsum("mn,pm,pn->p", Ps, dgphi[a], phi)
                        + np.einsum("mn,pm,pn->p", Ps, dphi, gphi[a])
                        + np.einsum("mn,pm,pn->p", Ps, gphi[a], dphi)
                        + np.einsum("mn,pm,pn->p", Ps, phi, dgphi[a]))
                if nvar == 5:
                    drho[4] = 0.5 * sum(
                        np.einsum("mn,pm,pn->p", Ps, dgphi[a], gphi[a])
                        + np.einsum("mn,pm,pn->p", Ps, gphi[a], dgphi[a])
                        for a in range(3))
                return drho

            def response(dphi, dgphi):
                drho = np.empty((2, nvar, phi.shape[0]))
                for s in range(2):
                    drho[s] = spin_drho(P0[s], dphi, dgphi)
                dv = np.einsum("avbwp,bwp->avp", fxc, drho)
                dq = (0.5 * np.einsum("sp,pm->spm", dv[:, 0], phi)
                      + 0.5 * np.einsum("sp,pm->spm", vxc[:, 0], dphi)
                      + np.einsum("sap,apm->spm", dv[:, 1:4], gphi))
                for a in range(3):
                    dq += np.einsum("sp,pm->spm", vxc[:, 1 + a], dgphi[a])
                for s in range(2):
                    dmat = np.einsum("p,pm,pn->mn", weight, dphi, q[s])
                    dmat += np.einsum("p,pm,pn->mn", weight, phi, dq[s])
                    dmat += dmat.T
                    if nvar == 5:
                        dmat += sum(
                            np.einsum("p,pm,pn->mn",
                                      0.5 * weight * dv[s, 4],
                                      gphi[a], gphi[a])
                            for a in range(3))
                        term2 = sum(
                            np.einsum("p,pm,pn->mn",
                                      0.5 * weight * vxc[s, 4],
                                      dgphi[a], gphi[a])
                            for a in range(3))
                        dmat += term2 + term2.T
                    out[s, k, x] += dmat

            for k in range(len(atom_ids)):
                on = on_atom[k]
                for x in range(3):
                    dphi = -gphi[x] * on[None, :]
                    dgphi = np.empty_like(gphi)
                    for a in range(3):
                        dgphi[a] = (
                            -hphi[hidx[(min(a, x), max(a, x))]]
                            * on[None, :])
                    response(dphi, dgphi)

            if weight1 is not None:
                for k, ia in enumerate(atom_ids):
                    for x in range(3):
                        w1 = weight1[ia, x]
                        if not np.any(w1):
                            continue
                        for s in range(2):
                            m = np.einsum("p,pm,pn->mn", w1, phi, q[s])
                            out[s, k, x] += m + m.T
                            if nvar == 5:
                                out[s, k, x] += sum(
                                    np.einsum("p,pm,pn->mn",
                                              0.5 * w1 * vxc[s, 4],
                                              gphi[a], gphi[a])
                                    for a in range(3))

            if owner is not None and owner in atom_ids:
                k = atom_ids.index(owner)
                for x in range(3):
                    dphi = gphi[x]
                    dgphi = np.empty_like(gphi)
                    for a in range(3):
                        dgphi[a] = hphi[hidx[(min(a, x), max(a, x))]]
                    response(dphi, dgphi)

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
        nlc1 = vnlc_potential_derivatives(
            mol, mf, P0[0] + P0[1], atom_ids=atom_ids,
            grid_response=grid_response)
        out[0] += nlc1
        out[1] += nlc1
    return 0.5 * (out + out.transpose(0, 1, 2, 4, 3))


def uks_two_e_potential_derivatives(mol, P0, atom_ids=None, hyb=0.0,
                                    omega=0.0, alpha=None):
    """Analytic derivative of the UKS J/K effective potential matrices.

    Returns an array of shape ``(2, len(atom_ids), 3, nao, nao)`` for the
    alpha/beta spin blocks of ``J(P_alpha+P_beta) - hyb*K_s`` (full-range) or
    ``J(P_alpha+P_beta) - (alpha*K_LR,s + hyb*K_SR,s)`` for range-separated
    hybrids, following PySCF's UKS conventions.
    """
    if atom_ids is None:
        atom_ids = list(range(mol.natm))
    else:
        atom_ids = list(atom_ids)
    if alpha is None:
        alpha = hyb
    P0 = np.asarray(P0)
    if P0.shape != (2, mol.nao, mol.nao):
        raise ValueError("P0 must have shape (2, nao, nao) for UKS")
    nao = mol.nao
    P_total = P0[0] + P0[1]
    out = np.zeros((2, len(atom_ids), 3, nao, nao))
    for k, ia in enumerate(atom_ids):
        dI = _two_e_derivative_tensor(mol, ia)
        dJ = np.einsum("xpqrs,rs->xpq", dI, P_total)
        if omega != 0.0:
            dI_lr = _two_e_derivative_tensor(mol, ia, omega=omega)
        for s in range(2):
            dK = np.einsum("xprqs,rs->xpq", dI, P0[s])
            if omega == 0.0:
                out[s, k] = dJ - hyb * dK
            else:
                dK_lr = np.einsum("xprqs,rs->xpq", dI_lr, P0[s])
                out[s, k] = dJ - (
                    alpha * dK_lr + hyb * (dK - dK_lr))
    return out


def uks_x2c_fock_derivatives(mol, mf, P0=None, atom_ids=None, grids=None,
                             hyb=None, grid_response=True):
    """Analytic UKS-X2C Fock derivatives at fixed density.

    Returns ``(h1, s1)`` where ``h1`` has shape
    ``(2, len(atom_ids), 3, nao, nao)`` and ``s1`` has shape
    ``(len(atom_ids), 3, nao, nao)``.  Supports LDA/GGA/MGGA, full-range and
    range-separated hybrids, and NLC (VV10) functionals through
    :func:`relx2c_prop.rks_grad.vnlc_potential_derivatives`.
    """
    if atom_ids is None:
        atom_ids = list(range(mol.natm))
    else:
        atom_ids = list(atom_ids)
    if P0 is None:
        P0 = mf.make_rdm1()
    if not hasattr(mf, "with_x2c"):
        raise ValueError("mf must be a spin-free X2C UKS object (UKS(mol).x2c())")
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
    v1 = uks_two_e_potential_derivatives(
        mol, P0, atom_ids=atom_ids, hyb=hyb, omega=omega, alpha=alpha)
    xc1 = uks_xc_potential_derivatives(
        mol, mf, P0, atom_ids=atom_ids, grids=grids,
        grid_response=grid_response)
    h1 = hcore1[None] + v1 + xc1
    return h1, s1


def uks_cpks_density_responses(mf, h1s, s1s, max_cycle=100, tol=1e-11):
    """Static UKS CPKS total density responses to nuclear perturbations.

    ``h1s`` has shape ``(2, natm, 3, nao, nao)`` and ``s1s`` has shape
    ``(natm, 3, nao, nao)``.  Returns ``(P1_total, P1_spin)`` with shapes
    ``(natm, 3, nao, nao)`` and ``(2, natm, 3, nao, nao)``.
    """
    h1s = np.asarray(h1s)
    s1s = np.asarray(s1s)
    if h1s.ndim != 5:
        raise ValueError("h1s must have shape (2, natm, ncoord, nao, nao)")
    natm, ncoord, nao, _ = h1s.shape[1:]
    npert = natm * ncoord
    nao = h1s.shape[-1]
    C = mf.mo_coeff
    mo_occ = mf.mo_occ
    mo_energy = mf.mo_energy
    occa = mo_occ[0] > 0
    occb = mo_occ[1] > 0
    C_a = C[0]
    C_b = C[1]
    Co_a = C_a[:, occa]
    Co_b = C_b[:, occb]
    h1_a = np.einsum("pi,xpq,qj->xij", C_a,
                     h1s[0].reshape(npert, nao, nao), Co_a)
    h1_b = np.einsum("pi,xpq,qj->xij", C_b,
                     h1s[1].reshape(npert, nao, nao), Co_b)
    s1_flat = s1s.reshape(npert, nao, nao)
    s1_a = np.einsum("pi,xpq,qj->xij", C_a, s1_flat, Co_a)
    s1_b = np.einsum("pi,xpq,qj->xij", C_b, s1_flat, Co_b)
    fx = gen_vind_uhf(mf, C, mo_occ)
    mo1, _ = ucphf.solve(
        fx, mo_energy, mo_occ, (h1_a, h1_b), (s1_a, s1_b),
        max_cycle=max_cycle, tol=tol, hermi=False, verbose=0)
    C1_a = np.einsum("pq,xqi->xpi", C_a, np.asarray(mo1[0]))
    C1_b = np.einsum("pq,xqi->xpi", C_b, np.asarray(mo1[1]))
    P1_a = (np.einsum("xpi,qi->xpq", C1_a, Co_a)
            + np.einsum("pi,xqi->xpq", Co_a, C1_a))
    P1_b = (np.einsum("xpi,qi->xpq", C1_b, Co_b)
            + np.einsum("pi,xqi->xpq", Co_b, C1_b))
    P1_spin = np.stack((P1_a, P1_b)).reshape(2, natm, ncoord, nao, nao)
    P1_total = (P1_a + P1_b).reshape(natm, ncoord, nao, nao)
    return P1_total, P1_spin


def uks_x2c_cpks_efg_vzz_property_gradient(mol, mf, atom_idx=0, P0=None,
                                           atom_ids=None, h_origin=1e-4,
                                           grids=None, h1s=None, s1s=None,
                                           W0=None, W1=None, xr=None,
                                           grid_response=True,
                                           cpks_max_cycle=100, cpks_tol=1e-11):
    """Orbital-relaxed UKS-X2C EFG Vzz property gradient via analytic CPKS."""
    if atom_ids is None:
        atom_ids = list(range(mol.natm))
    else:
        atom_ids = list(atom_ids)
    if P0 is None:
        P0 = mf.make_rdm1()
    P0 = np.asarray(P0)
    P_total = P0[0] + P0[1]
    if h1s is None or s1s is None:
        h1s, s1s = uks_x2c_fock_derivatives(
            mol, mf, P0=P0, atom_ids=atom_ids, grids=grids,
            grid_response=grid_response)
    if W0 is None or W1 is None:
        W0, W1 = rks_x2c_efg_vzz_operator_and_derivatives(
            mol, mf, atom_idx=atom_idx, h_origin=h_origin,
            atom_ids=atom_ids, xr=xr)
    P1_total, _ = uks_cpks_density_responses(
        mf, h1s, s1s, max_cycle=cpks_max_cycle, tol=cpks_tol)
    g_el = orbital_relaxed_property_gradient(W0, W1, P_total, P1_total)
    g_nuc = nuclear_efg_vzz_derivatives(mol, atom_idx)[atom_ids]
    return g_el + g_nuc, W0, W1, P1_total
