"""Fixed-grid analytic VV10/NLC potential derivatives.

PySCF's ``pyscf.hessian.rks._get_vnlc_deriv1`` always includes the nlcgrid
coordinate and weight response.  This module provides the complementary
fixed-grid derivative (only AO/density response, nlcgrid coordinates and
weights held fixed), built from the same PySCF libdft kernels and helper
functions.
"""

import ctypes
import numpy as np
from pyscf import lib
from pyscf.dft import numint
from pyscf.hessian.rks import (
    NLC_REMOVE_ZERO_RHO_GRID_THRESHOLD,
    contract,
    get_d2mu_dr2,
    get_d2rho_dAdr_orbital_response,
    get_drhodA_dgammadA_orbital_response,
    libdft,
    min_grid_blksize,
)


def vnlc_deriv1_fixed(hessobj, mo_coeff, mo_occ, max_memory):
    """Analytic derivative of the VV10/NLC potential at fixed nlcgrid.

    Same conventions as ``pyscf.hessian.rks._get_vnlc_deriv1`` but the
    nlcgrid coordinates and weights are held fixed at the reference geometry.
    Returns an array of shape ``(natm, 3, nao, nao)``.
    """

    mol = hessobj.mol
    mf = hessobj.base
    natm = mol.natm
    mocc = mo_coeff[:, mo_occ > 0]
    dm0 = 2 * mocc @ mocc.T
    grids = mf.nlcgrids
    if grids.coords is None:
        grids.build(with_non0tab=True)
    if mf._numint.is_nlc(mf.xc):
        xc_code = mf.xc
    else:
        xc_code = mf.nlc
    nlc_coefs = mf._numint.nlc_coeff(xc_code)
    if len(nlc_coefs) != 1:
        raise NotImplementedError("Additive NLC")
    nlc_pars, fac = nlc_coefs[0]
    kappa_prefactor = nlc_pars[0] * 1.5 * np.pi * (9 * np.pi) ** (-1.0 / 6.0)
    C_in_omega = nlc_pars[1]
    beta = 0.03125 * (3.0 / nlc_pars[0] ** 2) ** 0.75

    ngrids_full = grids.coords.shape[0]
    rho_drho = np.empty([4, ngrids_full])
    mem_now = lib.current_memory()[0]
    available = max(16e3, max_memory * 0.5 - mem_now) * 1e6
    ao_nbytes = ((4 * 2) * mol.nao + 4) * 8
    blk = int(available / ao_nbytes)
    if blk < 16:
        raise MemoryError("Out of memory for fixed-grid NLC derivative")
    blk = min((blk + 15) // 16 * 16, min_grid_blksize)
    for g0 in range(0, ngrids_full, blk):
        g1 = min(g0 + blk, ngrids_full)
        ao = numint.eval_ao(mol, grids.coords[g0:g1], deriv=1)
        rho_drho[:, g0:g1] = numint.eval_rho(
            mol, ao, dm0, xctype="NLC", hermi=1, with_lapl=False)

    rho_i = rho_drho[0, :]
    mask = rho_i >= NLC_REMOVE_ZERO_RHO_GRID_THRESHOLD
    rho_i = rho_i[mask]
    nabla_rho_i = rho_drho[1:4, mask]
    grids_coords = np.ascontiguousarray(grids.coords[mask, :])
    grids_weights = grids.weights[mask]
    ngrids = grids_coords.shape[0]

    gamma_i = nabla_rho_i[0] ** 2 + nabla_rho_i[1] ** 2 + nabla_rho_i[2] ** 2
    omega_i = np.sqrt(C_in_omega * gamma_i ** 2 / rho_i ** 4
                      + (4.0 / 3.0 * np.pi) * rho_i)
    kappa_i = kappa_prefactor * rho_i ** (1.0 / 6.0)

    U_i = np.empty(ngrids); W_i = np.empty(ngrids); A_i = np.empty(ngrids)
    B_i = np.empty(ngrids); C_i = np.empty(ngrids); E_i = np.empty(ngrids)
    libdft.VXC_vv10nlc_hessian_eval_UWABCE(
        U_i.ctypes.data_as(ctypes.c_void_p),
        W_i.ctypes.data_as(ctypes.c_void_p),
        A_i.ctypes.data_as(ctypes.c_void_p),
        B_i.ctypes.data_as(ctypes.c_void_p),
        C_i.ctypes.data_as(ctypes.c_void_p),
        E_i.ctypes.data_as(ctypes.c_void_p),
        grids_coords.ctypes.data_as(ctypes.c_void_p),
        grids_weights.ctypes.data_as(ctypes.c_void_p),
        rho_i.ctypes.data_as(ctypes.c_void_p),
        omega_i.ctypes.data_as(ctypes.c_void_p),
        kappa_i.ctypes.data_as(ctypes.c_void_p),
        ctypes.c_int(ngrids),
    )

    domega_drho_i = np.empty(ngrids)
    domega_dgamma_i = np.empty(ngrids)
    d2omega_drho2_i = np.empty(ngrids)
    d2omega_dgamma2_i = np.empty(ngrids)
    d2omega_drho_dgamma_i = np.empty(ngrids)
    libdft.VXC_vv10nlc_hessian_eval_omega_derivative(
        domega_drho_i.ctypes.data_as(ctypes.c_void_p),
        domega_dgamma_i.ctypes.data_as(ctypes.c_void_p),
        d2omega_drho2_i.ctypes.data_as(ctypes.c_void_p),
        d2omega_dgamma2_i.ctypes.data_as(ctypes.c_void_p),
        d2omega_drho_dgamma_i.ctypes.data_as(ctypes.c_void_p),
        rho_i.ctypes.data_as(ctypes.c_void_p),
        gamma_i.ctypes.data_as(ctypes.c_void_p),
        ctypes.c_double(C_in_omega),
        ctypes.c_int(ngrids),
    )
    dkappa_drho_i = kappa_prefactor * (1.0 / 6.0) * rho_i ** (-5.0 / 6.0)
    d2kappa_drho2_i = kappa_prefactor * (-5.0 / 36.0) * rho_i ** (-11.0 / 6.0)
    f_rho_i = beta + E_i + rho_i * (dkappa_drho_i * U_i + domega_drho_i * W_i)
    f_gamma_i = rho_i * domega_dgamma_i * W_i

    aoslices = mol.aoslice_by_atom()
    drho_dA = np.empty([natm, 3, ngrids], order="C")
    dgamma_dA = np.empty([natm, 3, ngrids], order="C")
    mem_now = lib.current_memory()[0]
    available = max(16e3, max_memory * 0.5 - mem_now) * 1e6
    ao_nbytes = ((10 + 1 * 2 + 3 * 2 + 9) * mol.nao + (3 * 2) * natm) * 8
    blk = int(available / ao_nbytes)
    if blk < 16:
        raise MemoryError("Out of memory for fixed-grid NLC derivative")
    blk = min((blk + 15) // 16 * 16, min_grid_blksize)
    for g0 in range(0, ngrids, blk):
        g1 = min(g0 + blk, ngrids)
        split_ao = numint.eval_ao(mol, grids_coords[g0:g1], deriv=2)
        split_ao = split_ao.transpose(0, 2, 1)
        mu = split_ao[0]
        dmu_dr = split_ao[1:4]
        d2mu_dr2 = get_d2mu_dr2(split_ao)
        split_drho_dr = nabla_rho_i[:, g0:g1]
        split_drho_dA, split_dgamma_dA = get_drhodA_dgammadA_orbital_response(
            d2mu_dr2, dmu_dr, mu, split_drho_dr, dm0, aoslices)
        drho_dA[:, :, g0:g1] = split_drho_dA
        dgamma_dA[:, :, g0:g1] = split_dgamma_dA
    drho_dA = np.ascontiguousarray(drho_dA)
    dgamma_dA = np.ascontiguousarray(dgamma_dA)
    f_rho_A_i = np.empty([natm, 3, ngrids], order="C")
    f_gamma_A_i = np.empty([natm, 3, ngrids], order="C")
    libdft.VXC_vv10nlc_hessian_eval_f_t(
        f_rho_A_i.ctypes.data_as(ctypes.c_void_p),
        f_gamma_A_i.ctypes.data_as(ctypes.c_void_p),
        grids_coords.ctypes.data_as(ctypes.c_void_p),
        grids_weights.ctypes.data_as(ctypes.c_void_p),
        rho_i.ctypes.data_as(ctypes.c_void_p),
        omega_i.ctypes.data_as(ctypes.c_void_p),
        kappa_i.ctypes.data_as(ctypes.c_void_p),
        U_i.ctypes.data_as(ctypes.c_void_p),
        W_i.ctypes.data_as(ctypes.c_void_p),
        A_i.ctypes.data_as(ctypes.c_void_p),
        B_i.ctypes.data_as(ctypes.c_void_p),
        C_i.ctypes.data_as(ctypes.c_void_p),
        domega_drho_i.ctypes.data_as(ctypes.c_void_p),
        domega_dgamma_i.ctypes.data_as(ctypes.c_void_p),
        dkappa_drho_i.ctypes.data_as(ctypes.c_void_p),
        d2omega_drho2_i.ctypes.data_as(ctypes.c_void_p),
        d2omega_dgamma2_i.ctypes.data_as(ctypes.c_void_p),
        d2omega_drho_dgamma_i.ctypes.data_as(ctypes.c_void_p),
        d2kappa_drho2_i.ctypes.data_as(ctypes.c_void_p),
        drho_dA.ctypes.data_as(ctypes.c_void_p),
        dgamma_dA.ctypes.data_as(ctypes.c_void_p),
        ctypes.c_int(ngrids),
        ctypes.c_int(3 * natm),
    )
    drho_dA = None
    dgamma_dA = None
    vmat = np.zeros([natm, 3, mol.nao, mol.nao])

    mem_now = lib.current_memory()[0]
    available = max(16e3, max_memory * 0.5 - mem_now) * 1e6
    ao_nbytes = ((10 + 1 * 2 + 3 * 2 + 9) * mol.nao + (9 * 2)) * 8
    blk = int(available / ao_nbytes)
    if blk < 16:
        raise MemoryError("Out of memory for fixed-grid NLC derivative")
    blk = min((blk + 15) // 16 * 16, min_grid_blksize)

    for i_atom in range(natm):
        aoslice_one_atom = [aoslices[i_atom]]
        d2rho_dAdr = np.empty([3, 3, ngrids])
        for g0 in range(0, ngrids, blk):
            g1 = min(g0 + blk, ngrids)
            split_ao = numint.eval_ao(mol, grids_coords[g0:g1], deriv=2)
            split_ao = split_ao.transpose(0, 2, 1)
            mu = split_ao[0]
            dmu_dr = split_ao[1:4]
            d2mu_dr2 = get_d2mu_dr2(split_ao)
            split_d2rho = get_d2rho_dAdr_orbital_response(
                d2mu_dr2, dmu_dr, mu, dm0, aoslice_one_atom)
            d2rho_dAdr[:, :, g0:g1] = split_d2rho

        for g0 in range(0, ngrids, blk):
            g1 = min(g0 + blk, ngrids)
            split_ao = numint.eval_ao(mol, grids_coords[g0:g1], deriv=2)
            split_ao = split_ao.transpose(0, 2, 1)
            mu = split_ao[0]
            dmu_dr = split_ao[1:4]
            d2mu_dr2 = get_d2mu_dr2(split_ao)
            split_drho_dr = nabla_rho_i[:, g0:g1]
            d2rhodAdr_dot_dmudr = contract(
                "dDg,Dig->dig", d2rho_dAdr[:, :, g0:g1], dmu_dr)
            dF = contract(
                "dig,jg->dij", d2rhodAdr_dot_dmudr,
                mu * f_gamma_i[g0:g1] * grids_weights[g0:g1])
            f_gamma_A_i_mu = contract(
                "dg,ig->dig", f_gamma_A_i[i_atom, :, g0:g1], mu)
            drhodr_dot_dmudr = contract(
                "dig,dg->ig", dmu_dr,
                split_drho_dr * grids_weights[g0:g1])
            dF += contract("dig,jg->dij", f_gamma_A_i_mu, drhodr_dot_dmudr)
            dF += dF.transpose(0, 2, 1)
            dF *= 2
            f_rho_A_i_mu = contract(
                "dg,ig->dig", f_rho_A_i[i_atom, :, g0:g1], mu)
            dF += contract(
                "dig,jg->dij", f_rho_A_i_mu, mu * grids_weights[g0:g1])
            vmat[i_atom, :, :, :] += dF

            p0, p1 = aoslices[i_atom][2:]
            f_rho_dmudA_nu = contract(
                "dig,jg->dij", -dmu_dr[:, p0:p1, :],
                mu * f_rho_i[g0:g1] * grids_weights[g0:g1])
            mu_dot_drhodr = contract(
                "ig,dg->dig", mu,
                split_drho_dr * f_gamma_i[g0:g1] * grids_weights[g0:g1])
            f_gamma_d2mudr2_nu = contract(
                "dDig,Djg->dij", -d2mu_dr2[:, :, p0:p1, :], mu_dot_drhodr)
            dmudr_dot_drhodr = contract(
                "dig,dg->ig", dmu_dr,
                split_drho_dr * f_gamma_i[g0:g1] * grids_weights[g0:g1])
            f_gamma_dmudr_dnudr = contract(
                "dig,jg->dij", -dmu_dr[:, p0:p1, :], dmudr_dot_drhodr)
            dF_ao = f_rho_dmudA_nu + 2 * (
                f_gamma_d2mudr2_nu + f_gamma_dmudr_dnudr)
            vmat[i_atom, :, p0:p1, :] += dF_ao
            vmat[i_atom, :, :, p0:p1] += dF_ao.transpose(0, 2, 1)
        d2rho_dAdr = None
    return vmat
