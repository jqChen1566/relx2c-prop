"""Analytic response and EFG property gradients for restricted open-shell X2C.

Supports ROHF-X2C (pure Hartree-Fock reference) and ROKS-X2C (Kohn-Sham
reference with LDA/GGA/MGGA, range-separated hybrids and NLC potentials).
The static CPKS response is formulated in the restricted open-shell rotation
space: closed (doubly occupied), open (singly occupied) and virtual orbitals.
The orbital Hessian is built from the spin-resolved ROHF/UKS response kernel
and the reference Fock matrices; the right-hand side uses the analytic
Fock-matrix nuclear derivative at fixed density plus the overlap metric
correction.  This is the open-shell counterpart of
:mod:`relx2c_prop.rks_grad` and :mod:`relx2c_prop.uks_grad`.
"""

import numpy as np
from pyscf.scf import hf
from pyscf.x2c import sfx2c1e_grad

from .property_grad import (
    nuclear_efg_vzz_derivatives,
    orbital_relaxed_property_gradient,
)
from .rks_grad import (
    rks_x2c_efg_vzz_operator_and_derivatives,
    spin_free_overlap_derivatives,
)
from .uks_grad import uks_two_e_potential_derivatives, uks_x2c_fock_derivatives

__all__ = [
    "rohf_x2c_fock_derivatives",
    "roks_x2c_fock_derivatives",
    "rohf_cpks_density_responses",
    "rohf_x2c_cpks_efg_vzz_property_gradient",
    "roks_x2c_cpks_efg_vzz_property_gradient",
]


def _rohf_reference_data(mol, mf, P0):
    C = np.asarray(mf.mo_coeff)
    occ = np.asarray(mf.mo_occ)
    if C.ndim != 2 or occ.ndim != 1:
        raise ValueError(
            "restricted open-shell response requires 2D mo_coeff and 1D mo_occ")
    nmo = C.shape[1]
    n_a = (occ > 0).astype(float)
    n_b = (occ == 2).astype(float)
    n_spin = np.vstack((n_a, n_b))
    core = np.where(occ == 2)[0]
    open_ = np.where(occ == 1)[0]
    virt = np.where(occ == 0)[0]
    # Unique rotations between distinct occupation classes.  The first index
    # of each pair is the orbital that is unoccupied for at least one spin.
    pairs = []
    for p in open_:
        for q in core:
            pairs.append((int(p), int(q)))
    for p in virt:
        for q in core:
            pairs.append((int(p), int(q)))
    for p in virt:
        for q in open_:
            pairs.append((int(p), int(q)))
    # If the reference contains non-standard fractional occupations, include
    # all pairs that change at least one spin density.
    for p in range(nmo):
        for q in range(p):
            if (p, q) in pairs:
                continue
            if (n_spin[:, q] - n_spin[:, p]).any():
                pairs.append((int(p), int(q)))
    vhf = mf.get_veff(mol, P0)
    h = mf.get_hcore(mol)
    f_mo = np.array([C.T @ (h + vhf[s]) @ C for s in range(2)])
    return C, occ, n_spin, pairs, f_mo


def _rohf_hessian_operator(mol, mf, P0=None):
    """Return the restricted open-shell orbital Hessian and helper data."""
    if P0 is None:
        P0 = mf.make_rdm1()
    C, occ, n_spin, pairs, f_mo = _rohf_reference_data(mol, mf, P0)
    nao, nmo = C.shape
    npair = len(pairs)
    n_a, n_b = n_spin[0], n_spin[1]
    vresp = mf.gen_response((C, C), (n_a, n_b), hermi=1)

    pair_weights = []
    pair_dms = []
    for p, q in pairs:
        w = n_spin[:, q] - n_spin[:, p]
        outer = np.outer(C[:, p], C[:, q]) + np.outer(C[:, q], C[:, p])
        dm = np.zeros((2, nao, nao))
        for s in range(2):
            if w[s] != 0.0:
                dm[s] = w[s] * outer
        pair_weights.append(w)
        pair_dms.append(dm)

    A = np.zeros((npair, npair))
    for l, (pl, ql) in enumerate(pairs):
        v1 = vresp(pair_dms[l])
        vmo = np.array([C.T @ v1[s] @ C for s in range(2)])
        Ul = np.zeros((nmo, nmo))
        Ul[pl, ql] = 1.0
        Ul[ql, pl] = -1.0
        for k, (pk, qk) in enumerate(pairs):
            w = pair_weights[k]
            val = 0.0
            for s in range(2):
                if w[s] == 0.0:
                    continue
                comm = (Ul.T @ f_mo[s] + f_mo[s] @ Ul)[pk, qk]
                val += w[s] * (comm + vmo[s][pk, qk])
            A[k, l] = val
    A = 0.5 * (A + A.T)
    return {
        "C": C, "occ": occ, "n_spin": n_spin, "pairs": pairs,
        "pair_weights": pair_weights, "f_mo": f_mo, "vresp": vresp,
        "A": A,
    }


def rohf_cpks_density_responses(mf, h1s, s1s, P0=None, mol=None):
    """Static ROHF/ROKS CPKS total and spin density responses.

    ``h1s`` must have shape ``(2, natm, ncoord, nao, nao)`` (alpha/beta Fock
    derivatives at fixed density) and ``s1s`` shape
    ``(natm, ncoord, nao, nao)``.  Returns ``(P1_total, P1_spin)`` with
    shapes ``(natm, ncoord, nao, nao)`` and
    ``(2, natm, ncoord, nao, nao)``.
    """
    if mol is None:
        mol = mf.mol
    if P0 is None:
        P0 = mf.make_rdm1()
    P0 = np.asarray(P0)
    h1s = np.asarray(h1s)
    s1s = np.asarray(s1s)
    if h1s.ndim != 5 or h1s.shape[0] != 2:
        raise ValueError("h1s must have shape (2, natm, ncoord, nao, nao)")
    if s1s.ndim != 4:
        raise ValueError("s1s must have shape (natm, ncoord, nao, nao)")
    natm, ncoord, nao, _ = s1s.shape
    npert = natm * ncoord
    data = _rohf_hessian_operator(mol, mf, P0=P0)
    C = data["C"]
    n_spin = data["n_spin"]
    pairs = data["pairs"]
    pair_weights = data["pair_weights"]
    f_mo = data["f_mo"]
    A = data["A"]
    vresp = data["vresp"]
    npair = len(pairs)

    h1_flat = h1s.reshape(2, npert, nao, nao)
    s1_flat = s1s.reshape(npert, nao, nao)
    P1_total = np.zeros((npert, nao, nao))
    P1_spin = np.zeros((2, npert, nao, nao))
    for ip in range(npert):
        s1mo = C.T @ s1_flat[ip] @ C
        Usym = -0.5 * s1mo
        P_s1 = np.zeros((2, nao, nao))
        for s in range(2):
            M = Usym * n_spin[s][None, :] + n_spin[s][:, None] * Usym
            P_s1[s] = C @ M @ C.T
        v1s = vresp(P_s1)
        v1mo = np.array([C.T @ v1s[s] @ C for s in range(2)])
        b = np.zeros(npair)
        c = np.zeros(npair)
        for k, (pk, qk) in enumerate(pairs):
            w = pair_weights[k]
            for s in range(2):
                if w[s] == 0.0:
                    continue
                h1mo = C.T @ h1_flat[s, ip] @ C
                b[k] += w[s] * h1mo[pk, qk]
                cf = (Usym[pk, :] @ f_mo[s][:, qk]
                      + f_mo[s][pk, :] @ Usym[:, qk])
                c[k] += w[s] * (cf + v1mo[s][pk, qk])
        if npair:
            x = np.linalg.solve(A, -(b + c))
        else:
            x = np.zeros(0)
        U = Usym.copy()
        for k, (pk, qk) in enumerate(pairs):
            U[pk, qk] += x[k]
            U[qk, pk] -= x[k]
        P1_a = np.zeros((nao, nao))
        P1_b = np.zeros((nao, nao))
        for s in range(2):
            Ps1 = C @ (U * n_spin[s][None, :]
                       + n_spin[s][:, None] * U.T) @ C.T
            Ps1 = 0.5 * (Ps1 + Ps1.T)
            if s == 0:
                P1_a = Ps1
            else:
                P1_b = Ps1
        P1_spin[0, ip] = P1_a
        P1_spin[1, ip] = P1_b
        P1_total[ip] = P1_a + P1_b
    return (P1_total.reshape(natm, ncoord, nao, nao),
            P1_spin.reshape(2, natm, ncoord, nao, nao))


def rohf_x2c_fock_derivatives(mol, mf, P0=None, atom_ids=None, grids=None,
                              hyb=None, grid_response=True):
    """Analytic ROHF-X2C / ROKS-X2C Fock-matrix nuclear derivatives.

    For a pure ROHF reference the exchange-only spin-resolved Fock derivative
    is assembled from the X2C hcore derivative and analytic two-electron
    integral derivatives.  For ROKS references this delegates to
    :func:`relx2c_prop.uks_grad.uks_x2c_fock_derivatives`, which includes the
    spin-resolved XC/NLC potential derivative.
    """
    if atom_ids is None:
        atom_ids = list(range(mol.natm))
    else:
        atom_ids = list(atom_ids)
    if P0 is None:
        P0 = mf.make_rdm1()
    P0 = np.asarray(P0)
    if P0.ndim != 3 or P0.shape[0] != 2:
        raise ValueError("ROHF/ROKS density matrix must have shape (2, nao, nao)")
    if isinstance(mf, hf.KohnShamDFT):
        return uks_x2c_fock_derivatives(
            mol, mf, P0=P0, atom_ids=atom_ids, grids=grids, hyb=hyb,
            grid_response=grid_response)
    if not hasattr(mf, "with_x2c"):
        raise ValueError(
            "mf must be a spin-free X2C ROHF/ROKS object (ROHF(mol).x2c())")
    nao = mol.nao
    hgen = sfx2c1e_grad.hcore_grad_generator(mf.with_x2c, mol)
    hcore1 = np.empty((len(atom_ids), 3, nao, nao))
    for k, ia in enumerate(atom_ids):
        hcore1[k] = hgen(ia)
    s1 = spin_free_overlap_derivatives(mol, atom_ids=atom_ids)
    v1 = uks_two_e_potential_derivatives(
        mol, P0, atom_ids=atom_ids, hyb=1.0, omega=0.0)
    return hcore1[None] + v1, s1


def roks_x2c_fock_derivatives(mol, mf, P0=None, atom_ids=None, grids=None,
                              hyb=None, grid_response=True):
    """Analytic ROKS-X2C Fock-matrix nuclear derivatives (spin blocks)."""
    return uks_x2c_fock_derivatives(
        mol, mf, P0=P0, atom_ids=atom_ids, grids=grids, hyb=hyb,
        grid_response=grid_response)


def rohf_x2c_cpks_efg_vzz_property_gradient(mol, mf, atom_idx=0, P0=None,
                                            atom_ids=None, h_origin=1e-4,
                                            grids=None, h1s=None, s1s=None,
                                            W0=None, W1=None, xr=None,
                                            grid_response=True):
    """Orbital-relaxed ROHF/ROKS-X2C EFG Vzz property gradient via CPKS."""
    if atom_ids is None:
        atom_ids = list(range(mol.natm))
    else:
        atom_ids = list(atom_ids)
    if P0 is None:
        P0 = mf.make_rdm1()
    P0 = np.asarray(P0)
    P_total = P0[0] + P0[1]
    if h1s is None or s1s is None:
        if isinstance(mf, hf.KohnShamDFT):
            h1s, s1s = roks_x2c_fock_derivatives(
                mol, mf, P0=P0, atom_ids=atom_ids, grids=grids,
                grid_response=grid_response)
        else:
            h1s, s1s = rohf_x2c_fock_derivatives(
                mol, mf, P0=P0, atom_ids=atom_ids)
    if W0 is None or W1 is None:
        W0, W1 = rks_x2c_efg_vzz_operator_and_derivatives(
            mol, mf, atom_idx=atom_idx, h_origin=h_origin,
            atom_ids=atom_ids, xr=xr)
    P1_total, _ = rohf_cpks_density_responses(
        mf, h1s, s1s, P0=P0, mol=mol)
    g_el = orbital_relaxed_property_gradient(W0, W1, P_total, P1_total)
    g_nuc = nuclear_efg_vzz_derivatives(mol, atom_idx)[atom_ids]
    return g_el + g_nuc, W0, W1, P1_total


def roks_x2c_cpks_efg_vzz_property_gradient(mol, mf, atom_idx=0, P0=None,
                                            atom_ids=None, h_origin=1e-4,
                                            grids=None, h1s=None, s1s=None,
                                            W0=None, W1=None, xr=None,
                                            grid_response=True):
    """Alias of :func:`rohf_x2c_cpks_efg_vzz_property_gradient` for ROKS."""
    return rohf_x2c_cpks_efg_vzz_property_gradient(
        mol, mf, atom_idx=atom_idx, P0=P0, atom_ids=atom_ids,
        h_origin=h_origin, grids=grids, h1s=h1s, s1s=s1s, W0=W0, W1=W1,
        xr=xr, grid_response=grid_response)
