"""Analytic nuclear derivatives for the spin-orbital (GHF-X2C) Hamiltonian.

All matrices are expressed in PySCF's spin-orbital ordering: the first spatial
block is spin alpha and the second block spin beta.  The X2C working basis is
the uncontracted ``xmol`` basis returned by ``SpinOrbitalX2CHelper.get_xmol``;
derivatives are finally contracted back to the user's orbital basis.

The implementation is the complex Hermitian analogue of
``pyscf.x2c.sfx2c1e_grad.gen_sf_hfw``.  It includes analytic first-order
spin-orbital X2C quantities X1/R1 and the analytic derivative of the
spin-dependent operator W = (sigma.p) V (sigma.p).  The two-electron potential
derivative is evaluated from ``int2e_ip1`` and the permutation/translation
identity for the four basis centers.
"""

import numpy as np
import scipy.linalg
from pyscf import gto, lib
from pyscf.x2c import x2c

C_LIGHT = lib.param.LIGHT_SPEED


def _block_diag(a):
    return x2c._block_diag(a)


def _spinor_to_spinorb(xmol):
    ca, cb = xmol.sph2spinor_coeff()
    return np.vstack([ca, cb])


def _matrix_sqrt(H):
    w, v = scipy.linalg.eigh(H)
    if np.any(w <= 0):
        raise ValueError("matrix must be positive definite")
    return v @ (np.sqrt(w)[:, None] * v.conj().T)


def _matrix_invsqrt(H):
    w, v = scipy.linalg.eigh(H)
    if np.any(w <= 0):
        raise ValueError("matrix must be positive definite")
    return v @ ((1.0 / np.sqrt(w))[:, None] * v.conj().T)


def _sqrt_deriv_matrix(H, dH, power):
    """Derivative of a Hermitian matrix power (+1/2 or -1/2) at H, dH."""
    w, v = scipy.linalg.eigh(H)
    if np.any(w <= 0):
        raise ValueError("matrix must be positive definite")
    dH_v = v.conj().T @ dH @ v
    sw = np.sqrt(w)
    if power == 0.5:
        D = dH_v / (sw[:, None] + sw[None, :])
    elif power == -0.5:
        D = -dH_v / (sw[:, None] * sw[None, :]
                     * (sw[:, None] + sw[None, :]))
    else:
        raise ValueError("power must be +0.5 or -0.5")
    return v @ D @ v.conj().T


def _r_and_deriv(S, s_nesc, dS, ds_nesc):
    """Renormalization R = S^-1/2 (S^-1/2 s_nesc S^-1/2)^-1/2 S^1/2 and dR."""
    Ssqrt = _matrix_sqrt(S)
    Sinvsqrt = _matrix_invsqrt(S)
    B = Sinvsqrt @ s_nesc @ Sinvsqrt
    Binvsqrt = _matrix_invsqrt(B)
    R = Sinvsqrt @ Binvsqrt @ Ssqrt

    dSsqrt = _sqrt_deriv_matrix(S, dS, +0.5)
    dSinvsqrt = _sqrt_deriv_matrix(S, dS, -0.5)
    dB = (dSinvsqrt @ s_nesc @ Sinvsqrt
          + Sinvsqrt @ ds_nesc @ Sinvsqrt
          + Sinvsqrt @ s_nesc @ dSinvsqrt)
    dBinvsqrt = _sqrt_deriv_matrix(B, dB, -0.5)
    dR = (dSinvsqrt @ Binvsqrt @ Ssqrt
          + Sinvsqrt @ dBinvsqrt @ Ssqrt
          + Sinvsqrt @ Binvsqrt @ dSsqrt)
    return R, dR


def constituent_matrices(xmol):
    """Return (S, T, V, W) in the uncontracted spin-orbital basis.

    W is the spin-dependent operator lifted to the spin-orbital basis with
    PySCF's ``_sigma_dot`` mapping.
    """
    bd = _block_diag
    S = bd(xmol.intor_symmetric("int1e_ovlp"))
    T = bd(xmol.intor_symmetric("int1e_kin"))
    V = bd(xmol.intor_symmetric("int1e_nuc"))
    W = x2c._sigma_dot(xmol.intor("int1e_spnucsp"))
    return S, T, V, W


def constituent_derivatives(xmol, atom_id):
    """Analytic Cartesian derivatives of S, T, V, W for one atom.

    Returns arrays of shape (3, nso, nso) in the spin-orbital basis of xmol.
    """
    bd = _block_diag
    nao = xmol.nao_nr()
    nso = 2 * nao
    i0, i1 = xmol.aoslice_by_atom()[atom_id][2:4]
    z = xmol.atom_charge(atom_id)
    s1_sp = xmol.intor("int1e_ipovlp", comp=3)
    t1_sp = xmol.intor("int1e_ipkin", comp=3)
    v1_sp = xmol.intor("int1e_ipnuc", comp=3)
    with xmol.with_rinv_at_nucleus(atom_id):
        rinv1 = -z * xmol.intor("int1e_iprinv", comp=3)
        ipsp_sr = xmol.intor("int1e_ipspnucsp_spinor", comp=3)
        wn = -z * xmol.intor("int1e_ipsprinvsp_spinor", comp=3)
    p0, p1 = xmol.aoslice_2c_by_atom()[atom_id][2:4]
    U = _spinor_to_spinorb(xmol)

    S1 = np.zeros((3, nso, nso), dtype=complex)
    T1 = np.zeros_like(S1)
    V1 = np.zeros_like(S1)
    W1 = np.zeros_like(S1)
    for ic in range(3):
        scc = np.zeros((nao, nao), dtype=float)
        scc[i0:i1, :] = -s1_sp[ic, i0:i1, :]
        scc[:, i0:i1] -= s1_sp[ic, i0:i1, :].T
        tcc = np.zeros((nao, nao), dtype=float)
        tcc[i0:i1, :] = -t1_sp[ic, i0:i1, :]
        tcc[:, i0:i1] -= t1_sp[ic, i0:i1, :].T
        r = rinv1[ic].copy()
        r[i0:i1, :] -= v1_sp[ic, i0:i1, :]
        vcc = r + r.T

        raw = wn[ic].copy()
        raw[p0:p1, :] -= ipsp_sr[ic][p0:p1, :]
        dW_sr = raw + raw.conj().T
        dW_orb = U @ dW_sr @ U.conj().T

        S1[ic] = bd(scc)
        T1[ic] = bd(tcc)
        V1[ic] = bd(vcc)
        W1[ic] = dW_orb
    return S1, T1, V1, W1


def _two_e_derivative_tensor(mol, atom_id, omega=None):
    """Analytic derivative of (pq|rs) wrt moving atom_id (chemists' notation).

    ``omega=None`` evaluates the full Coulomb kernel; a positive ``omega``
    selects the long-range erf kernel and a negative ``omega`` the short-range
    erfc kernel, following PySCF's ``with_range_coulomb`` convention.
    """
    nao = mol.nao_nr()
    p0, p1 = mol.aoslice_by_atom()[atom_id][2:4]
    on = np.zeros(nao)
    on[p0:p1] = 1.0
    if omega is None:
        I1 = mol.intor("int2e_ip1", comp=3)
    else:
        with mol.with_range_coulomb(omega):
            I1 = mol.intor("int2e_ip1", comp=3)
    dI = -(np.einsum("p,xpqrs->xpqrs", on, I1)
           + np.einsum("q,xqprs->xpqrs", on, I1)
           + np.einsum("r,xrspq->xpqrs", on, I1)
           + np.einsum("s,xsrqp->xpqrs", on, I1))
    return dI


def ghf_x2c_hcore_derivatives(mol, atom_ids=None, verbose=False):
    """Analytic nuclear derivatives of the GHF-X2C hcore matrix.

    Returns an array of shape (len(atom_ids), 3, nso, nso) in the contracted
    spin-orbital basis of ``mol``.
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
    c_fw0 = np.vstack((R0, X0 @ R0))
    h0_fw_half = h0 @ c_fw0

    if verbose:
        x_ref = helper.get_xmat(xmol)
        h_fw_ref = x2c._get_hcore_fw(T, V, W, S, x_ref, c)
        h_fw0 = c_fw0.conj().T @ h0 @ c_fw0
        print("X0 vs helper.get_xmat", np.max(np.abs(X0 - x_ref)))
        print("h_fw0 vs _get_hcore_fw", np.max(np.abs(h_fw0 - h_fw_ref)))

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
    nso_c = 2 * mol.nao_nr()
    out = np.zeros((len(atom_ids), 3, nso_c, nso_c), dtype=complex)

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

        hfw1 = np.empty((3, nso, nso), dtype=complex)
        for ic in range(3):
            _, R1 = _r_and_deriv(S, s_nesc0, S1[ic], s_nesc1[ic])
            c_fw1 = np.vstack((R1, X0 @ R1 + x1[ic] @ R0))
            term = c_fw1.conj().T @ h0_fw_half
            hfw1[ic] = (term + term.conj().T
                        + c_fw0.conj().T @ h1_ao[ic] @ c_fw0)
        if C_t is not None:
            hfw1 = lib.einsum("pi,xpq,qj->xij", C_t, hfw1, C_t)
        out[iia] = hfw1
    return out


def ghf_x2c_overlap_derivatives(mol, atom_ids=None):
    """Analytic nuclear derivatives of the spin-orbital overlap matrix.

    Returns an array of shape (len(atom_ids), 3, 2*nao, 2*nao).
    """
    if atom_ids is None:
        atom_ids = list(range(mol.natm))
    else:
        atom_ids = list(atom_ids)
    nao = mol.nao_nr()
    nso = 2 * nao
    s1_sp = mol.intor("int1e_ipovlp", comp=3)
    out = np.zeros((len(atom_ids), 3, nso, nso), dtype=float)
    for iia, ia in enumerate(atom_ids):
        i0, i1 = mol.aoslice_by_atom()[ia][2:4]
        for ic in range(3):
            scc = np.zeros((nao, nao), dtype=float)
            scc[i0:i1, :] = -s1_sp[ic, i0:i1, :]
            scc[:, i0:i1] -= s1_sp[ic, i0:i1, :].T
            out[iia, ic] = _block_diag(scc)
    return out


def _dJ_dK_from_dI(dI, d):
    dJ = np.einsum("xpqrs,rs->xpq", dI, d)
    dK = np.einsum("xprqs,rs->xpq", dI, d)
    return dJ, dK


def ghf_veff_derivatives(mol, P0, atom_ids=None):
    """Analytic nuclear derivatives of the GHF veff(P0) = J(P0) - K(P0) matrix.

    P0 is a 2N x 2N complex Hermitian spin-orbital density matrix in the
    spin-blocked ordering used by PySCF's GHF code.  Returns an array of shape
    (len(atom_ids), 3, 2N, 2N).
    """
    if atom_ids is None:
        atom_ids = list(range(mol.natm))
    else:
        atom_ids = list(atom_ids)
    nao = mol.nao_nr()
    nso = 2 * nao
    dmaa = P0[:nao, :nao]
    dmab = P0[:nao, nao:]
    dmbb = P0[nao:, nao:]
    dtot = dmaa + dmbb
    out = np.zeros((len(atom_ids), 3, nso, nso), dtype=complex)
    for iia, ia in enumerate(atom_ids):
        dI = _two_e_derivative_tensor(mol, ia)
        dJtot, _ = _dJ_dK_from_dI(dI, dtot)
        _, dKaa = _dJ_dK_from_dI(dI, dmaa)
        _, dKbb = _dJ_dK_from_dI(dI, dmbb)
        _, dKab = _dJ_dK_from_dI(dI, dmab)
        out[iia, :, :nao, :nao] = dJtot - dKaa
        out[iia, :, nao:, nao:] = dJtot - dKbb
        out[iia, :, :nao, nao:] = -dKab
        out[iia, :, nao:, :nao] = -dKab.conj().transpose(0, 2, 1)
    return out


def ghf_x2c_fock_derivatives(mol, mf, P0=None, atom_ids=None):
    """Assemble CPHF perturbation matrices d(hcore+veff(P0))/dR and dS/dR.

    Returns (h1, s1), each of shape (len(atom_ids), 3, 2N, 2N) in the
    contracted spin-orbital basis.
    """
    if P0 is None:
        P0 = mf.make_rdm1()
    hc1 = ghf_x2c_hcore_derivatives(mol, atom_ids=atom_ids)
    v1 = ghf_veff_derivatives(mol, P0, atom_ids=atom_ids)
    s1 = ghf_x2c_overlap_derivatives(mol, atom_ids=atom_ids)
    return hc1 + v1, s1


def _nuclear_repulsion_gradient(mol, atom_ids):
    coords = mol.atom_coords(unit="Bohr")
    z = mol.atom_charges()
    g = np.zeros((len(atom_ids), 3))
    for k, ia in enumerate(atom_ids):
        for ib in range(mol.natm):
            if ia == ib:
                continue
            d = coords[ia] - coords[ib]
            r = np.linalg.norm(d)
            g[k] -= z[ia] * z[ib] * d / r**3
    return g


def ghf_x2c_energy_gradient(mol, mf, P0=None, atom_ids=None,
                            include_nuclear=True):
    """Analytic GHF-X2C total energy gradient for atom_ids.

    For a stationary GHF-X2C state:
      dE/dR = Tr(P h1) + 1/2 Tr(P veff1) - Tr(W S1) + dE_nuc/dR,
    where W = C_occ diag(eps_occ) C_occ^dagger is the energy-weighted density
    matrix.  The first term uses the analytic spin-orbital X2C hcore
    derivative; the second uses analytic two-electron integral derivatives.
    """
    if atom_ids is None:
        atom_ids = list(range(mol.natm))
    else:
        atom_ids = list(atom_ids)
    if P0 is None:
        P0 = mf.make_rdm1()
    hc1 = ghf_x2c_hcore_derivatives(mol, atom_ids=atom_ids)
    v1 = ghf_veff_derivatives(mol, P0, atom_ids=atom_ids)
    s1 = ghf_x2c_overlap_derivatives(mol, atom_ids=atom_ids)
    C = mf.mo_coeff
    occ = mf.mo_occ > 0
    eps = mf.mo_energy
    Co = C[:, occ]
    W = (Co * eps[occ][None, :]) @ Co.conj().T
    g = np.zeros((len(atom_ids), 3))
    for k in range(len(atom_ids)):
        for ic in range(3):
            e1 = np.einsum("ij,ji->", hc1[k, ic], P0).real
            e2 = 0.5 * np.einsum("ij,ji->", v1[k, ic], P0).real
            e3 = -np.einsum("ij,ji->", W, s1[k, ic]).real
            g[k, ic] = e1 + e2 + e3
    if include_nuclear:
        g += _nuclear_repulsion_gradient(mol, atom_ids)
    return g

