"""SCF builders and UHF-CPHF response helpers (geometry gradients)."""

import numpy as np
import scipy.linalg
from pyscf import gto, scf
from pyscf.scf import cphf, ucphf


def build_uhf(coords_bohr, symbols, spin=1, basis="x2c-SVPall", dm0=None, conv_tol=1e-12):
    atom = [(symbols[i], coords_bohr[i]) for i in range(len(symbols))]
    mol = gto.M(atom=atom, basis=basis, unit="Bohr", spin=spin, verbose=0)
    mol.max_memory = 500
    mf = scf.UHF(mol).x2c()
    mf.max_memory = 500
    mf.conv_tol = conv_tol
    if dm0 is None:
        mf.kernel()
    else:
        mf.kernel(dm0=dm0)
    return mol, mf


def build_rhf(coords_bohr, symbols, basis="x2c-SVPall", dm0=None, conv_tol=1e-10, spin=0):
    atom = [(symbols[i], coords_bohr[i]) for i in range(len(symbols))]
    mol = gto.M(atom=atom, basis=basis, unit="Bohr", spin=spin, verbose=0)
    mol.max_memory = 500
    mf = scf.RHF(mol).x2c()
    mf.max_memory = 500
    mf.conv_tol = conv_tol
    if dm0 is None:
        mf.kernel()
    else:
        mf.kernel(dm0=dm0)
    return mol, mf


def gen_vind_uhf(mf, mo_coeff, mo_occ):
    nao, nmoa = mo_coeff[0].shape
    nmob = mo_coeff[1].shape[1]
    mocca = mo_coeff[0][:, mo_occ[0] > 0]
    moccb = mo_coeff[1][:, mo_occ[1] > 0]
    nocca = mocca.shape[1]
    noccb = moccb.shape[1]
    vresp = mf.gen_response(mo_coeff, mo_occ, hermi=1)

    def fx(mo1):
        mo1 = mo1.reshape(-1, nmoa * nocca + nmob * noccb)
        nset = len(mo1)
        dm1 = np.empty((2, nset, nao, nao))
        for i, x in enumerate(mo1):
            xa = x[:nmoa * nocca].reshape(nmoa, nocca)
            xb = x[nmoa * nocca:].reshape(nmob, noccb)
            dma = mo_coeff[0] @ xa @ mocca.T
            dmb = mo_coeff[1] @ xb @ moccb.T
            dm1[0, i] = dma + dma.T
            dm1[1, i] = dmb + dmb.T
        v1 = vresp(dm1)
        v1vo = np.empty_like(mo1)
        for i in range(nset):
            v1vo[i, :nmoa * nocca] = (mo_coeff[0].T @ v1[0, i] @ mocca).ravel()
            v1vo[i, nmoa * nocca:] = (mo_coeff[1].T @ v1[1, i] @ moccb).ravel()
        return v1vo

    return fx


def fock_uhf_at(coords_bohr, symbols, spin, P0, basis="x2c-SVPall"):
    atom = [(symbols[i], coords_bohr[i]) for i in range(len(symbols))]
    mol = gto.M(atom=atom, basis=basis, unit="Bohr", spin=spin, verbose=0)
    mol.max_memory = 500
    mf = scf.UHF(mol).x2c()
    mf.max_memory = 500
    h = mf.get_hcore(mol)
    v = mf.get_veff(mol, dm=P0)
    return mol, h + v[0], h + v[1], mol.intor("int1e_ovlp")


def _uhf_cphf_response(mol, mf, symbols, coords_bohr, spin=1, basis="x2c-SVPall",
                       h=1e-4, combine="sum"):
    mo_coeff = mf.mo_coeff
    mo_occ = mf.mo_occ
    mo_energy = mf.mo_energy
    mocca = mo_coeff[0][:, mo_occ[0] > 0]
    moccb = mo_coeff[1][:, mo_occ[1] > 0]
    nocca = mocca.shape[1]
    noccb = moccb.shape[1]
    P0 = mf.make_rdm1()
    fx = gen_vind_uhf(mf, mo_coeff, mo_occ)
    results = []
    for ia in range(mol.natm):
        h1a_list, h1b_list, s1a_list, s1b_list = [], [], [], []
        for a in range(3):
            cp = coords_bohr.copy(); cm = coords_bohr.copy()
            cp[ia, a] += h; cm[ia, a] -= h
            _, Fap, Fbp, Sp = fock_uhf_at(cp, symbols, spin, P0, basis)
            _, Fam, Fbm, Sm = fock_uhf_at(cm, symbols, spin, P0, basis)
            s1 = (Sp - Sm) / (2 * h)
            h1a_list.append(mo_coeff[0].T @ ((Fap - Fam) / (2 * h)) @ mocca)
            h1b_list.append(mo_coeff[1].T @ ((Fbp - Fbm) / (2 * h)) @ moccb)
            s1a_list.append(mo_coeff[0].T @ s1 @ mocca)
            s1b_list.append(mo_coeff[1].T @ s1 @ moccb)
        mo1, e1 = ucphf.solve(
            fx, mo_energy, mo_occ,
            (np.asarray(h1a_list), np.asarray(h1b_list)),
            (np.asarray(s1a_list), np.asarray(s1b_list)),
            tol=1e-9, verbose=0,
        )
        mo1a_ao = np.einsum("pq,xqi->xpi", mo_coeff[0], np.asarray(mo1[0]).reshape(3, -1, nocca))
        mo1b_ao = np.einsum("pq,xqi->xpi", mo_coeff[1], np.asarray(mo1[1]).reshape(3, -1, noccb))
        dm1a = np.einsum("xpi,qi->xpq", mo1a_ao, mocca) + np.einsum("pi,xqi->xpq", mocca, mo1a_ao)
        dm1b = np.einsum("xpi,qi->xpq", mo1b_ao, moccb) + np.einsum("pi,xqi->xpq", moccb, mo1b_ao)
        results.append(dm1a + dm1b if combine == "sum" else dm1a - dm1b)
    return results


def uhf_cphf_density_response(mol, mf, symbols, coords_bohr, spin=1, basis="x2c-SVPall", h=1e-4):
    """Total-density (alpha+beta) response dm1/dR for each atom and Cartesian axis."""
    return _uhf_cphf_response(mol, mf, symbols, coords_bohr, spin, basis, h, combine="sum")


def uhf_cphf_spin_response(mol, mf, symbols, coords_bohr, spin=1, basis="x2c-SVPall", h=1e-4):
    """Spin-density (alpha-beta) response dm1/dR for each atom and Cartesian axis."""
    return _uhf_cphf_response(mol, mf, symbols, coords_bohr, spin, basis, h, combine="diff")


def rks_cpks_responses(mf, h1s, s1s, max_cycle=100, tol=1e-11):
    """Static closed-shell RKS/RHF CPKS density responses to perturbations.

    Parameters
    ----------
    mf : RKS/RHF (including X2C variants) mean-field object
    h1s : ndarray (npert, nao, nao)
        Derivative of the Fock matrix at fixed density (hcore + veff(P0)).
    s1s : ndarray (npert, nao, nao)
        Derivative of the AO overlap matrix.

    Returns
    -------
    P1s : ndarray (npert, nao, nao)
        First-order total density matrices (closed-shell convention, trace
        consistent with ``mf.make_rdm1()``).  For RKS references the response
        kernel from ``mf.gen_response(..., singlet=None)`` includes the XC
        kernel; for RHF it reduces to the usual CPHF kernel.
    """
    h1s = np.asarray(h1s)
    s1s = np.asarray(s1s)
    if h1s.ndim == 2:
        h1s = h1s[None]
    if s1s.ndim == 2:
        s1s = s1s[None]
    npert = h1s.shape[0]
    if s1s.shape[0] == 1 and npert > 1:
        s1s = np.broadcast_to(s1s, (npert,) + s1s.shape[1:])
    C = mf.mo_coeff
    occ = mf.mo_occ > 0
    Co = C[:, occ]
    nmo, nocc = C.shape[1], Co.shape[1]
    vresp = mf.gen_response(C, mf.mo_occ, singlet=None, hermi=1)

    def fx(mo1):
        arr = np.asarray(mo1).reshape(-1, nmo, nocc)
        out = np.zeros_like(arr)
        for i, x in enumerate(arr):
            C1 = C @ x
            dm = 2.0 * (C1 @ Co.T + Co @ C1.T)
            dm = 0.5 * (dm + dm.T)
            v1 = vresp(dm)
            out[i] = C.T @ v1 @ Co
        return out.reshape(np.shape(mo1))

    P1s = np.empty((npert, C.shape[0], C.shape[0]))
    for ip in range(npert):
        h1 = C.T @ h1s[ip] @ Co
        s1 = C.T @ s1s[ip] @ Co
        mo1, _ = cphf.solve(
            fx, mf.mo_energy, mf.mo_occ, h1, s1,
            max_cycle=max_cycle, tol=tol, hermi=False, verbose=0)
        C1 = C @ mo1
        P1 = 2.0 * (C1 @ Co.T + Co @ C1.T)
        P1s[ip] = 0.5 * (P1 + P1.T)
    return P1s


def _ghf_cphf_setup(mf):
    C = mf.mo_coeff
    occ = mf.mo_occ > 0
    eps = mf.mo_energy
    Co = C[:, occ]
    Cv = C[:, ~occ]
    eo = eps[occ]
    ev = eps[~occ]
    nvir, nocc = Cv.shape[1], Co.shape[1]
    vind = mf.gen_response(C, mf.mo_occ, hermi=1)
    return {
        "C": C, "Co": Co, "Cv": Cv, "eo": eo, "ev": ev,
        "nvir": nvir, "nocc": nocc, "vind": vind,
        "dim": nvir * nocc,
    }


def ghf_cphf_hessian(mf):
    """Real-linear GHF orbital Hessian A (2*nvir*nocc square matrix).

    The variable vector is [Re(X).ravel(), Im(X).ravel()] for the complex
    occupied-virtual rotation block X.  The matrix is symmetric for a
    stationary reference; near-zero or negative eigenvalues diagnose Goldstone
    modes or reference-state instabilities.
    """
    st = _ghf_cphf_setup(mf)
    Cv, Co, eo, ev, vind = st["Cv"], st["Co"], st["eo"], st["ev"], st["vind"]
    nvir, nocc, dim = st["nvir"], st["nocc"], st["dim"]

    def apply_A(vec):
        X = (vec[:dim] + 1j * vec[dim:]).reshape(nvir, nocc)
        dP = Cv @ X @ Co.conj().T + Co @ X.conj().T @ Cv.conj().T
        dP = 0.5 * (dP + dP.conj().T)
        GdP = vind(dP)
        AX = (ev[:, None] - eo[None, :]) * X + Cv.conj().T @ GdP @ Co
        return np.concatenate([AX.real.ravel(), AX.imag.ravel()])

    A = np.zeros((2 * dim, 2 * dim))
    for col in range(2 * dim):
        v = np.zeros(2 * dim)
        v[col] = 1.0
        A[:, col] = apply_A(v)
    return A


def ghf_cphf_responses(mf, h1s, s1s, zero_mode_cutoff=None, hessian=None):
    """Static GHF orbital response for several perturbations sharing the same reference.

    GHF complex orbitals live in a real-linear (Hermitian) density space, so
    the CPHF equations are solved as a real 2*dim system coupling real and
    imaginary components of the occupied-virtual rotation block X. The orbital
    Hessian A is assembled once and reused for all perturbations.

    Parameters
    ----------
    mf : GHF-X2C (or GHF) SCF object
    h1s : ndarray (npert, nso, nso)
        Derivative of the full Fock matrix at fixed density
        (hcore + veff(P0)) for each perturbation. Hermitian matrices.
    s1s : ndarray (npert, nso, nso) or (nso, nso)
        Derivative of the overlap matrix for each perturbation.
    zero_mode_cutoff : float or None
        If not None, diagonalize the symmetric Hessian A and use the
        pseudoinverse dropping eigenmodes with |eigenvalue| below this cutoff.
        Useful for symmetry-related Goldstone modes in linear molecules.
    hessian : ndarray or None
        Optional precomputed Hessian from `ghf_cphf_hessian`.

    Returns
    -------
    P1s : ndarray (npert, nso, nso), complex Hermitian
        First-order density matrices.
    """
    h1s = np.asarray(h1s)
    s1s = np.asarray(s1s)
    if h1s.ndim == 2:
        h1s = h1s[None]
    if s1s.ndim == 2:
        s1s = s1s[None]
    npert = h1s.shape[0]
    if s1s.shape[0] == 1 and npert > 1:
        s1s = np.broadcast_to(s1s, (npert,) + s1s.shape[1:])

    st = _ghf_cphf_setup(mf)
    C, Co, Cv = st["C"], st["Co"], st["Cv"]
    eo, vind = st["eo"], st["vind"]
    nvir, nocc, dim = st["nvir"], st["nocc"], st["dim"]

    P_Ys = np.empty((npert, C.shape[0], C.shape[0]), dtype=complex)
    bs = np.empty((npert, nvir, nocc), dtype=complex)
    for ip in range(npert):
        h1 = h1s[ip]
        s1 = s1s[ip]
        Yoo = -0.5 * (Co.conj().T @ s1 @ Co)
        P_Y = 2.0 * (Co @ Yoo @ Co.conj().T)
        P_Y = 0.5 * (P_Y + P_Y.conj().T)
        GY = vind(P_Y)
        b = (Cv.conj().T @ (h1 + GY) @ Co
             - (Cv.conj().T @ s1 @ Co) * eo[None, :])
        P_Ys[ip] = P_Y
        bs[ip] = b

    A = ghf_cphf_hessian(mf) if hessian is None else np.asarray(hessian)
    rhs = np.concatenate([-bs.real.reshape(npert, dim).T,
                          -bs.imag.reshape(npert, dim).T], axis=0)
    if zero_mode_cutoff is None:
        sol = np.linalg.solve(A, rhs)
    else:
        A_sym = 0.5 * (A + A.T)
        w, V = scipy.linalg.eigh(A_sym)
        invw = np.where(np.abs(w) > zero_mode_cutoff, 1.0 / w, 0.0)
        sol = V @ (invw[:, None] * (V.T @ rhs))
    P1s = np.empty((npert, C.shape[0], C.shape[0]), dtype=complex)
    for ip in range(npert):
        X = (sol[:dim, ip] + 1j * sol[dim:, ip]).reshape(nvir, nocc)
        P1 = Cv @ X @ Co.conj().T + Co @ X.conj().T @ Cv.conj().T + P_Ys[ip]
        P1s[ip] = 0.5 * (P1 + P1.conj().T)
    return P1s


def ghf_cphf_response(mf, h1, s1):
    """Static GHF orbital response to one perturbation (h1, s1); returns P1."""
    return ghf_cphf_responses(mf, h1, s1)[0]


def ghf_hyperfine_cphf_responses(mol, mf, atom_idx=0, components=(0, 1, 2)):
    """CPHF density responses to GHF-X2C picture-changed hyperfine operators.

    Returns (ops_full, P1s), where ops_full has shape (3, 2N, 2N) in the
    contracted spin-orbital basis and P1s has shape (len(components), 2N, 2N).
    """
    from .hyperfine import build_hyperfine_spin_orbital
    ops_full = build_hyperfine_spin_orbital(mol, mf, atom_idx=atom_idx)["full_pc"]
    h1s = np.asarray([ops_full[u] for u in components])
    s0 = np.zeros_like(h1s)
    P1s = ghf_cphf_responses(mf, h1s, s0)
    return ops_full, P1s


def ghf_x2c_geometry_cphf_responses(mol, mf, P0=None, atom_ids=None,
                                    zero_mode_cutoff=None, hessian=None):
    """CPHF density responses to all Cartesian nuclear displacements.

    Returns P1s of shape (len(atom_ids), 3, 2N, 2N) using analytic spin-orbital
    X2C hcore derivatives plus analytic veff/overlap derivatives. Optional
    `zero_mode_cutoff` invokes the symmetric pseudoinverse of the real-linear
    orbital Hessian for linear/symmetric references.
    """
    from .x2c_grad import ghf_x2c_fock_derivatives
    if atom_ids is None:
        atom_ids = list(range(mol.natm))
    else:
        atom_ids = list(atom_ids)
    if P0 is None:
        P0 = mf.make_rdm1()
    h1, s1 = ghf_x2c_fock_derivatives(mol, mf, P0=P0, atom_ids=atom_ids)
    n = len(atom_ids)
    nso = h1.shape[-1]
    P1s = ghf_cphf_responses(
        mf, h1.reshape(n * 3, nso, nso), s1.reshape(n * 3, nso, nso),
        zero_mode_cutoff=zero_mode_cutoff, hessian=hessian)
    return P1s.reshape(n, 3, nso, nso)
