"""Magnetic hyperfine operator construction (Feng et al. Eq. 7-10) and Kramers tensors.

Conventions
-----------
- Spatial blocks from `integrals.hyperfine_raw_blocks`:
  D[v,u]_{mu,nu} = <mu|G_v d_u nu>, G = r_K/r_K^3;
  C[v,u] = D[v,u] - delta_{uv} tr D; M_u = eps_{uab} D[a,b].
- Odd (UL) operator for nuclear moment component u:
  h^{UL,u} = -i f M_u * I_spin + f sum_v C[v,u] * sigma_v,  f = 1/(2c^2).
- Scalar path: exchange-like spatial blocks transformed with PySCF X2C.
- Spin-orbital (GHF-X2C) path: spin-major alpha/beta basis, sigma lifted by np.kron.
- 4c DHF / j-adapted spinor path: transform spin-orbital matrices with the
  angular unitary T built from `pyscf.symm.sph.sph2spinor_coeff`.
"""

from dataclasses import dataclass
import numpy as np
import scipy.linalg
from pyscf.symm import sph

from .constants import F_PREF, I2, PAULI, UT
from .integrals import hyperfine_raw_blocks
from .picture_change import x2c_picture_change_odd


@dataclass
class SpinOrbitalOps:
    pso_so: np.ndarray   # (3, 2n, 2n)
    spin_so: np.ndarray  # (3, 3, 2n, 2n)
    full_so: np.ndarray  # (3, 2n, 2n)


def spin_orbital_ops(D, C, M):
    """Lift spatial hyperfine blocks to spin-major spin-orbital basis (2n x 2n)."""
    n = D.shape[-1]
    pso = np.stack([np.kron(I2, (-1j * F_PREF) * M[u]) for u in range(3)])
    spin = np.stack([np.kron(PAULI[v], F_PREF * C[v, u])
                     for u in range(3) for v in range(3)]).reshape(3, 3, 2 * n, 2 * n)
    full = pso + spin.sum(axis=1)
    return SpinOrbitalOps(pso, spin, full)


def _to_target(W, contr):
    if contr is None:
        return W
    return np.einsum("pi,...pq,qj->...ij", contr, W, contr)


def build_hyperfine_operators(mol, mf, atom_idx=0):
    """Build scalar spatial (UHF/RHF) X2C picture-changed hyperfine blocks.

    Returns a dict with raw and contracted matrices:
      pso_pc[u], spin_pc[u,v]  (mol basis)
      pso_raw[u], spin_raw[u,v] (mol basis, contraction only)
    and the X2C-basis raw ingredients.
    """
    xmol, contr = mf.with_x2c.get_xmol(mol)
    D, C, M = hyperfine_raw_blocks(xmol, atom_idx)
    nx = xmol.nao
    pso_x = np.stack([(-1j * F_PREF) * M[u] for u in range(3)])
    spin_x = np.stack([F_PREF * C[v, u] for u in range(3) for v in range(3)])
    pso_pc = x2c_picture_change_odd(mf, pso_x)
    spin_pc = x2c_picture_change_odd(mf, spin_x).reshape(3, 3, mol.nao, mol.nao)
    return {
        "xmol": xmol, "contr": contr, "D": D, "C": C, "M": M,
        "pso_pc": pso_pc, "spin_pc": spin_pc,
        "pso_raw": _to_target(pso_x, contr),
        "spin_raw": _to_target(spin_x.reshape(3, 3, nx, nx), contr),
    }


def build_hyperfine_spin_orbital(mol, mf, atom_idx=0):
    """Build GHF-X2C picture-changed hyperfine operators in the spin-orbital basis.

    `mf` must be a GHF-X2C object (SpinOrbitalX2CHelper).
    Returns dict with pso_pc (3,n,n), spin_pc (3,3,n,n), full_pc (3,n,n),
    plus raw symmetric nonrelativistic-limit blocks.
    """
    xmol, contr = mf.with_x2c.get_xmol(mol)
    D, C, M = hyperfine_raw_blocks(xmol, atom_idx)
    ops = spin_orbital_ops(D, C, M)
    nx2 = 2 * xmol.nao
    n2 = 2 * mol.nao
    pso_pc = x2c_picture_change_odd(mf, ops.pso_so)
    spin_pc = x2c_picture_change_odd(
        mf, ops.spin_so.reshape(9, nx2, nx2)
    ).reshape(3, 3, n2, n2)
    full_pc = np.stack([pso_pc[u] + spin_pc[u].sum(axis=0) for u in range(3)])
    c2 = scipy.linalg.block_diag(contr, contr) if contr is not None else None
    raw_pso_sym = _to_target(ops.pso_so + np.swapaxes(ops.pso_so.conj(), -1, -2), c2)
    raw_spin_sym = _to_target(ops.spin_so + np.swapaxes(ops.spin_so.conj(), -1, -2), c2)
    return {
        "xmol": xmol, "contr": contr, "D": D, "C": C, "M": M,
        "ops": ops, "pso_pc": pso_pc, "spin_pc": spin_pc, "full_pc": full_pc,
        "raw_pso_sym": raw_pso_sym, "raw_spin_sym": raw_spin_sym,
    }


def spinor_ops_from_mol(D, C, M, T):
    """Return hyperfine spin-orbitals blocks in the j-adapted spinor basis."""
    ops = spin_orbital_ops(D, C, M)
    to_sp = lambda W: T.conj().T @ W @ T
    pso_sp = np.stack([to_sp(ops.pso_so[u]) for u in range(3)])
    spin_sp = np.empty_like(ops.spin_so)
    for u in range(3):
        for v in range(3):
            spin_sp[u, v] = to_sp(ops.spin_so[u, v])
    return pso_sp, spin_sp, pso_sp + spin_sp.sum(axis=1)


def offdiag_to_4c(h_ul):
    """Embed 2c-odd UL blocks h_ul (..., n, n) into Hermitian 4c matrices."""
    h_ul = np.asarray(h_ul)
    n = h_ul.shape[-1]
    out = np.zeros(h_ul.shape[:-2] + (2 * n, 2 * n), dtype=complex)
    out[..., :n, n:] = h_ul
    out[..., n:, :n] = np.swapaxes(h_ul.conj(), -1, -2)
    return out


def time_reversal_4c_matrices(mol, T=None):
    """Time-reversal matrices in spin-orbital and j-adapted 2-spinor bases.

    Returns (T, U_sp, U_4c), where T maps spin-orbital -> spinor coefficients,
    U_sp = T^dag U_g T^* and U_4c = block_diag(U_sp, U_sp).
    """
    n = mol.nao
    if T is None:
        ca, cb = sph.sph2spinor_coeff(mol)
        T = np.vstack([ca, cb])
    Ug = np.kron(UT, np.eye(n))
    Usp = T.conj().T @ Ug @ T.conj()
    U4 = scipy.linalg.block_diag(Usp, Usp)
    return T, Usp, U4


def build_hyperfine_4c_spinor(mol, atom_idx=0):
    """Build 4c hyperfine operators (full, PSO, spin) in the j-adapted spinor basis."""
    D, C, M = hyperfine_raw_blocks(mol, atom_idx)
    T, Usp, U4 = time_reversal_4c_matrices(mol)
    pso_sp, spin_sp, full_sp = spinor_ops_from_mol(D, C, M, T)
    return {
        "T": T, "U_sp": Usp, "U_4c": U4,
        "pso_sp": pso_sp, "spin_sp": spin_sp, "full_sp": full_sp,
        "O4_full": offdiag_to_4c(full_sp),
        "O4_pso": offdiag_to_4c(pso_sp),
        "O4_spin": offdiag_to_4c(spin_sp.sum(axis=1)),
    }


def adjugate(A):
    """Adjugate matrix via cofactors (intended for small matrices, e.g. N=9)."""
    A = np.asarray(A)
    n = A.shape[0]
    adj = np.zeros_like(A)
    for i in range(n):
        for j in range(n):
            minor = np.delete(np.delete(A, i, axis=0), j, axis=1)
            adj[j, i] = ((-1) ** (i + j)) * np.linalg.det(minor)
    return adj


def kramers_hamiltonians(ops, C0, C1, S, adj=None):
    """Many-electron matrix elements of one-body operators between |Phi> and |T Phi>.

    Parameters
    ----------
    ops : ndarray (3, n, n)
        One-body operator matrices for x,y,z nuclear moment components.
    C0, C1 : ndarray (n, nocc)
        Occupied orbital coefficient matrices of |Phi> and |T Phi>.
    S : ndarray (n, n)
        One-particle overlap metric.
    adj : ndarray (nocc, nocc), optional
        Adjugate of A = C0^dag S C1 (computed if None). The determinants are
        orthogonal for odd electron number (det A = 0).

    Returns
    -------
    H : ndarray (3, 2, 2)
    diag : list of dict
    info : dict
    """
    A = C0.conj().T @ S @ C1
    if adj is None:
        adj = adjugate(A)
    ops = np.asarray(ops)
    H_list = []
    diag = []
    for u in range(3):
        O = ops[u]
        B = C0.conj().T @ O @ C1
        E0 = np.einsum("ij,ji->", C0.conj().T @ O, C0)
        E1 = np.einsum("ij,ji->", C1.conj().T @ O, C1)
        M = np.einsum("ij,ji->", adj, B)
        H_list.append(np.array([[E0, M], [np.conj(M), E1]], dtype=complex))
        diag.append({"E0": float(np.real(E0)), "E1": float(np.real(E1)),
                     "M_re": float(np.real(M)), "M_im": float(np.imag(M))})
    info = {"det_abs": float(abs(np.linalg.det(A))),
            "sv_min": float(np.linalg.svd(A, compute_uv=False)[-1]),
            "adj_check": float(np.max(np.abs(adj @ A)))}
    return np.asarray(H_list), diag, info


def kramers_doublet_tensor(ops, C0, C1, S, adj=None):
    """Kramers-doublet hyperfine tensor A_uv (Feng et al. Eq. 14).

    Returns dict with A (3,3), H (3,2,2), diag, info.
    A_uv = 2 sum_{i,j} <i|O^u|j><j|O^v|i> = 2 Tr(H^u H^v).
    """
    H, diag, info = kramers_hamiltonians(ops, C0, C1, S, adj=adj)
    A = np.zeros((3, 3), dtype=complex)
    for u in range(3):
        for v in range(3):
            A[u, v] = 2.0 * np.einsum("ij,ji->", H[u], H[v])
    return {"A": np.real(A), "H": H, "diag": diag, "info": info}
