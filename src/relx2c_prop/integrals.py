"""Spatial integral kernels for EFG and magnetic hyperfine operators.

All formulas are Cartesian and work on either a contracted `mol` or an
uncontracted X2C `xmol` (as returned by `mf.with_x2c.get_xmol(mol)`).
"""

import warnings

import numpy as np

def fifth_order_ss_available():
    """Return True when the loaded/extended libcint exposes both fifth-order integrals."""
    try:
        from ._native import load_fifth_order_libcint
        lib = load_fifth_order_libcint()
        from pyscf.gto import moleintor
        lcg = moleintor.libcgto
        return all(hasattr(lcg, base + suffix)
                   for base in ("int1e_ipipipiprinvip", "int1e_ipipiprinvipip")
                   for suffix in ("_sph", "_optimizer")) or (
            lib is not None and all(hasattr(lib, base + suffix)
                                    for base in ("int1e_ipipipiprinvip", "int1e_ipipiprinvipip")
                                    for suffix in ("_sph", "_optimizer")))
    except (ImportError, OSError, AttributeError):
        return False


def max_basis_exponent(mol):
    """Largest primitive Gaussian exponent in the basis (a steepness indicator)."""
    if getattr(mol, "nbas", 0) == 0:
        return 0.0
    return max(float(np.max(mol.bas_exp(i))) for i in range(mol.nbas))


LEVI_CIVITA = np.zeros((3, 3, 3))
for (a, b, c), sgn in [((0, 1, 2), 1.0), ((1, 2, 0), 1.0), ((2, 0, 1), 1.0),
                       ((0, 2, 1), -1.0), ((2, 1, 0), -1.0), ((1, 0, 2), -1.0)]:
    LEVI_CIVITA[a, b, c] = sgn


def second_origin_derivative(mol, atom_idx, intor, h=1e-4):
    """Numerical second derivative d^2/dR_a dR_b of `intor` w.r.t. rinv origin."""
    origin = mol.atom_coord(atom_idx, unit="Bohr").copy()
    base = mol.copy()
    base.set_rinv_origin(origin)
    v0 = base.intor(intor)
    out = np.zeros((3, 3) + v0.shape, dtype=v0.dtype)
    for a in range(3):
        rp = origin.copy(); rm = origin.copy()
        rp[a] += h; rm[a] -= h
        mp = mol.copy(); mp.set_rinv_origin(rp)
        mm = mol.copy(); mm.set_rinv_origin(rm)
        vp = mp.intor(intor); vm = mm.intor(intor)
        out[a, a] = (vp - 2.0 * v0 + vm) / (h * h)
    for a in range(3):
        for b in range(a + 1, 3):
            corners = []
            for sa, sb in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                r = origin.copy(); r[a] += sa * h; r[b] += sb * h
                m = mol.copy(); m.set_rinv_origin(r)
                corners.append(m.intor(intor))
            mixed = (corners[0] - corners[1] - corners[2] + corners[3]) / (4.0 * h * h)
            out[a, b] = mixed; out[b, a] = mixed
    return out


def vzz_component(tensor):
    """Traced Vzz component (2 T_zz - T_xx - T_yy)/3 of a 3x3 tensor."""
    tensor = np.asarray(tensor)
    return (2.0 * tensor[2, 2] - tensor[0, 0] - tensor[1, 1]) / 3.0


def nuclear_efg_zz(mol, atom_idx):
    """Point-nuclear contribution to EFG Vzz at atom_idx (a.u.)."""
    R = mol.atom_coord(atom_idx, unit="Bohr")
    charges = mol.atom_charges()
    val = 0.0
    for j in range(mol.natm):
        if j == atom_idx:
            continue
        d = R - mol.atom_coord(j, unit="Bohr")
        r = np.linalg.norm(d)
        val += charges[j] * (3.0 * d[2] * d[2] - r * r) / r**5
    return float(val)


def analytic_rinv_d2(mol, atom_idx):
    """Analytic d^2/dR_a dR_b <mu|1/r_K|nu> using libcint rinv integrals.

    W_ab = (ipip_ab + ipip_ab^T) + (iprinvip_ab + iprinvip_ab^T), symmetrized;
    matches the analytic derivative expression and the symmetric part of
    hyperfine D.
    """
    m = mol.copy()
    m.set_rinv_origin(mol.atom_coord(atom_idx, unit="Bohr"))
    nao = m.nao
    ipip = m.intor("int1e_ipiprinv", comp=9).reshape(3, 3, nao, nao)
    mix = m.intor("int1e_iprinvip", comp=9).reshape(3, 3, nao, nao)
    out = ipip + ipip.transpose(0, 1, 3, 2) + mix + mix.transpose(0, 1, 3, 2)
    return 0.5 * (out + out.transpose(0, 1, 3, 2))


def hyperfine_raw_blocks(mol, atom_idx):
    """Raw magnetic hyperfine blocks (Feng et al. Eq. 10) at nucleus atom_idx.

    Returns
    -------
    D : ndarray (3, 3, nao, nao)
        D[v, u]_{mu,nu} = <mu|G_v d_u nu>, G = (r_e - R_K)/|r_e - R_K|^3.
        Analytic form: int1e_iprinvip[v,u] + int1e_ipiprinv[v,u]^T.
    C : ndarray (3, 3, nao, nao)
        C[v, u] = D[v, u] - delta_{uv} trace_a D[a, a].
    M : ndarray (3, nao, nao)
        M[u] = eps_{uab} D[a, b] (spin-free PSO tensor).
    """
    m = mol.copy()
    m.set_rinv_origin(mol.atom_coord(atom_idx, unit="Bohr"))
    nao = m.nao
    mix = m.intor("int1e_iprinvip", comp=9).reshape(3, 3, nao, nao)
    ipip = m.intor("int1e_ipiprinv", comp=9).reshape(3, 3, nao, nao)
    D = mix + ipip.transpose(0, 1, 3, 2)
    trD = D[0, 0] + D[1, 1] + D[2, 2]
    C = np.empty((3, 3, nao, nao))
    for v in range(3):
        for u in range(3):
            C[v, u] = D[v, u] - (trD if v == u else 0.0)
    M = np.einsum("uab,abpq->upq", LEVI_CIVITA, D)
    return D, C, M


def analytic_ll_derivatives(xmol, atom_idx):
    """Analytic nuclear derivatives of the raw EFG LL block W_LL(R).

    Returns dW[ia, c, a, b, mu, nu] = d/dR_{ia,c} d^2/dR_a dR_b <mu|1/r|nu>.
    Uses third-order libcint integrals int1e_ipipiprinv / int1e_ipiprinvip and
    translation invariance for the origin atom.
    """
    origin = xmol.atom_coord(atom_idx, unit="Bohr")
    m = xmol.copy()
    m.set_rinv_origin(origin)
    nao = m.nao
    taaa = m.intor("int1e_ipipiprinv", comp=27).reshape(3, 3, 3, nao, nao)
    taab = m.intor("int1e_ipiprinvip", comp=27).reshape(3, 3, 3, nao, nao)
    aoslices = m.aoslice_by_atom()
    natm = m.natm
    bc = np.zeros((natm, 3, 3, 3, nao, nao))
    for ia in range(natm):
        _, _, p0, p1 = aoslices[ia]
        mask = np.zeros(nao, dtype=bool)
        mask[p0:p1] = True
        mask_mu = mask[:, None]; mask_nu = mask[None, :]
        for c in range(3):
            for a in range(3):
                for b in range(3):
                    A = taaa[c, a, b]
                    B_abc = taab[a, b, c]
                    B_cab = taab[c, a, b]
                    B_cba = taab[c, b, a]
                    contrib_mu = A + B_abc.T + B_cab + B_cba
                    contrib_nu = B_abc + A.T + B_cba.T + B_cab.T
                    bc[ia, c, a, b] = -(contrib_mu * mask_mu + contrib_nu * mask_nu)
    d = bc.copy()
    d[atom_idx] = -np.sum(np.delete(bc, atom_idx, axis=0), axis=0)
    return d


def analytic_ss_w(mol, atom_idx):
    """Analytic 3x3 SS EFG kernel W_ab = d^2/dR_a dR_b <grad mu|1/r|grad nu>.

    Uses the integration-by-parts identity
    W_ab = sum_c [ <d_a d_b d_c mu|1/r|d_c nu> + <d_c mu|1/r|d_a d_b d_c nu>
                   + <d_a d_c mu|1/r|d_b d_c nu> + <d_b d_c mu|1/r|d_a d_c nu> ]
    evaluated with int1e_ipipiprinvip and int1e_ipiprinvipip (no origin FD).
    """
    origin = mol.atom_coord(atom_idx, unit="Bohr")
    m = mol.copy()
    m.set_rinv_origin(origin)
    n = m.nao
    T31 = m.intor("int1e_ipipiprinvip", comp=81).reshape(3, 3, 3, 3, n, n)
    T22 = m.intor("int1e_ipiprinvipip", comp=81).reshape(3, 3, 3, 3, n, n)
    W = np.zeros((3, 3, n, n))
    for a in range(3):
        for b in range(3):
            S = np.zeros((n, n))
            for c in range(3):
                A = T31[a, b, c, c]
                S += A + A.T + T22[a, c, b, c] + T22[b, c, a, c]
            W[a, b] = S
    return 0.5 * (W + W.transpose(0, 1, 3, 2))


def _ss_basis_deriv_tensor(mol, origin, k):
    """Analytic d(int1e_prinvp)/dR_{C,k} at fixed origin for all atoms C."""
    m = mol.copy()
    m.set_rinv_origin(origin)
    n = m.nao
    T1 = m.intor("int1e_ipiprinvip", comp=27).reshape(3, 3, 3, n, n)
    aos = m.aoslice_by_atom()
    natm = m.natm
    out = np.zeros((natm, n, n))
    for C in range(natm):
        mask = np.zeros(n, dtype=bool)
        mask[aos[C, 2]:aos[C, 3]] = True
        S = np.zeros((n, n))
        for a in range(3):
            A = T1[k, a, a]
            S += -(A * mask[:, None] + A.T * mask[None, :])
        out[C] = S
    return out


def _analytic_ss_vzz_derivative_fifth_order(mol, atom_idx):
    """Fully analytic SS Vzz nuclear derivative using fifth-order rinv integrals.

    Requires libcint symbols int1e_ipipipiprinvip (4+1 gradients) and
    int1e_ipipiprinvipip (3+2 gradients) with comp=3^5=243.  Differentiating
    the integration-by-parts expression of W_ab(SS) with respect to a basis
    center adds one gradient to the bra/ket function of T31/T22, giving the
    fifth-order contractions below.  Translation invariance supplies the
    origin-atom derivative.
    """
    origin = mol.atom_coord(atom_idx, unit="Bohr")
    m = mol.copy()
    m.set_rinv_origin(origin)
    n = m.nao
    natm = m.natm
    T31 = m.intor("int1e_ipipiprinvip", comp=81).reshape(3, 3, 3, 3, n, n)
    T22 = m.intor("int1e_ipiprinvipip", comp=81).reshape(3, 3, 3, 3, n, n)
    Q41 = m.intor("int1e_ipipipiprinvip", comp=243).reshape(3, 3, 3, 3, 3, n, n)
    Q32 = m.intor("int1e_ipipiprinvipip", comp=243).reshape(3, 3, 3, 3, 3, n, n)

    W = np.zeros((3, 3, n, n))
    for a in range(3):
        for b in range(3):
            S = np.zeros((n, n))
            for c in range(3):
                A = T31[a, b, c, c]
                S += A + A.T + T22[a, c, b, c] + T22[b, c, a, c]
            W[a, b] = S
    W = 0.5 * (W + W.transpose(0, 1, 3, 2))
    W_vzz = vzz_component(W)

    aos = m.aoslice_by_atom()
    dw = np.zeros((natm, 3, n, n))
    for C in range(natm):
        mask = np.zeros(n, dtype=bool)
        mask[aos[C, 2]:aos[C, 3]] = True
        mm = mask[:, None]
        mn = mask[None, :]
        for k in range(3):
            dWraw = np.zeros((3, 3, n, n))
            for a in range(3):
                for b in range(3):
                    for c in range(3):
                        # A = T31[a,b,c,c]; bra derivative -> Q41, ket -> Q32
                        Db1 = Q41[a, b, c, k, c]
                        Dk1 = Q32[a, b, c, c, k]
                        dM1 = -(Db1 * mm + Dk1 * mn)
                        dM1T = -(Dk1.T * mm + Db1.T * mn)
                        # B = T22[a,c,b,c]
                        Db2 = Q32[a, c, k, b, c]
                        Dk2 = Q32[b, c, k, a, c].T
                        dM2 = -(Db2 * mm + Dk2 * mn)
                        # C = T22[b,c,a,c]
                        Db3 = Q32[b, c, k, a, c]
                        Dk3 = Q32[a, c, k, b, c].T
                        dM3 = -(Db3 * mm + Dk3 * mn)
                        dWraw[a, b] += dM1 + dM1T + dM2 + dM3
            dW = 0.5 * (dWraw + dWraw.transpose(0, 1, 3, 2))
            dw[C, k] = vzz_component(dW)
    total = dw.copy()
    total[atom_idx] = -np.sum(np.delete(dw, atom_idx, axis=0), axis=0)
    return total, W_vzz


def _analytic_ss_vzz_derivative_origin_fd(mol, atom_idx, h_origin=1e-4):
    """Semi-analytic path: analytic basis-center derivative + origin central FD."""
    origin = mol.atom_coord(atom_idx, unit="Bohr").copy()
    n = mol.nao
    W_vzz = vzz_component(analytic_ss_w(mol, atom_idx))
    dw = np.zeros((mol.natm, 3, n, n))
    for k in range(3):
        B0 = _ss_basis_deriv_tensor(mol, origin, k)
        second = np.zeros((mol.natm, n, n))
        for a in range(3):
            op = origin.copy(); om = origin.copy()
            op[a] += h_origin; om[a] -= h_origin
            Bp = _ss_basis_deriv_tensor(mol, op, k)
            Bm = _ss_basis_deriv_tensor(mol, om, k)
            second += (2.0 / 3.0 if a == 2 else -1.0 / 3.0) * (Bp - 2.0 * B0 + Bm) / (h_origin * h_origin)
        dw[:, k] = second
    total = dw.copy()
    total[atom_idx] = -np.sum(np.delete(dw, atom_idx, axis=0), axis=0)
    return total, W_vzz


def analytic_ss_vzz_derivative(mol, atom_idx, h_origin=1e-4, method="auto",
                               conditioning_tol=0.05, steep_exponent=1.0e6,
                               allow_origin_fd=None):
    """Derivative of Vzz(SS) w.r.t. atom coordinates.

    method="auto" uses the fully analytic fifth-order contraction when the
    loaded libcint exposes int1e_ipipipiprinvip / int1e_ipipiprinvipip.  If
    those symbols are absent, or the fifth-order tensor is ill-conditioned
    relative to the origin-FD reference, auto falls back to the semi-analytic
    origin-central-difference path only for non-steep bases (largest primitive
    exponent below ``steep_exponent``).  For steep bases (for example Au
    x2c-SV(P)all with exponents ~1.5e7) auto refuses the double-precision
    origin-FD fallback and raises RuntimeError unless ``allow_origin_fd=True``
    is passed or ``method="origin_fd"`` is requested explicitly.  This avoids
    silently using a double-precision fallback when high-order cancellation is
    expected.

    method="analytic" requires the fifth-order symbols and skips the check;
    method="origin_fd" or "semianalytic" forces the origin-central-difference
    path.  Semi-analytic path: basis-center derivatives are analytic
    (int1e_ipiprinvip); the second origin derivative of these analytic
    derivatives is evaluated by central differences in the origin coordinate
    only (no geometry/X2C/SCF FD).  Translation invariance fixes the
    origin-atom derivative.
    """
    if method not in ("auto", "analytic", "origin_fd", "semianalytic"):
        raise ValueError("method must be 'auto', 'analytic' or 'origin_fd'")
    steep = max_basis_exponent(mol) >= steep_exponent
    if method == "analytic":
        if not fifth_order_ss_available():
            raise RuntimeError(
                "fifth-order rinv integrals are not available in the "
                "loaded libcint library")
        return _analytic_ss_vzz_derivative_fifth_order(mol, atom_idx)
    if method == "auto":
        def _unavailable_fallback():
            if steep and allow_origin_fd is not True:
                raise RuntimeError(
                    "fifth-order rinv integrals are unavailable for a steep "
                    "basis (max exponent %.2e); refusing double-precision "
                    "origin-FD fallback. Pass method='origin_fd' or "
                    "allow_origin_fd=True explicitly to override."
                    % max_basis_exponent(mol))
            if allow_origin_fd is False:
                raise RuntimeError(
                    "fifth-order rinv integrals are unavailable and "
                    "allow_origin_fd=False")
            warnings.warn(
                "fifth-order rinv integrals are unavailable; using "
                "origin-only central differences for the SS derivative",
                RuntimeWarning, stacklevel=2)
            return _analytic_ss_vzz_derivative_origin_fd(
                mol, atom_idx, h_origin=h_origin)

        if not fifth_order_ss_available():
            return _unavailable_fallback()
        try:
            d_an, W_an = _analytic_ss_vzz_derivative_fifth_order(mol, atom_idx)
        except (AttributeError, OSError, KeyError):
            return _unavailable_fallback()
        d_fd, _ = _analytic_ss_vzz_derivative_origin_fd(
            mol, atom_idx, h_origin=h_origin)
        scale = max(float(np.max(np.abs(d_an))), 1e-30)
        rel = float(np.max(np.abs(d_an - d_fd))) / scale
        if rel <= conditioning_tol:
            return d_an, W_an
        msg = (
            "fifth-order SS derivative is ill-conditioned relative to the "
            f"origin-FD reference (rel={rel:.3e})")
        if steep and allow_origin_fd is not True:
            raise RuntimeError(msg + "; refusing double-precision origin-FD "
                               "fallback for steep basis")
        if allow_origin_fd is False:
            raise RuntimeError(msg + "; allow_origin_fd=False")
        warnings.warn(msg + "; falling back to origin_fd",
                      RuntimeWarning, stacklevel=2)
        return d_fd, W_an
    return _analytic_ss_vzz_derivative_origin_fd(
        mol, atom_idx, h_origin=h_origin)
