"""High-precision Cartesian/spherical Gaussian 1/r integrals and derivatives.

Implements unnormalized Cartesian Gaussian monomial integrals with the 1/|r-C|
kernel using Hermite-Gaussian moments and mpmath arbitrary precision arithmetic.
Used to evaluate fifth-order derivative rinv integrals on extreme steep basis
sets where double-precision libcint suffers catastrophic cancellation.
"""
from collections import defaultdict
from math import comb, factorial
import numpy as np
import mpmath as mp
from pyscf.gto.mole import cart2sph, gto_norm

mp.mp.dps = 60


def _mp(x):
    if isinstance(x, mp.mpf):
        return x
    return mp.mpf(float(x))


def cart_monomials(l):
    """Cartesian monomial exponents in libcint/PySCF order for angular momentum l."""
    out = []
    for px in range(l, -1, -1):
        for py in range(l - px, -1, -1):
            pz = l - px - py
            out.append((px, py, pz))
    return out


def spherical_shell_poly(mol, shell_idx):
    """Return list of polys (one per spherical component) in unnormalized monomial basis.

    Each poly is dict {(px,py,pz): mpf} multiplying
    x^px y^py z^pz exp(-alpha |r-A|^2), with PySCF/libcint radial normalization
    and cart2sph(l, normalized='sp') coefficients.
    """
    l = int(mol.bas_angular(shell_idx))
    nprim = int(mol.bas_nprim(shell_idx))
    nctr = int(mol.bas_nctr(shell_idx))
    if nprim != 1 or nctr != 1:
        raise NotImplementedError("only uncontracted single-primitive shells supported")
    alpha = _mp(mol.bas_exp(shell_idx)[0])
    C = cart2sph(l, normalized='sp')
    mons = cart_monomials(l)
    assert len(mons) == len(C)
    if C.shape[1] != 2 * l + 1:
        raise RuntimeError(f"unexpected cart2sph shape {C.shape}")
    # Determine common radial/angular normalization of the PySCF Cartesian
    # basis so that spherical AOs are orthonormal under the L2 metric with
    # exponent 2*alpha.  Build overlap of column 0 of C in unnormalized
    # monomials and normalize.
    a2 = 2 * alpha
    def mono_overlap(m1, m2):
        val = mp.mpf(1)
        for i in range(3):
            n = m1[i] + m2[i]
            if n % 2:
                return mp.mpf(0)
            val *= mp.gamma(mp.mpf(n + 1) / 2) / (a2 ** (mp.mpf(n + 1) / 2))
        return val
    col0 = [mp.mpf(C[row, 0]) for row in range(len(mons))]
    norm2 = mp.mpf(0)
    for i, m1 in enumerate(mons):
        if col0[i] == 0:
            continue
        for j, m2 in enumerate(mons):
            if col0[j] != 0:
                norm2 += col0[i] * col0[j] * mono_overlap(m1, m2)
    ncart = 1 / mp.sqrt(norm2)
    polys = []
    for m in range(2 * l + 1):
        poly = {}
        for row, mon in enumerate(mons):
            c = C[row, m]
            if c != 0.0:
                poly[mon] = mp.mpf(c) * ncart
        polys.append(poly)
    return polys


def apply_derivative(poly, alpha, axis):
    """Differentiate polynomial Gaussian wrt electron coordinate axis (0,1,2)."""
    out = defaultdict(mp.mpf)
    for mon, c in poly.items():
        p = mon[axis]
        if p > 0:
            m1 = list(mon); m1[axis] = p - 1
            out[tuple(m1)] += c * p
        m2 = list(mon); m2[axis] = p + 1
        out[tuple(m2)] += c * (-2 * alpha)
    return {k: v for k, v in out.items() if v != 0}


def apply_multi_derivative(poly, alpha, counts):
    cur = poly
    for axis, n in enumerate(counts):
        for _ in range(n):
            cur = apply_derivative(cur, alpha, axis)
    return cur


class ShellPairHP:
    """High-precision 1/r integrals for one primitive Cartesian shell pair."""
    def __init__(self, A, alpha, B, beta, C):
        self.A = tuple(_mp(x) for x in A)
        self.B = tuple(_mp(x) for x in B)
        self.C = tuple(_mp(x) for x in C)
        self.alpha = _mp(alpha); self.beta = _mp(beta)
        self.p = self.alpha + self.beta
        self.mu = self.alpha * self.beta / self.p
        self.P = tuple((self.alpha * A[i] + self.beta * B[i]) / self.p
                       for i in range(3))
        self.R = tuple(self.P[i] - self.C[i] for i in range(3))
        self.R2 = sum(x * x for x in self.R)
        self.T = self.p * self.R2
        dAB2 = sum((self.A[i] - self.B[i]) ** 2 for i in range(3))
        self.expmu = mp.e ** (-self.mu * dAB2)
        self._D = {}
        self._D_limits = None
        self._H = {}
        self._Hermax = -1
        self._Momcache = {}

    # ---- radial Boys-type integrals ----
    def _f_derivs(self, N):
        """F0 derivatives f_n = d^n F0/dT^n at self.T, n=0..N."""
        T = self.T
        if T == 0:
            I = [mp.mpf(1) / (2 * n + 1) for n in range(N + 1)]
        elif T < mp.mpf('1e-4'):
            I = []
            for n in range(N + 1):
                # series sum_m (-T)^m / (m! (2n+2m+1))
                s = mp.mpf(0); term_pow = mp.mpf(1); mfact = 1
                for m in range(30):
                    s += term_pow / (factorial(m) * (2 * n + 2 * m + 1))
                    term_pow *= -T
                I.append(s)
        else:
            I0 = mp.sqrt(mp.pi) / (2 * mp.sqrt(T)) * mp.erf(mp.sqrt(T))
            I = [I0]
            emT = mp.e ** (-T)
            for n in range(1, N + 1):
                I.append(((2 * n - 1) * I[-1] - emT) / (2 * T))
        return [(-1) ** n * I[n] for n in range(N + 1)]

    def _build_D(self, limits):
        limits = tuple(int(x) for x in limits)
        if self._D_limits is not None and all(a <= b for a, b in zip(limits, self._D_limits)):
            return
        self._D_limits = limits
        lx, ly, lz = limits
        N = lx + ly + lz
        fn = self._f_derivs(N)
        # q(delta) = 2p R.delta + p delta^2
        q = {
            (1, 0, 0): 2 * self.p * self.R[0],
            (0, 1, 0): 2 * self.p * self.R[1],
            (0, 0, 1): 2 * self.p * self.R[2],
            (2, 0, 0): self.p,
            (0, 2, 0): self.p,
            (0, 0, 2): self.p,
        }
        # polynomial powers of q truncated to per-axis limits
        pow_dict = {(0, 0, 0): mp.mpf(1)}
        coef = defaultdict(mp.mpf)
        pref = 2 * mp.pi / self.p
        coef[(0, 0, 0)] += fn[0]
        for n in range(1, N + 1):
            nxt = defaultdict(mp.mpf)
            for (a, b, c), v in pow_dict.items():
                for (da, db, dc), w in q.items():
                    na, nb, nc = a + da, b + db, c + dc
                    if na <= lx and nb <= ly and nc <= lz:
                        nxt[(na, nb, nc)] += v * w
            pow_dict = nxt
            fac = fn[n] / factorial(n)
            for key, v in pow_dict.items():
                coef[key] += fac * v
            if not pow_dict:
                break
        D = {}
        for (a, b, c), v in coef.items():
            D[(a, b, c)] = v * pref * factorial(a) * factorial(b) * factorial(c)
        self._D = D
        self._D_limits = limits

    def _build_H(self, maxdeg):
        if maxdeg <= self._Hermax:
            return
        p = self.p
        P = [[mp.mpf(1)]]
        for t in range(maxdeg):
            # P_{t+1} = 2p u P_t - P_t'
            cur = P[-1]
            nxt = [mp.mpf(0)] * (len(cur) + 1)
            for j, c in enumerate(cur):
                nxt[j + 1] += 2 * p * c
                if j > 0:
                    nxt[j - 1] -= j * c
            P.append(nxt)
        H = {}
        for a in range(maxdeg + 1):
            rem = [mp.mpf(0)] * (a + 1)
            rem[a] = mp.mpf(1)
            h = {}
            for t in range(a, -1, -1):
                lead = P[t][t]
                c = rem[t] / lead
                if c != 0:
                    h[t] = c
                    for j, pj in enumerate(P[t]):
                        rem[j] -= c * pj
            H[a] = h
        self._H = H
        self._Hermax = maxdeg

    def _one_axis_coeffs(self, axis, p, q):
        A = self.A[axis]; B = self.B[axis]; P = self.P[axis]
        d = P - A  # u = x-P; x-A = u + (P-A)
        e = B - P  # x-B = u - (B-P)
        out = [mp.mpf(0)] * (p + q + 1)
        for i in range(p + 1):
            ci = comb(p, i) * (d ** (p - i))
            for j in range(q + 1):
                cj = comb(q, j) * ((-e) ** (q - j))
                out[i + j] += ci * cj
        return out

    def base_integral(self, pmono, qmono):
        """∫ g_p(r-A) g_q(r-B) / |r-C| dr for unnormalized Cartesian monomials."""
        key = (pmono, qmono)
        if key in self._Momcache:
            return self._Momcache[key]
        # max polynomial powers per axis
        maxkx = pmono[0] + qmono[0]
        maxky = pmono[1] + qmono[1]
        maxkz = pmono[2] + qmono[2]
        self._build_D((maxkx, maxky, maxkz))
        self._build_H(max(maxkx, maxky, maxkz))
        Cx = self._one_axis_coeffs(0, pmono[0], qmono[0])
        Cy = self._one_axis_coeffs(1, pmono[1], qmono[1])
        Cz = self._one_axis_coeffs(2, pmono[2], qmono[2])
        # convert product polynomial coefficients from monomials u^k to Hermite
        # basis: u^k = sum_t H[k][t] P_t(u); then sum over D_{abc}.
        def conv(C, H):
            out = defaultdict(mp.mpf)
            for k, ck in enumerate(C):
                if ck == 0:
                    continue
                for t, h in H[k].items():
                    out[t] += ck * h
            return out
        Fx = conv(Cx, self._H); Fy = conv(Cy, self._H); Fz = conv(Cz, self._H)
        D = self._D
        val = mp.mpf(0)
        for a, ca in Fx.items():
            for b, cb in Fy.items():
                for c, cc in Fz.items():
                    if (a, b, c) in D:
                        val += ca * cb * cc * D[(a, b, c)]
        val *= self.expmu
        self._Momcache[key] = val
        return val

    def tensor_block(self, polyA, polyB, countsA, countsB, alpha, beta):
        """Integral of derivative-expanded polyA * polyB over 1/r.

        polyA/polyB are dicts monomial->coeff over unnormalized monomials.
        countsA/countsB are derivative multi-indices already applied? No:
        caller passes derivative-expanded polys; this function assumes the
        polynomials are already derivative-expanded.
        """
        val = mp.mpf(0)
        for pa, ca in polyA.items():
            for pb, cb in polyB.items():
                val += ca * cb * self.base_integral(pa, pb)
        return val


def derivative_expanded(poly, alpha, counts):
    return apply_multi_derivative(poly, alpha, counts)


def counts_from_tensor_indices(indices):
    c = [0, 0, 0]
    for d in indices:
        c[int(d)] += 1
    return tuple(c)


def count_triples(total):
    return [(a, b, total - a - b)
            for a in range(total + 1)
            for b in range(total - a + 1)]


def pair_tensor_block(mol, sA, sB, atom_idx, kA, kB, verbose=False):
    """High-precision derivative tensor block for spherical shell pair sA,sB.

    Returns ndarray shape (3,)*kA + (3,)*kB + (nA, nB):
    component (d1..dkA, e1..ekB, mu, nu) =
      <d_{d1}..d_{dkA} mu | 1/r_C | d_{e1}..d_{ekB} nu>.
    """
    import itertools
    lA = int(mol.bas_angular(sA)); lB = int(mol.bas_angular(sB))
    iA = int(mol.bas_atom(sA)); iB = int(mol.bas_atom(sB))
    alpha = float(mol.bas_exp(sA)[0]); beta = float(mol.bas_exp(sB)[0])
    A = mol.atom_coord(iA, unit='Bohr'); B = mol.atom_coord(iB, unit='Bohr')
    C = mol.atom_coord(atom_idx, unit='Bohr')
    hp = ShellPairHP(A, alpha, B, beta, C)
    pA = spherical_shell_poly(mol, sA); pB = spherical_shell_poly(mol, sB)
    nA = 2 * lA + 1; nB = 2 * lB + 1
    out = np.zeros((3,) * kA + (3,) * kB + (nA, nB))
    blocks = {}
    cacheA = {}; cacheB = {}
    for ca in count_triples(kA):
        cacheA[ca] = [apply_multi_derivative(p, alpha, ca) for p in pA]
    for cb in count_triples(kB):
        cacheB[cb] = [apply_multi_derivative(p, beta, cb) for p in pB]
    for ca in count_triples(kA):
        for cb in count_triples(kB):
            blk = np.zeros((nA, nB), dtype=np.float64)
            for ma in range(nA):
                for mb in range(nB):
                    blk[ma, mb] = float(hp.tensor_block(
                        cacheA[ca][ma], cacheB[cb][mb], None, None, None, None))
            blocks[(ca, cb)] = blk
    for dirsA in itertools.product(range(3), repeat=kA):
        ca = counts_from_tensor_indices(dirsA)
        for dirsB in itertools.product(range(3), repeat=kB):
            cb = counts_from_tensor_indices(dirsB)
            out[dirsA + dirsB] = blocks[(ca, cb)]
    return out
