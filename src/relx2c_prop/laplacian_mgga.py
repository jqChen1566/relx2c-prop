"""Laplacian-dependent meta-GGA support for PySCF RKS/UKS/ROKS references.

PySCF 2.15.1's libxc wrapper rejects functionals with ``XC_FLAGS_NEEDS_LAPLACIAN``
and its ``NumInt`` MGGA kernels carry no laplacian potential/response path.
This module provides a self-contained ``LaplacianNumInt`` (subclass of
``pyscf.dft.numint.NumInt``) that evaluates libxc meta-GGA functionals directly
through the libxc shared library, with the six-variable density input
``(rho, grad_rho, laplacian_rho, tau)``.

The implementation supplies:
- ``nr_rks`` / ``nr_uks`` with the full laplacian potential matrix
  (including the two-gradient cross term of the laplacian density and the
  laplacian potential term);
- ``cache_xc_kernel`` / ``cache_xc_kernel1`` and ``nr_rks_fxc`` / ``nr_uks_fxc``
  for the static density-response kernel used by CPKS/CPHF; caching stores the
  per-block AO fields, laplacian densities and libxc second-derivative kernel so
  repeated CPKS perturbations reuse them;
- hybrid laplacian meta-GGAs (for example ``hyb_mgga_xc_b94_hyb``,
  ``hyb_mgga_xc_b98``, ``hyb_mgga_xc_br3p86`` and ``hyb_mgga_xc_edmggah``) and
  custom linear combinations with HF or RSH tokens such as
  ``0.25*HF + 0.75*mgga_x_scanl, mgga_c_scanl`` or
  ``RSH(0.2;0.1;0.3) + 0.8*mgga_x_scanl, mgga_c_scanl``, whose exact-exchange
  fraction is supplied by PySCF's ``rsh_and_hybrid_coeff`` path while libxc
  evaluates the semilocal part;
- laplacian+VV10 combinations through ``mf.nlc = "vv10"`` or an ``xc``
  description such as ``"mgga_xc_cc06 + vv10"``; local evaluation skips the
  libxc NLC placeholder and PySCF adds the NLC energy, potential, and
  response separately;
- helpers ``is_laplacian_xc`` and ``apply_laplacian_mgga``.

Only real orbitals/densities and non-relativistic (scalar-X2C) spin-free
references are targeted; the laplacian functional itself is evaluated by
libxc directly, avoiding PySCF's restricted ``_eval_xc`` path.
"""

import ctypes
import numpy as np
import pyscf
from pyscf import lib as pyscf_lib
from pyscf.dft import libxc, numint

__all__ = [
    "is_laplacian_xc",
    "apply_laplacian_mgga",
    "LaplacianNumInt",
    "eval_xc_laplacian",
]

_LIB = None
_FXC_NAMES = (
    "v2rho2", "v2rhosigma", "v2rholapl", "v2rhotau", "v2sigma2",
    "v2sigmalapl", "v2sigmatau", "v2lapl2", "v2lapltau", "v2tau2",
)
_FXC_SIZE_SPIN0 = {k: 1 for k in _FXC_NAMES}
_FXC_SIZE_SPIN1 = {
    "v2rho2": 3, "v2rhosigma": 6, "v2rholapl": 4, "v2rhotau": 4,
    "v2sigma2": 6, "v2sigmalapl": 6, "v2sigmatau": 6,
    "v2lapl2": 3, "v2lapltau": 4, "v2tau2": 3,
}


def _get_lib():
    global _LIB
    if _LIB is None:
        lib = pyscf_lib.load_library("libxc")
        p = ctypes.c_void_p
        d = ctypes.POINTER(ctypes.c_double)
        lib.xc_mgga_exc_vxc.argtypes = [p, ctypes.c_size_t] + [d] * 9
        lib.xc_mgga_exc_vxc.restype = None
        lib.xc_mgga_exc_vxc_fxc.argtypes = [p, ctypes.c_size_t] + [d] * 19
        lib.xc_mgga_exc_vxc_fxc.restype = None
        _LIB = lib
    return _LIB


def _ptr(a):
    return np.ascontiguousarray(a, dtype=np.float64).ctypes.data_as(
        ctypes.POINTER(ctypes.c_double))


def is_laplacian_xc(xc_code, spin=0):
    """Return True if the libxc functional description needs the density laplacian."""
    try:
        return bool(libxc.needs_laplacian(xc_code))
    except Exception:
        try:
            xc = libxc._get_xc(xc_code, spin)
            return bool(xc.needs_laplacian)
        except Exception:
            return False


def _iter_local_xc(xc):
    """Yield ``(obj, fac)`` for the local XC components of a parsed functional.

    Non-local correlation placeholders (for example libxc's VV10 marker) are
    skipped here because PySCF adds the NLC energy and potential separately
    through ``NumInt.nr_nlc_vxc``.
    """
    for obj, fac in zip(xc.xc_objs, xc.facs):
        if libxc._itrf.LIBXC_is_nlc(ctypes.c_int(1), obj):
            continue
        yield obj, fac


def eval_xc_laplacian(xc_code, rho6, spin=0, deriv=1, omega=None):
    """Evaluate a laplacian-dependent meta-GGA directly through libxc.

    ``rho6`` has shape ``(6, ngrids)`` for ``spin=0`` with rows
    ``(rho, d_x rho, d_y rho, d_z rho, laplacian_rho, tau)`` and a pair of
    such arrays for ``spin=1``.  Returns a dict with ``zk`` and first
    derivatives ``vrho``, ``vsigma``, ``vlapl``, ``vtau``; for ``deriv > 1``
    the ten second-derivative arrays ``v2...`` are also returned with the
    libxc spin-unpolarized/spin-polarized component layouts.  NLC placeholder
    components in a combined description such as ``"mgga_xc_cc06 + vv10"``
    are excluded from the local evaluation.
    """
    lib = _get_lib()
    xc = libxc._get_xc(xc_code, spin, omega)
    if spin == 0:
        r, gx, gy, gz, lapl, tau = rho6
        n = r.shape[0]
        sigma = gx * gx + gy * gy + gz * gz
        out = {
            "zk": np.zeros(n), "vrho": np.zeros(n),
            "vsigma": np.zeros(n), "vlapl": np.zeros(n), "vtau": np.zeros(n),
        }
        if deriv > 1:
            out.update({k: np.zeros(n) for k in _FXC_NAMES})
        for obj, fac in _iter_local_xc(xc):
            z = np.zeros(n); vr = np.zeros(n); vs = np.zeros(n)
            vl = np.zeros(n); vt = np.zeros(n)
            if deriv == 1:
                lib.xc_mgga_exc_vxc(
                    obj, n, _ptr(r), _ptr(sigma), _ptr(lapl), _ptr(tau),
                    _ptr(z), _ptr(vr), _ptr(vs), _ptr(vl), _ptr(vt))
            else:
                ff = {k: np.zeros(n) for k in _FXC_NAMES}
                lib.xc_mgga_exc_vxc_fxc(
                    obj, n, _ptr(r), _ptr(sigma), _ptr(lapl), _ptr(tau),
                    _ptr(z), _ptr(vr), _ptr(vs), _ptr(vl), _ptr(vt),
                    *[_ptr(ff[k]) for k in _FXC_NAMES])
                for k in _FXC_NAMES:
                    out[k] += fac * ff[k]
            out["zk"] += fac * z
            out["vrho"] += fac * vr
            out["vsigma"] += fac * vs
            out["vlapl"] += fac * vl
            out["vtau"] += fac * vt
        return out

    (ra, gxa, gya, gza, la, ta), (rb, gxb, gyb, gzb, lb, tb) = rho6
    n = ra.shape[0]
    r = np.empty(2 * n); r[0::2] = ra; r[1::2] = rb
    sig = np.empty(3 * n)
    sig[0::3] = gxa * gxa + gya * gya + gza * gza
    sig[1::3] = gxa * gxb + gya * gyb + gza * gzb
    sig[2::3] = gxb * gxb + gyb * gyb + gzb * gzb
    l = np.empty(2 * n); l[0::2] = la; l[1::2] = lb
    t = np.empty(2 * n); t[0::2] = ta; t[1::2] = tb
    out = {
        "zk": np.zeros(n),
        "vrho": np.zeros((n, 2)),
        "vsigma": np.zeros((n, 3)),
        "vlapl": np.zeros((n, 2)),
        "vtau": np.zeros((n, 2)),
    }
    if deriv > 1:
        out.update({k: np.zeros((n, _FXC_SIZE_SPIN1[k])) for k in _FXC_NAMES})
    for obj, fac in _iter_local_xc(xc):
        z = np.zeros(n); vr = np.zeros(2 * n); vs = np.zeros(3 * n)
        vl = np.zeros(2 * n); vt = np.zeros(2 * n)
        if deriv == 1:
            lib.xc_mgga_exc_vxc(
                obj, n, _ptr(r), _ptr(sig), _ptr(l), _ptr(t),
                _ptr(z), _ptr(vr), _ptr(vs), _ptr(vl), _ptr(vt))
        else:
            ff = {k: np.zeros(_FXC_SIZE_SPIN1[k] * n) for k in _FXC_NAMES}
            lib.xc_mgga_exc_vxc_fxc(
                obj, n, _ptr(r), _ptr(sig), _ptr(l), _ptr(t),
                _ptr(z), _ptr(vr), _ptr(vs), _ptr(vl), _ptr(vt),
                *[_ptr(ff[k]) for k in _FXC_NAMES])
            for k in _FXC_NAMES:
                out[k] += fac * ff[k].reshape(n, _FXC_SIZE_SPIN1[k])
        out["zk"] += fac * z
        out["vrho"] += fac * vr.reshape(n, 2)
        out["vsigma"] += fac * vs.reshape(n, 3)
        out["vlapl"] += fac * vl.reshape(n, 2)
        out["vtau"] += fac * vt.reshape(n, 2)
    return out


def _assemble_potential(phi, g, lap_phi, weight, vrho, vg, vlapl, vtau):
    """Assemble the RKS/one-spin XC potential matrix contribution."""
    dmat = np.einsum("n,nm,nk->mk", weight * vrho, phi, phi)
    q = np.einsum("an,anm->nm", vg, g)
    gterm = np.einsum("n,nm,nk->mk", weight, q, phi)
    dmat += gterm + gterm.T
    lapterm = np.einsum("n,nm,nk->mk", weight * vlapl, lap_phi, phi)
    cross = np.einsum("n,anm,ank->mk", weight * vlapl, g, g)
    dmat += lapterm + lapterm.T + 2.0 * cross
    dmat += np.einsum("n,anm,ank->mk", 0.5 * weight * vtau, g, g)
    return dmat


def _assemble_potential_ao_derivative(phi, g, lap_phi, dphi, dg, dlap_phi,
                                      weight, vrho, vg, vlapl, vtau):
    """Derivative of the potential assembly with respect to AO fields.

    ``dphi``, ``dg`` and ``dlap_phi`` are derivatives of the AO value,
    gradient and laplacian under a nuclear/grid displacement; the XC
    coefficients ``vrho, vg, vlapl, vtau`` are held fixed.
    """
    dmat = np.einsum("n,nm,nk->mk", weight * vrho, dphi, phi)
    dmat += dmat.T
    q = np.einsum("an,anm->nm", vg, g)
    dq = np.einsum("an,anm->nm", vg, dg)
    dgterm = (np.einsum("n,nm,nk->mk", weight, dq, phi)
              + np.einsum("n,nm,nk->mk", weight, q, dphi))
    dmat += dgterm + dgterm.T
    dlapterm = (np.einsum("n,nm,nk->mk", weight * vlapl, dlap_phi, phi)
                + np.einsum("n,nm,nk->mk", weight * vlapl, lap_phi, dphi))
    dmat += dlapterm + dlapterm.T
    dcross = np.einsum("n,anm,ank->mk", weight * vlapl, dg, g)
    dmat += 2.0 * (dcross + dcross.T)
    dtau = 0.5 * (np.einsum("n,anm,ank->mk", weight * vtau, dg, g)
                  + np.einsum("n,anm,ank->mk", weight * vtau, g, dg))
    dmat += dtau
    return dmat


class LaplacianNumInt(numint.NumInt):
    """NumInt subclass supporting laplacian-dependent meta-GGA functionals."""

    def _grids_ready(self, mol, grids):
        if grids.coords is None:
            grids.build(with_non0tab=True)
        return grids.coords, grids.weights

    def _eval_fields(self, ni, mol, coords, dm_a, dm_b=None):
        ao = ni.eval_ao(mol, coords, deriv=2)
        rho_a = ni.eval_rho(mol, ao, dm_a, xctype="MGGA", hermi=1,
                            with_lapl=True)
        if dm_b is None:
            return ao, rho_a
        rho_b = ni.eval_rho(mol, ao, dm_b, xctype="MGGA", hermi=1,
                            with_lapl=True)
        return ao, (rho_a, rho_b)

    def nr_rks(self, mol, grids, xc_code, dms, relativity=0, hermi=1,
               max_memory=2000, verbose=None):
        if not is_laplacian_xc(xc_code):
            return super().nr_rks(mol, grids, xc_code, dms, relativity=relativity,
                                  hermi=hermi, max_memory=max_memory, verbose=verbose)
        arr = np.asarray(dms)
        single = arr.ndim == 2
        if single:
            arr = arr[None]
        nset = arr.shape[0]
        nao = mol.nao
        coords, weights = self._grids_ready(mol, grids)
        nelec = np.zeros(nset); excsum = np.zeros(nset)
        vmat = np.zeros((nset, nao, nao))
        for i in range(nset):
            dm = arr[i]
            if hermi:
                dm = 0.5 * (dm + dm.T)
            for p0 in range(0, coords.shape[0], 2000):
                p1 = min(coords.shape[0], p0 + 2000)
                w = weights[p0:p1]
                ao, rho = self._eval_fields(self, mol, coords[p0:p1], dm)
                res = eval_xc_laplacian(xc_code, rho, spin=0, deriv=1)
                nelec[i] += float(np.dot(w, rho[0]))
                excsum[i] += float(np.dot(w * rho[0], res["zk"]))
                phi = ao[0]; g = ao[1:4]; lap_phi = ao[4] + ao[7] + ao[9]
                vg = 2.0 * res["vsigma"][None, :] * rho[1:4]
                vmat[i] += _assemble_potential(
                    phi, g, lap_phi, w, res["vrho"], vg,
                    res["vlapl"], res["vtau"])
            vmat[i] = 0.5 * (vmat[i] + vmat[i].T)
        if single:
            return nelec[0], excsum[0], vmat[0]
        return nelec, excsum, vmat

    @staticmethod
    def _split_uks_dms(dms):
        """Return stacked (dma, dmb, single) with arrays shaped (nset, nao, nao)."""
        if isinstance(dms, np.ndarray):
            if dms.ndim == 3 and dms.shape[0] == 2:
                dma, dmb = dms[0][None], dms[1][None]
                single = True
            elif dms.ndim == 4 and dms.shape[0] == 2:
                dma, dmb = dms[0], dms[1]
                single = False
            elif dms.ndim == 2:
                dma = dmb = (0.5 * dms)[None]
                single = True
            else:
                raise ValueError("unsupported UKS density-matrix shape")
        else:
            dma, dmb = dms
            dma = np.asarray(dma); dmb = np.asarray(dmb)
            single = dma.ndim == 2
            if single:
                dma = dma[None]; dmb = dmb[None]
        return np.asarray(dma), np.asarray(dmb), single

    def nr_uks(self, mol, grids, xc_code, dms, relativity=0, hermi=1,
               max_memory=2000, verbose=None):
        if not is_laplacian_xc(xc_code):
            return super().nr_uks(mol, grids, xc_code, dms, relativity=relativity,
                                  hermi=hermi, max_memory=max_memory, verbose=verbose)
        dma, dmb, single = self._split_uks_dms(dms)
        nset = dma.shape[0]; nao = mol.nao
        coords, weights = self._grids_ready(mol, grids)
        nelec = np.zeros((2, nset)); excsum = np.zeros(nset)
        vmat = np.zeros((2, nset, nao, nao))
        for i in range(nset):
            da = dma[i]; db = dmb[i]
            if hermi:
                da = 0.5 * (da + da.T); db = 0.5 * (db + db.T)
            exc_i = 0.0
            for p0 in range(0, coords.shape[0], 2000):
                p1 = min(coords.shape[0], p0 + 2000)
                w = weights[p0:p1]
                ao, (ra, rb) = self._eval_fields(self, mol, coords[p0:p1], da, db)
                res = eval_xc_laplacian(xc_code, (ra, rb), spin=1, deriv=1)
                nelec[0, i] += float(np.dot(w, ra[0]))
                nelec[1, i] += float(np.dot(w, rb[0]))
                exc_i += float(np.dot(w * (ra[0] + rb[0]), res["zk"]))
                phi = ao[0]; g = ao[1:4]; lap_phi = ao[4] + ao[7] + ao[9]
                vs = res["vsigma"]
                vg_a = (2.0 * vs[:, 0][None, :] * ra[1:4]
                        + vs[:, 1][None, :] * rb[1:4])
                vg_b = (2.0 * vs[:, 2][None, :] * rb[1:4]
                        + vs[:, 1][None, :] * ra[1:4])
                vmat[0, i] += _assemble_potential(
                    phi, g, lap_phi, w, res["vrho"][:, 0], vg_a,
                    res["vlapl"][:, 0], res["vtau"][:, 0])
                vmat[1, i] += _assemble_potential(
                    phi, g, lap_phi, w, res["vrho"][:, 1], vg_b,
                    res["vlapl"][:, 1], res["vtau"][:, 1])
            excsum[i] = exc_i
            vmat[0, i] = 0.5 * (vmat[0, i] + vmat[0, i].T)
            vmat[1, i] = 0.5 * (vmat[1, i] + vmat[1, i].T)
        if single:
            return nelec[:, 0], excsum[0], vmat[:, 0]
        return nelec, excsum, vmat

    def _rho_from_mo(self, mol, grids, mo_coeff, mo_occ, spin):
        if spin == 0:
            C = np.asarray(mo_coeff); occ = np.asarray(mo_occ)
            dm = np.einsum("pi,i,qi->pq", C, occ, C)
            coords, weights = self._grids_ready(mol, grids)
            rhos = []
            for p0 in range(0, coords.shape[0], 2000):
                p1 = min(coords.shape[0], p0 + 2000)
                _, rho = self._eval_fields(self, mol, coords[p0:p1], dm)
                rhos.append(rho)
            return np.hstack(rhos)
        Ca = np.asarray(mo_coeff[0]); Cb = np.asarray(mo_coeff[1])
        oa = np.asarray(mo_occ[0]); ob = np.asarray(mo_occ[1])
        dma = np.einsum("pi,i,qi->pq", Ca, oa, Ca)
        dmb = np.einsum("pi,i,qi->pq", Cb, ob, Cb)
        coords, weights = self._grids_ready(mol, grids)
        ra = []; rb = []
        for p0 in range(0, coords.shape[0], 2000):
            p1 = min(coords.shape[0], p0 + 2000)
            _, (r_a, r_b) = self._eval_fields(self, mol, coords[p0:p1], dma, dmb)
            ra.append(r_a); rb.append(r_b)
        return (np.hstack(ra), np.hstack(rb))

    def _rho_from_dm(self, mol, grids, dm, spin):
        coords, weights = self._grids_ready(mol, grids)
        if spin == 0:
            d = 0.5 * (np.asarray(dm) + np.asarray(dm).T)
            rhos = []
            for p0 in range(0, coords.shape[0], 2000):
                p1 = min(coords.shape[0], p0 + 2000)
                _, rho = self._eval_fields(self, mol, coords[p0:p1], d)
                rhos.append(rho)
            return np.hstack(rhos)
        d = np.asarray(dm)
        da = 0.5 * (d[0] + d[0].T); db = 0.5 * (d[1] + d[1].T)
        ra = []; rb = []
        for p0 in range(0, coords.shape[0], 2000):
            p1 = min(coords.shape[0], p0 + 2000)
            _, (r_a, r_b) = self._eval_fields(self, mol, coords[p0:p1], da, db)
            ra.append(r_a); rb.append(r_b)
        return (np.hstack(ra), np.hstack(rb))

    def _build_fxc_cache(self, mol, grids, xc_code, rho0, vxc, spin):
        cache = {"kind": "laplacian_fxc", "xc_code": xc_code,
                 "spin": spin, "blocks": []}
        coords, weights = self._grids_ready(mol, grids)
        for p0 in range(0, coords.shape[0], 2000):
            p1 = min(coords.shape[0], p0 + 2000)
            ao = self.eval_ao(mol, coords[p0:p1], deriv=2)
            if spin == 0:
                r6 = rho0[:, p0:p1]
                f = eval_xc_laplacian(xc_code, r6, spin=0, deriv=2)
            else:
                r6 = (rho0[0][:, p0:p1], rho0[1][:, p0:p1])
                f = eval_xc_laplacian(xc_code, r6, spin=1, deriv=2)
            cache["blocks"].append(
                (p0, p1, weights[p0:p1], ao, r6, f,
                 vxc["vsigma"][p0:p1]))
        return cache

    def cache_xc_kernel(self, mol, grids, xc_code, mo_coeff, mo_occ, spin=0,
                        max_memory=2000):
        rho0 = self._rho_from_mo(mol, grids, mo_coeff, mo_occ, spin)
        if spin == 0:
            vxc = eval_xc_laplacian(xc_code, rho0, spin=0, deriv=1)
        else:
            vxc = eval_xc_laplacian(xc_code, rho0, spin=1, deriv=1)
        return rho0, vxc, self._build_fxc_cache(
            mol, grids, xc_code, rho0, vxc, spin)

    def cache_xc_kernel1(self, mol, grids, xc_code, dm, spin=0, max_memory=2000):
        rho0 = self._rho_from_dm(mol, grids, dm, spin)
        if spin == 0:
            vxc = eval_xc_laplacian(xc_code, rho0, spin=0, deriv=1)
        else:
            vxc = eval_xc_laplacian(xc_code, rho0, spin=1, deriv=1)
        return rho0, vxc, self._build_fxc_cache(
            mol, grids, xc_code, rho0, vxc, spin)

    @staticmethod
    def _field_variation(ao, dm):
        phi = ao[0]; g = ao[1:4]; lap_phi = ao[4] + ao[7] + ao[9]
        drho = np.einsum("mk,nm,nk->n", dm, phi, phi)
        dg = np.empty((3, phi.shape[0]))
        for a in range(3):
            dg[a] = (np.einsum("mk,nm,nk->n", dm, g[a], phi)
                     + np.einsum("mk,nm,nk->n", dm, phi, g[a]))
        dL = (np.einsum("mk,nm,nk->n", dm, lap_phi, phi)
              + 2.0 * np.einsum("mk,anm,ank->n", dm, g, g)
              + np.einsum("mk,nm,nk->n", dm, phi, lap_phi))
        dtau = 0.5 * np.einsum("mk,anm,ank->n", dm, g, g)
        return drho, dg, dL, dtau

    def nr_rks_fxc(self, mol, grids, xc_code, dm0, dms, relativity=0, hermi=0,
                   rho0=None, vxc=None, fxc=None, max_memory=2000, verbose=None):
        if not is_laplacian_xc(xc_code):
            return super().nr_rks_fxc(
                mol, grids, xc_code, dm0, dms, relativity=relativity, hermi=hermi,
                rho0=rho0, vxc=vxc, fxc=fxc, max_memory=max_memory, verbose=verbose)
        cache = fxc
        if not (isinstance(cache, dict)
                and cache.get("kind") == "laplacian_fxc"
                and cache.get("spin") == 0
                and cache.get("xc_code") == xc_code):
            if rho0 is None:
                rho0, vxc, cache = self.cache_xc_kernel1(
                    mol, grids, xc_code, dm0, spin=0)
            else:
                if vxc is None:
                    vxc = eval_xc_laplacian(xc_code, rho0, spin=0, deriv=1)
                cache = self._build_fxc_cache(
                    mol, grids, xc_code, rho0, vxc, 0)
        arr = np.asarray(dms)
        single = arr.ndim == 2
        if single:
            arr = arr[None]
        nset = arr.shape[0]; nao = mol.nao
        vmat = np.zeros((nset, nao, nao))
        for i in range(nset):
            dm1 = arr[i]
            if hermi:
                dm1 = 0.5 * (dm1 + dm1.T)
            for p0, p1, w, ao, r6, f, vs_ref in cache["blocks"]:
                drho, dg, dL, dtau = self._field_variation(ao, dm1)
                dv = _vc_linear_response(
                    xc_code, r6, (drho, dg, dL, dtau), spin=0, f=f)
                phi = ao[0]; g = ao[1:4]; lap_phi = ao[4] + ao[7] + ao[9]
                dvg = (2.0 * dv["vsigma"][None, :] * r6[1:4]
                       + 2.0 * vs_ref[None, :] * dg)
                vmat[i] += _assemble_potential(
                    phi, g, lap_phi, w, dv["vrho"], dvg,
                    dv["vlapl"], dv["vtau"])
            vmat[i] = 0.5 * (vmat[i] + vmat[i].T)
        if single:
            return vmat[0]
        return vmat

    def nr_uks_fxc(self, mol, grids, xc_code, dm0, dms, relativity=0, hermi=0,
                   rho0=None, vxc=None, fxc=None, max_memory=2000, verbose=None):
        if not is_laplacian_xc(xc_code):
            return super().nr_uks_fxc(
                mol, grids, xc_code, dm0, dms, relativity=relativity, hermi=hermi,
                rho0=rho0, vxc=vxc, fxc=fxc, max_memory=max_memory, verbose=verbose)
        cache = fxc
        if not (isinstance(cache, dict)
                and cache.get("kind") == "laplacian_fxc"
                and cache.get("spin") == 1
                and cache.get("xc_code") == xc_code):
            if rho0 is None:
                rho0, vxc, cache = self.cache_xc_kernel1(
                    mol, grids, xc_code, dm0, spin=1)
            else:
                if vxc is None:
                    vxc = eval_xc_laplacian(xc_code, rho0, spin=1, deriv=1)
                cache = self._build_fxc_cache(
                    mol, grids, xc_code, rho0, vxc, 1)
        dma, dmb, single = self._split_uks_dms(dms)
        nset = dma.shape[0]; nao = mol.nao
        vmat = np.zeros((2, nset, nao, nao))
        for i in range(nset):
            da = dma[i]; db = dmb[i]
            if hermi:
                da = 0.5 * (da + da.T); db = 0.5 * (db + db.T)
            for p0, p1, w, ao, r6, f, vs_ref in cache["blocks"]:
                ra, rb = r6
                dra, dga, dLa, dta = self._field_variation(ao, da)
                drb, dgb, dLb, dtb = self._field_variation(ao, db)
                dv = _vc_linear_response(
                    xc_code, r6,
                    ((dra, dga, dLa, dta), (drb, dgb, dLb, dtb)),
                    spin=1, f=f)
                dvg_a = (2.0 * dv["vsigma"][:, 0][None, :] * ra[1:4]
                         + 2.0 * vs_ref[:, 0][None, :] * dga
                         + dv["vsigma"][:, 1][None, :] * rb[1:4]
                         + vs_ref[:, 1][None, :] * dgb)
                dvg_b = (2.0 * dv["vsigma"][:, 2][None, :] * rb[1:4]
                         + 2.0 * vs_ref[:, 2][None, :] * dgb
                         + dv["vsigma"][:, 1][None, :] * ra[1:4]
                         + vs_ref[:, 1][None, :] * dga)
                phi = ao[0]; g = ao[1:4]; lap_phi = ao[4] + ao[7] + ao[9]
                vmat[0, i] += _assemble_potential(
                    phi, g, lap_phi, w, dv["vrho"][:, 0], dvg_a,
                    dv["vlapl"][:, 0], dv["vtau"][:, 0])
                vmat[1, i] += _assemble_potential(
                    phi, g, lap_phi, w, dv["vrho"][:, 1], dvg_b,
                    dv["vlapl"][:, 1], dv["vtau"][:, 1])
            vmat[0, i] = 0.5 * (vmat[0, i] + vmat[0, i].T)
            vmat[1, i] = 0.5 * (vmat[1, i] + vmat[1, i].T)
        if single:
            return vmat[:, 0]
        return vmat


def apply_laplacian_mgga(mf):
    """Attach LaplacianNumInt to an RKS/UKS/ROKS mean-field object in place."""
    if not is_laplacian_xc(mf.xc):
        raise ValueError(f"{mf.xc!r} does not require a density laplacian")
    mf._numint = LaplacianNumInt()
    return mf


# ---------------------------------------------------------------------------
# Analytic fixed-density XC-potential derivatives for laplacian meta-GGAs
# ---------------------------------------------------------------------------

_HIDX = {(0, 0): 0, (0, 1): 1, (0, 2): 2, (1, 1): 3, (1, 2): 4, (2, 2): 5}
# Indices of the third-derivative AO components in eval_ao(deriv=3):
# 10=xxx,11=xxy,12=xxz,13=xyy,14=xyz,15=xzz,16=yyy,17=yyz,18=yzz,19=zzz.
_TLAP_DIR = (
    (10, 13, 15),  # d/dx (lap phi) = xxx + xyy + xzz
    (11, 16, 18),  # d/dy (lap phi) = xxy + yyy + yzz
    (12, 17, 19),  # d/dz (lap phi) = xxz + yyz + zzz
)


def _geom_field_variation(phi, g, lap_phi, dm, dphi, dg, dlap_phi):
    """First variation of (rho, grad rho, laplacian rho, tau) under AO changes."""
    drho = (np.einsum("mk,nm,nk->n", dm, dphi, phi)
            + np.einsum("mk,nm,nk->n", dm, phi, dphi))
    dgrad = np.empty((3, phi.shape[0]))
    for a in range(3):
        dgrad[a] = (np.einsum("mk,nm,nk->n", dm, dg[a], phi)
                    + np.einsum("mk,nm,nk->n", dm, dphi, g[a])
                    + np.einsum("mk,nm,nk->n", dm, g[a], dphi)
                    + np.einsum("mk,nm,nk->n", dm, phi, dg[a]))
    dL = (np.einsum("mk,nm,nk->n", dm, dlap_phi, phi)
          + np.einsum("mk,nm,nk->n", dm, lap_phi, dphi)
          + np.einsum("mk,nm,nk->n", dm, dphi, lap_phi)
          + np.einsum("mk,nm,nk->n", dm, phi, dlap_phi)
          + 2.0 * sum(np.einsum("mk,nm,nk->n", dm, dg[a], g[a])
                      + np.einsum("mk,nm,nk->n", dm, g[a], dg[a])
                      for a in range(3)))
    dtau = 0.5 * sum(np.einsum("mk,nm,nk->n", dm, dg[a], g[a])
                     + np.einsum("mk,nm,nk->n", dm, g[a], dg[a])
                     for a in range(3))
    return drho, dgrad, dL, dtau


def _vc_linear_response(xc_code, rho6, dfields, spin, f=None):
    """Analytic first-order response of (vrho, vsigma, vlapl, vtau)."""
    if f is None:
        f = eval_xc_laplacian(xc_code, rho6, spin=spin, deriv=2)
    if spin == 0:
        drho, dgrad, dL, dtau = dfields
        dsigma = 2.0 * np.sum(rho6[1:4] * dgrad, axis=0)
        return {
            "vrho": (f["v2rho2"] * drho + f["v2rhosigma"] * dsigma
                     + f["v2rholapl"] * dL + f["v2rhotau"] * dtau),
            "vsigma": (f["v2rhosigma"] * drho + f["v2sigma2"] * dsigma
                       + f["v2sigmalapl"] * dL + f["v2sigmatau"] * dtau),
            "vlapl": (f["v2rholapl"] * drho + f["v2sigmalapl"] * dsigma
                      + f["v2lapl2"] * dL + f["v2lapltau"] * dtau),
            "vtau": (f["v2rhotau"] * drho + f["v2sigmatau"] * dsigma
                     + f["v2lapltau"] * dL + f["v2tau2"] * dtau),
        }
    ra, rb = rho6
    ga = ra[1:4]; gb = rb[1:4]
    (drho_a, dgrad_a, dL_a, dtau_a), (drho_b, dgrad_b, dL_b, dtau_b) = dfields
    ds_uu = 2.0 * np.sum(ga * dgrad_a, axis=0)
    ds_ud = np.sum(ga * dgrad_b + gb * dgrad_a, axis=0)
    ds_dd = 2.0 * np.sum(gb * dgrad_b, axis=0)
    vrho_a = (f["v2rho2"][:, 0] * drho_a + f["v2rho2"][:, 1] * drho_b
              + f["v2rhosigma"][:, 0] * ds_uu
              + f["v2rhosigma"][:, 1] * ds_ud
              + f["v2rhosigma"][:, 2] * ds_dd
              + f["v2rholapl"][:, 0] * dL_a + f["v2rholapl"][:, 1] * dL_b
              + f["v2rhotau"][:, 0] * dtau_a + f["v2rhotau"][:, 1] * dtau_b)
    vrho_b = (f["v2rho2"][:, 1] * drho_a + f["v2rho2"][:, 2] * drho_b
              + f["v2rhosigma"][:, 3] * ds_uu
              + f["v2rhosigma"][:, 4] * ds_ud
              + f["v2rhosigma"][:, 5] * ds_dd
              + f["v2rholapl"][:, 2] * dL_a + f["v2rholapl"][:, 3] * dL_b
              + f["v2rhotau"][:, 2] * dtau_a + f["v2rhotau"][:, 3] * dtau_b)
    vs_uu = (f["v2rhosigma"][:, 0] * drho_a + f["v2rhosigma"][:, 3] * drho_b
             + f["v2sigma2"][:, 0] * ds_uu + f["v2sigma2"][:, 1] * ds_ud
             + f["v2sigma2"][:, 2] * ds_dd
             + f["v2sigmalapl"][:, 0] * dL_a + f["v2sigmalapl"][:, 1] * dL_b
             + f["v2sigmatau"][:, 0] * dtau_a + f["v2sigmatau"][:, 1] * dtau_b)
    vs_ud = (f["v2rhosigma"][:, 1] * drho_a + f["v2rhosigma"][:, 4] * drho_b
             + f["v2sigma2"][:, 1] * ds_uu + f["v2sigma2"][:, 3] * ds_ud
             + f["v2sigma2"][:, 4] * ds_dd
             + f["v2sigmalapl"][:, 2] * dL_a + f["v2sigmalapl"][:, 3] * dL_b
             + f["v2sigmatau"][:, 2] * dtau_a + f["v2sigmatau"][:, 3] * dtau_b)
    vs_dd = (f["v2rhosigma"][:, 2] * drho_a + f["v2rhosigma"][:, 5] * drho_b
             + f["v2sigma2"][:, 2] * ds_uu + f["v2sigma2"][:, 4] * ds_ud
             + f["v2sigma2"][:, 5] * ds_dd
             + f["v2sigmalapl"][:, 4] * dL_a + f["v2sigmalapl"][:, 5] * dL_b
             + f["v2sigmatau"][:, 4] * dtau_a + f["v2sigmatau"][:, 5] * dtau_b)
    vl_a = (f["v2rholapl"][:, 0] * drho_a + f["v2rholapl"][:, 2] * drho_b
            + f["v2sigmalapl"][:, 0] * ds_uu + f["v2sigmalapl"][:, 2] * ds_ud
            + f["v2sigmalapl"][:, 4] * ds_dd
            + f["v2lapl2"][:, 0] * dL_a + f["v2lapl2"][:, 1] * dL_b
            + f["v2lapltau"][:, 0] * dtau_a + f["v2lapltau"][:, 1] * dtau_b)
    vl_b = (f["v2rholapl"][:, 1] * drho_a + f["v2rholapl"][:, 3] * drho_b
            + f["v2sigmalapl"][:, 1] * ds_uu + f["v2sigmalapl"][:, 3] * ds_ud
            + f["v2sigmalapl"][:, 5] * ds_dd
            + f["v2lapl2"][:, 1] * dL_a + f["v2lapl2"][:, 2] * dL_b
            + f["v2lapltau"][:, 2] * dtau_a + f["v2lapltau"][:, 3] * dtau_b)
    vt_a = (f["v2rhotau"][:, 0] * drho_a + f["v2rhotau"][:, 2] * drho_b
            + f["v2sigmatau"][:, 0] * ds_uu + f["v2sigmatau"][:, 2] * ds_ud
            + f["v2sigmatau"][:, 4] * ds_dd
            + f["v2lapltau"][:, 0] * dL_a + f["v2lapltau"][:, 2] * dL_b
            + f["v2tau2"][:, 0] * dtau_a + f["v2tau2"][:, 1] * dtau_b)
    vt_b = (f["v2rhotau"][:, 1] * drho_a + f["v2rhotau"][:, 3] * drho_b
            + f["v2sigmatau"][:, 1] * ds_uu + f["v2sigmatau"][:, 3] * ds_ud
            + f["v2sigmatau"][:, 5] * ds_dd
            + f["v2lapltau"][:, 1] * dL_a + f["v2lapltau"][:, 3] * dL_b
            + f["v2tau2"][:, 1] * dtau_a + f["v2tau2"][:, 2] * dtau_b)
    return {
        "vrho": np.stack((vrho_a, vrho_b), axis=1),
        "vsigma": np.stack((vs_uu, vs_ud, vs_dd), axis=1),
        "vlapl": np.stack((vl_a, vl_b), axis=1),
        "vtau": np.stack((vt_a, vt_b), axis=1),
    }


def _ao_geometry_derivatives(phi, g, hphi, dlap_dir, on, ia_is_owner, x):
    """AO value/gradient/laplacian derivatives for atom displacement x."""
    dphi = -g[x] * on[None, :]
    dg = np.empty_like(g)
    for a in range(3):
        dg[a] = -hphi[_HIDX[(min(a, x), max(a, x))]] * on[None, :]
    dlap_phi = -dlap_dir[x] * on[None, :]
    if ia_is_owner:
        dphi = dphi + g[x]
        for a in range(3):
            dg[a] = dg[a] + hphi[_HIDX[(min(a, x), max(a, x))]]
        dlap_phi = dlap_phi + dlap_dir[x]
    return dphi, dg, dlap_phi


def laplacian_xc_potential_derivatives(mol, mf, P0, atom_ids=None, grids=None,
                                       grid_response=True, blksize=2000):
    """Analytic derivative of a laplacian meta-GGA XC potential at fixed density.

    Supports closed-shell RKS (``P0`` shape ``(nao, nao)``) and spin-polarized
    UKS/ROKS (``P0`` shape ``(2, nao, nao)``).  Returns
    ``(len(atom_ids), 3, nao, nao)`` or ``(2, len(atom_ids), 3, nao, nao)``.
    """
    from pyscf.grad.rks import grids_response_cc
    if atom_ids is None:
        atom_ids = list(range(mol.natm))
    else:
        atom_ids = list(atom_ids)
    ni = numint.NumInt()
    xc_code = mf.xc
    if grids is None:
        grids = mf.grids
    if grids.coords is None:
        grids.build(with_non0tab=True)
    P0 = np.asarray(P0)
    spin = 0 if P0.ndim == 2 else 1
    if spin == 0:
        dm_a = 0.5 * (P0 + P0.T); dm_b = None
    else:
        dm_a = 0.5 * (P0[0] + P0[0].T)
        dm_b = 0.5 * (P0[1] + P0[1].T)
    nao = mol.nao
    aoslices = mol.aoslice_by_atom()
    on_atom = np.zeros((len(atom_ids), nao))
    for k, ia in enumerate(atom_ids):
        p0, p1 = aoslices[ia][2:4]
        on_atom[k, p0:p1] = 1.0
    if spin == 0:
        out = np.zeros((len(atom_ids), 3, nao, nao))
    else:
        out = np.zeros((2, len(atom_ids), 3, nao, nao))

    if grid_response:
        blocks = []
        for owner, (coords, weight, weight1) in enumerate(grids_response_cc(grids)):
            blocks.append((owner, coords, weight, weight1))
    else:
        coords = grids.coords; weights = grids.weights
        blocks = [(None, coords[p0:min(coords.shape[0], p0 + blksize)],
                   weights[p0:min(coords.shape[0], p0 + blksize)], None)
                  for p0 in range(0, coords.shape[0], blksize)]

    for owner, coords, weight, weight1 in blocks:
        ao = ni.eval_ao(mol, coords, deriv=3)
        phi = ao[0]; g = ao[1:4]
        hphi = ao[4:10]
        lap_phi = hphi[0] + hphi[3] + hphi[5]
        dlap_dir = [ao[_TLAP_DIR[a][0]] + ao[_TLAP_DIR[a][1]] + ao[_TLAP_DIR[a][2]]
                    for a in range(3)]
        if spin == 0:
            rho6 = ni.eval_rho(mol, ao, dm_a, xctype="MGGA", hermi=1,
                               with_lapl=True)
            res_ref = eval_xc_laplacian(xc_code, rho6, spin=0, deriv=1)
            vg_ref = 2.0 * res_ref["vsigma"][None, :] * rho6[1:4]
            for k, ia in enumerate(atom_ids):
                on = on_atom[k]
                owner_here = (owner == ia)
                for x in range(3):
                    dphi, dg, dlap_phi = _ao_geometry_derivatives(
                        phi, g, hphi, dlap_dir, on, owner_here, x)
                    drho, dgrad, dL, dtau = _geom_field_variation(
                        phi, g, lap_phi, dm_a, dphi, dg, dlap_phi)
                    dv = _vc_linear_response(
                        xc_code, rho6, (drho, dgrad, dL, dtau), spin=0)
                    dvg = (2.0 * dv["vsigma"][None, :] * rho6[1:4]
                           + 2.0 * res_ref["vsigma"][None, :] * dgrad)
                    out[k, x] += _assemble_potential(
                        phi, g, lap_phi, weight, dv["vrho"], dvg,
                        dv["vlapl"], dv["vtau"])
                    out[k, x] += _assemble_potential_ao_derivative(
                        phi, g, lap_phi, dphi, dg, dlap_phi, weight,
                        res_ref["vrho"], vg_ref, res_ref["vlapl"],
                        res_ref["vtau"])
            if weight1 is not None:
                for k, ia in enumerate(atom_ids):
                    for x in range(3):
                        w1 = weight1[ia, x]
                        if not np.any(w1):
                            continue
                        out[k, x] += _assemble_potential(
                            phi, g, lap_phi, w1, res_ref["vrho"], vg_ref,
                            res_ref["vlapl"], res_ref["vtau"])
        else:
            ra = ni.eval_rho(mol, ao, dm_a, xctype="MGGA", hermi=1,
                             with_lapl=True)
            rb = ni.eval_rho(mol, ao, dm_b, xctype="MGGA", hermi=1,
                             with_lapl=True)
            res_ref = eval_xc_laplacian(xc_code, (ra, rb), spin=1, deriv=1)
            vs = res_ref["vsigma"]
            vg_a_ref = (2.0 * vs[:, 0][None, :] * ra[1:4]
                        + vs[:, 1][None, :] * rb[1:4])
            vg_b_ref = (2.0 * vs[:, 2][None, :] * rb[1:4]
                        + vs[:, 1][None, :] * ra[1:4])
            for k, ia in enumerate(atom_ids):
                on = on_atom[k]
                owner_here = (owner == ia)
                for x in range(3):
                    dphi, dg, dlap_phi = _ao_geometry_derivatives(
                        phi, g, hphi, dlap_dir, on, owner_here, x)
                    dra, dga, dLa, dta = _geom_field_variation(
                        phi, g, lap_phi, dm_a, dphi, dg, dlap_phi)
                    drb, dgb, dLb, dtb = _geom_field_variation(
                        phi, g, lap_phi, dm_b, dphi, dg, dlap_phi)
                    dv = _vc_linear_response(
                        xc_code, (ra, rb),
                        ((dra, dga, dLa, dta), (drb, dgb, dLb, dtb)), spin=1)
                    dvg_a = (2.0 * dv["vsigma"][:, 0][None, :] * ra[1:4]
                             + 2.0 * vs[:, 0][None, :] * dga
                             + dv["vsigma"][:, 1][None, :] * rb[1:4]
                             + vs[:, 1][None, :] * dgb)
                    dvg_b = (2.0 * dv["vsigma"][:, 2][None, :] * rb[1:4]
                             + 2.0 * vs[:, 2][None, :] * dgb
                             + dv["vsigma"][:, 1][None, :] * ra[1:4]
                             + vs[:, 1][None, :] * dga)
                    out[0, k, x] += _assemble_potential(
                        phi, g, lap_phi, weight, dv["vrho"][:, 0], dvg_a,
                        dv["vlapl"][:, 0], dv["vtau"][:, 0])
                    out[0, k, x] += _assemble_potential_ao_derivative(
                        phi, g, lap_phi, dphi, dg, dlap_phi, weight,
                        res_ref["vrho"][:, 0], vg_a_ref,
                        res_ref["vlapl"][:, 0], res_ref["vtau"][:, 0])
                    out[1, k, x] += _assemble_potential(
                        phi, g, lap_phi, weight, dv["vrho"][:, 1], dvg_b,
                        dv["vlapl"][:, 1], dv["vtau"][:, 1])
                    out[1, k, x] += _assemble_potential_ao_derivative(
                        phi, g, lap_phi, dphi, dg, dlap_phi, weight,
                        res_ref["vrho"][:, 1], vg_b_ref,
                        res_ref["vlapl"][:, 1], res_ref["vtau"][:, 1])
            if weight1 is not None:
                for k, ia in enumerate(atom_ids):
                    for x in range(3):
                        w1 = weight1[ia, x]
                        if not np.any(w1):
                            continue
                        out[0, k, x] += _assemble_potential(
                            phi, g, lap_phi, w1, res_ref["vrho"][:, 0],
                            vg_a_ref, res_ref["vlapl"][:, 0], res_ref["vtau"][:, 0])
                        out[1, k, x] += _assemble_potential(
                            phi, g, lap_phi, w1, res_ref["vrho"][:, 1],
                            vg_b_ref, res_ref["vlapl"][:, 1], res_ref["vtau"][:, 1])

    if spin == 0:
        return 0.5 * (out + out.transpose(0, 1, 3, 2))
    return 0.5 * (out + out.transpose(0, 1, 2, 4, 3))
