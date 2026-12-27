"""Bundled extended-libcint loader for fifth-order `rinv` derivative integrals.

The standard PySCF libcint library does not export
``int1e_ipipipiprinvip`` (4+1 gradients) or ``int1e_ipiprinvipip`` (3+2
gradients).  A small extended build (libcint 6.1.3 + ``deriv5.c``) is shipped
for Windows x86-64 in ``_native/win_amd64`` and is loaded automatically on
import of :mod:`relx2c_prop`.  The newly exported integral functions and their
optimizers are attached to PySCF's ``libcgto`` wrapper so that ordinary
``mol.intor(...)`` calls work without changing the user's PySCF installation.

On other platforms, the source/build files are included under
``_native/src``; set ``RELX2C_LIBCINT5`` to the path of a custom shared library
(with the same exported integral names) to enable the same path.
"""
from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path

_LOADED = None
_TRIED = False
_REQUIRED_INTEGRALS = ("int1e_ipipipiprinvip", "int1e_ipipiprinvipip")
_SUFFIXES = ("_sph", "_spinor", "_cart", "_optimizer")


def _candidate_libraries():
    override = os.environ.get("RELX2C_LIBCINT5")
    if override:
        yield Path(override)
    base = Path(__file__).resolve().parent / "_native"
    if sys.platform == "win32":
        yield base / "win_amd64" / "libcint.dll"
    elif sys.platform.startswith("linux"):
        yield base / "linux_x86_64" / "libcint5.so"
        yield base / "linux_x86_64" / "libcint.so"


def _patch_pyscf(lib):
    from pyscf.gto import moleintor

    targets = [moleintor.libcgto]
    try:
        import pyscf.lib as plib

        if hasattr(plib, "libcgto") and plib.libcgto not in targets:
            targets.append(plib.libcgto)
    except Exception:
        pass

    for target in targets:
        for base in _REQUIRED_INTEGRALS:
            for suffix in _SUFFIXES:
                name = base + suffix
                if hasattr(lib, name):
                    try:
                        setattr(target, name, getattr(lib, name))
                    except Exception:
                        pass


def _has_required_symbols(lib):
    return all(hasattr(lib, base + suffix)
               for base in _REQUIRED_INTEGRALS
               for suffix in ("_sph", "_optimizer"))


def load_fifth_order_libcint():
    """Load and patch the bundled extended libcint; return the CDLL or None."""
    global _LOADED, _TRIED
    if _TRIED:
        return _LOADED
    _TRIED = True
    for path in _candidate_libraries():
        try:
            if not path.exists():
                continue
            if sys.platform == "win32":
                os.add_dll_directory(str(path.parent))
            lib = ctypes.CDLL(str(path))
            if not _has_required_symbols(lib):
                continue
            _patch_pyscf(lib)
            from pyscf.gto import moleintor
            lcg = moleintor.libcgto
            if all(hasattr(lcg, base + suffix)
                   for base in _REQUIRED_INTEGRALS
                   for suffix in ("_sph", "_optimizer")):
                _LOADED = lib
                return lib
        except Exception:
            continue
    return None
