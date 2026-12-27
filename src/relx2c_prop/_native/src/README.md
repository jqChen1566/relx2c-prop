# Extended libcint 6.1.3: fifth-order `rinv` derivative integrals

This directory contains the source and build files bundled with the
`relx2c-prop` Windows wheel for the fully analytic SS EFG derivatives. The
same files are provided at the repository root under `libcint5/`, where the
full build instructions and validation summary are given.

Added libcint integral names:

- `int1e_ipipipiprinvip` (four left + one right derivative, `comp=243`);
- `int1e_ipiprinvipip` (three left + two right derivatives, `comp=243`).

`deriv5.c` is the generated integration code; `auto_intor.cl` is the matching
libcint generator script. On Windows x86-64 the precompiled DLLs in
`../win_amd64/` are loaded automatically by `relx2c_prop._native` and the new
integral symbols are attached to PySCF's `libcgto` module. On other platforms,
follow the build steps in `libcint5/README.md` and set `RELX2C_LIBCINT5` to
the resulting shared library path.
