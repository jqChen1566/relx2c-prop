# Extended libcint 6.1.3: fifth-order `rinv` derivative integrals

This directory provides the source and build files for the extended libcint
6.1.3 library used by `relx2c-prop` for the fully analytic SS EFG nuclear
derivatives. It adds two integral names:

- `int1e_ipipipiprinvip` (four left + one right derivative, `comp=243`);
- `int1e_ipiprinvipip` (three left + two right derivatives, `comp=243`).

`deriv5.c` contains the generated integration code for these two names, and
`auto_intor.cl` is the corresponding libcint generator script copy. The
library is compatible with PySCF 2.13.1's libcint 6.1.3 ABI. After building,
loading the shared library with its SONAME set to `libcint.so` through
`LD_PRELOAD` makes `mol.intor(...)` resolve the two additional names directly.
Precompiled Windows x86-64 binaries and the same source/build files are also
shipped inside `src/relx2c_prop/_native/`.

## Build steps

The procedure below was verified on Linux x86-64 with PySCF 2.13.1.

```bash
# 1. Obtain libcint v6.1.3 source matching the installed PySCF
tar xzf libcint-6.1.3.tar.gz && cd libcint-6.1.3

# 2. Copy auto_intor.cl to scripts/ and generate deriv5.c in the root
#    (alternatively copy the bundled deriv5.c directly to src/autocode/)
cp /path/to/libcint5/auto_intor.cl scripts/auto_intor.cl
cd scripts
SBCL_HOME=/path/to/sbcl/lib/sbcl sbcl --script auto_intor.cl
cd ..
cp scripts/deriv5.c src/autocode/deriv5.c

# 3. Add deriv5.c to the source list in CMakeLists.txt after deriv4.c:
#    src/autocode/deriv4.c src/autocode/deriv5.c src/autocode/lresc.c

# 4. Build the shared library
mkdir -p build && cd build
cmake -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=1 -DENABLE_TEST=0 ..
make -j8
# product: build/libcint.so.6.1.3

# 5. Make PySCF's libcgto.so load the rebuilt library
cp build/libcint.so.6.1.3 /path/to/libcint-custom.so
patchelf --set-soname libcint.so /path/to/libcint-custom.so
LD_PRELOAD=/path/to/libcint-custom.so python script.py
```

The supplied helper performs the same build:

```bash
bash build_libcint5.sh /path/to/libcint-6.1.3 /path/to/libcint-custom.so
```

## Validation summary (PySCF 2.13.1, Linux x86-64)

- Uncontracted H2O/STO-3G (nao 21): analytic fifth-order derivative versus
  `origin_fd` at `h=1e-4` gives relative difference `9.1e-7`.
- Uncontracted HF/HBr/HI x2c-SV(P)all: analytic values agree with the
  `origin_fd` h-to-0 sequence; best relative differences are `1.1e-6`,
  `2.0e-6`, and `5.2e-5` at `h=1e-5`.
- Uncontracted H2O/cc-pVQZ (l through g, nao 132): best relative difference
  `1.1e-4` at `h=1e-5`, dominated by finite-difference noise.
- AuCl x2c-SV(P)all (uncontracted, maximum exponent 1.49e7): the all-z
  fifth-order component has severe double-precision cancellation (for example
  $Q_{32}$ cross element `1.996e5` versus the T31 difference `-1.212e4`).
  `relx2c_prop` with `method="auto"` detects this mismatch (relative
  difference above 5%) and warns before falling back to `origin_fd`; steep
  bases can also use explicit `method="origin_fd"`.

Standard PyPI PySCF's bundled libcint does not contain these two fifth-order
integral names, so `method="auto"` uses the analytic path when the extended
library is available and the semi-analytic origin-FD path otherwise. For
extreme steep uncontracted bases, a 60-digit mpmath Hermite--Gaussian 1/r
integral library is provided in `tools/highprec_rinv.py` for high-precision
reference evaluation.
