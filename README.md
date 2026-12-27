# relx2c-prop

`relx2c-prop` is a PySCF-based Python package for relativistic exact
two-component (X2C) picture-change property operators, their nuclear
derivatives, and coupled-perturbed response methods. It focuses on electric
field gradients (EFGs) and electron--nucleus magnetic hyperfine couplings,
including spin-orbital and four-component operator lifting, analytic
nuclear gradients, geometry optimization, harmonic zero-point averaging, and
analytic Kohn--Sham response extensions.

## Features

- X2C picture-change operators for electric field gradients (EFGs) and
  magnetic hyperfine couplings (Feng et al. JCTC 2021, Eqs. 7--10), including
  the spin-dependent small-component spinor EFG operator constructed from
  `int1e_rinv_spinor` / `int1e_sprinvsp_spinor` and transformed to the
  spin-orbital basis with `T = vstack(sph2spinor_coeff(xmol))`.
- Analytic Cartesian integral kernels `int1e_iprinvip`, `int1e_ipiprinv`,
  `int1e_ipipiprinv`, `int1e_ipiprinvip`, and nuclear derivatives of the EFG
  LL block.
- Scalar (RHF/UHF-X2C), spin-orbital (GHF-X2C), and j-adapted spinor /
  four-component DHF operator lifting, including Kramers-doublet hyperfine
  tensors (Eq. 14).
- Analytic spin-orbital GHF-X2C `X1/R1`, hcore/overlap/effective-potential
  nuclear derivatives, the complete analytic GHF-X2C energy gradient, and
  static GHF CPHF responses for geometry and magnetic hyperfine perturbations.
- Nuclear derivatives of GHF-X2C picture-changed EFG Vzz and magnetic
  hyperfine operators (`dW/dR`) and orbital-relaxed property gradients
  combining `dW/dR` with CPHF density responses. The default spinor EFG path
  uses the corrected spin-dependent SS block with semi-analytic raw-spinor
  geometry finite differences (`spinor=True`, `h_geom=1e-3`); `spinor=False`
  retains the legacy spin-free analytic LL/SS path for historical comparisons.
- Fully analytic SS-block EFG origin second derivatives using an extended
  libcint build with fifth-order `rinv` derivative integrals
  (`int1e_ipipipiprinvip`, `int1e_ipiprinvipip`). A Windows x86-64 wheel
  ships the compiled library and auto-loads it through `_native.py` by
  attaching the new integral symbols to PySCF's `libcgto`; source and build
  files for other platforms are bundled under `_native/src` and `libcint5/`.
  `method="auto"` uses the fifth-order result by default and falls back to
  origin-only central differences for non-steep bases, while refusing the
  double-precision origin-FD fallback for steep bases (`max exponent >= 1e6`)
  unless explicitly overridden.
- UHF-CPHF density/spin-density response helpers used by the hybrid nuclear
  gradients.
- Analytic spin-free X2C-RKS/UKS/ROHF/ROKS `X1/R1` and
  hcore/overlap/effective-potential/XC/NLC derivatives for LDA, GGA, meta-GGA,
  and laplacian-dependent meta-GGA functionals (including PBE0, B3LYP,
  CAM-B3LYP, wB97X, wB97X-V, wB97M-V, SVWN, SCAN, TPSS, `mgga_xc_cc06`,
  `mgga_x_scanl`, hybrid laplacian functionals `hyb_mgga_xc_b94_hyb`,
  `hyb_mgga_xc_b98`, `hyb_mgga_xc_br3p86`, and `hyb_mgga_xc_edmggah`,
  custom HF/RSH laplacian combinations, and laplacian+VV10 combinations),
  with optional Becke grid coordinate/weight response and analytic VV10
  non-local correlation potential derivatives.
- Closed-shell RKS, open-shell UKS, and restricted open-shell ROHF/ROKS CPKS
  responses with XC/NLC kernels, and orbital-relaxed X2C EFG Vzz property
  gradients. `LaplacianNumInt` supplies the libxc laplacian potential and
  response path for PySCF versions that lack a six-variable laplacian path.
- Optional JAX differentiable X2C picture-change kernels.

The package depends on NumPy, SciPy, and PySCF; JAX is optional and is only
needed for `relx2c_prop.jax_picture_change`.

## Installation

```bash
git clone https://github.com/jqChen1566/relx2c-prop.git
cd relx2c-prop
python -m pip install -e . --no-deps
```

Alternatively, add `src/` to `PYTHONPATH` when working from a clone.

## Quick benchmark and examples

```bash
# Quick regression benchmark (OH, x2c-SVPall)
PYTHONPATH=src python -m relx2c_prop.benchmark

# Full benchmark including GHF-X2C vs four-component DHF comparison
PYTHONPATH=src python -m relx2c_prop.benchmark --full

# Standalone examples
PYTHONPATH=src python examples/example_oh_uhf_hyperfine.py
PYTHONPATH=src python examples/example_oh_ghf_kramers.py

# Test suite
PYTHONPATH=src python -m pytest -q
```

The quick benchmark reproduces the OH UHF-X2C full hyperfine
`Q_zz = 5.2592122662e-5 a.u.` (`x2c-SVPall`). The full benchmark additionally
compares the GHF-X2C spin-orbit/Kramers tensor with a four-component DHF
reference.

## EFG sign convention and corrected spin-dependent spinor operator

The physical EFG is `V_zz = V_zz^(nuc) - <W_el>`, where
`W_el = d^2(1/r)` is the positive-definite electron--nucleus kernel. Versions
through 0.7.0 returned `V_zz^(nuc) + <W_el>`; version 0.8.0 negates the
electronic EFG blocks so that adding `nuclear_efg_zz` gives the physical total.
The sign change was verified against DIRAC four-component DHF: for
H2S/cc-pVDZ the PySCF four-component totals and DIRAC totals agree within
1.3e-4 a.u. for all three principal components (energy difference 8.7e-5 Ha).
A legacy value `v_old` maps to `q_phys = 2*N - v_old`, where
`N = nuclear_efg_zz`.

For heavy elements the legacy `kron(I2, spatial int1e_prinvp)` lift of the
small-component EFG block is incomplete: the full four-component SS block
`c^2 <sigma.p mu | r_K^{-1} | sigma.p nu>` contains spin-dependent components.
`efg_vzz_spinor_raw_operators(xmol, atom_idx, h_origin=1e-5)` evaluates the
LL/SS origin second derivatives directly in the spinor RKB basis and transforms
them to the spin-orbital basis with the electrostatic sign of 0.8.0.
`efg_vzz_operator_value` and `efg_vzz_operator_and_derivatives` default to this
corrected operator; the legacy spin-free path remains available with
`spinor=False`.

## Module map

| Module | Contents |
|---|---|
| `relx2c_prop.integrals` | `hyperfine_raw_blocks` (`D`, `C`, `M`), `analytic_rinv_d2`, `analytic_ll_derivatives`, `analytic_ss_w`, `analytic_ss_vzz_derivative` (`method="auto"/"analytic"/"origin_fd"`), `fifth_order_ss_available`, `max_basis_exponent`, `second_origin_derivative`, `vzz_component`, `nuclear_efg_zz` |
| `relx2c_prop.picture_change` | `x2c_picture_change_even`, `x2c_picture_change_odd`, `manual_x2c_odd` |
| `relx2c_prop.efg` | Scalar and spin-orbital picture-change EFG Vzz operators |
| `relx2c_prop.hyperfine` | Scalar, spin-orbital, and four-component hyperfine operator builders; spin-orbital lifting; time-reversal matrices; adjugate; Kramers Hamiltonians and `kramers_doublet_tensor` |
| `relx2c_prop.response` | `build_uhf`, `build_rhf`, `uhf_cphf_density_response`, `uhf_cphf_spin_response`, `ghf_cphf_hessian`, `ghf_cphf_response(s)` (optional symmetric zero-mode pseudoinverse), `ghf_hyperfine_cphf_responses`, `ghf_x2c_geometry_cphf_responses`, `rks_cpks_responses` |
| `relx2c_prop.x2c_grad` | Analytic GHF-X2C `X1/R1` hcore derivatives, overlap/effective-potential derivatives, `ghf_x2c_fock_derivatives`, complete analytic `ghf_x2c_energy_gradient` |
| `relx2c_prop.rks_grad` | `spin_free_x2c_xr_derivatives`, `spin_free_overlap_derivatives`, `spin_free_two_e_potential_derivatives` (full-range and range-separated), `vnlc_potential_derivatives` (moving or fixed nlcgrid), `rks_xc_potential_derivatives` / `rks_gga_xc_potential_derivatives`, `rks_x2c_fock_derivatives`, `rks_x2c_efg_vzz_operator_and_derivatives`, `rks_x2c_cpks_efg_vzz_property_gradient` |
| `relx2c_prop.nlc_grad` | Fixed-nlcgrid analytic VV10/NLC potential derivative `vnlc_deriv1_fixed` built from PySCF libdft kernels |
| `relx2c_prop.uks_grad` | `uks_xc_potential_derivatives`, `uks_two_e_potential_derivatives`, `uks_x2c_fock_derivatives`, `uks_cpks_density_responses`, `uks_x2c_cpks_efg_vzz_property_gradient` |
| `relx2c_prop.rohf_grad` | `rohf_x2c_fock_derivatives`, `roks_x2c_fock_derivatives`, `rohf_cpks_density_responses`, `rohf_x2c_cpks_efg_vzz_property_gradient`, `roks_x2c_cpks_efg_vzz_property_gradient` |
| `relx2c_prop.laplacian_mgga` | `eval_xc_laplacian`, `LaplacianNumInt` (RKS/UKS/ROKS `nr_rks`/`nr_uks`, `cache_xc_kernel`, `nr_rks_fxc`/`nr_uks_fxc`), `is_laplacian_xc`, `apply_laplacian_mgga`, `laplacian_xc_potential_derivatives`; supports built-in and custom hybrid laplacian meta-GGAs and laplacian+VV10 combinations |
| `relx2c_prop.property_grad` | `ghf_x2c_xr_derivatives`, `picture_change_even/odd_with_derivatives`, raw spin-free and corrected spinor EFG blocks, `efg_vzz_operator_value` (default corrected spinor SS; `spinor=False` legacy), `efg_vzz_operator_and_derivatives`, `hyperfine_operator_and_derivatives`, `ghf_x2c_efg_vzz_property_gradient`, `ghf_x2c_hyperfine_property_gradients` |
| `relx2c_prop.jax_picture_change` | JAX `X/R` and `x2c_picture_change_from_xr` |
| `relx2c_prop.benchmark` | Command-line regression benchmark |

## Benchmark outputs and data availability

The `benchmarks/` directory contains compact regression outputs
(`benchmarks_quick.json`, `benchmarks_full.json`, and matching logs) generated
by `python -m relx2c_prop.benchmark`. The public repository contains the source
code, tests, examples, extended-libcint source/build files and precompiled
Windows x86-64 libraries, and these compact benchmark outputs. The full raw
calculation archive (input geometries, raw JSON/CSV/log outputs, and scripts
reproducing the manuscript tables and figures) is available from the
corresponding author on reasonable request.

## Known limitations

- Point-nucleus, finite-basis, scalar-X2C picture change; the X2C
  transformation response to the perturbation and nuclear finite-size models
  are not included in the analytic derivative chain.
- Kramers-doublet tensors use the time-reversed single-determinant pair and
  the adjugate (Slater--Condon) formula.
- With standard PySCF libcint, the SS EFG origin second derivative in `dW/dR`
  falls back to central differences in the origin coordinate only
  (`h=1e-4`) because standard libcint lacks the required fifth-order `rinv`
  integrals. The bundled extended libcint build enables the fully analytic
  path on Windows x86-64; source and build instructions are in `libcint5/` and
  `src/relx2c_prop/_native/src/`.
- `method="auto"` checks the analytic fifth-order value against
  `origin_fd(h=1e-4)` and falls back with a warning for non-steep bases if the
  relative difference exceeds 5%. For steep bases (`max exponent >= 1e6`,
  e.g. AuCl/x2c-SV(P)all or HI/x2c-SV(P)all) `analytic_ss_vzz_derivative`
  raises instead of silently using the double-precision origin-FD fallback;
  pass `method="origin_fd"` or `allow_origin_fd=True` explicitly to override.
  In `rks_x2c_efg_vzz_operator_and_derivatives`, `derivative_method="auto"`
  catches that rejection and uses a central finite difference of the scalar
  X2C `W0` operator (`h_geom=1e-4`); `"analytic"` forces the analytic path and
  `"operator_fd"` forces the fallback.
- Linear-molecule GHF-X2C reference states can have near-zero orbital Hessian
  modes from spatial/Kramers degeneracy, and broken-symmetry solutions may be
  higher-energy saddle points. `ghf_cphf_hessian` exposes the real-linear
  Hessian and `ghf_cphf_responses(..., zero_mode_cutoff=...)` provides a
  symmetric pseudoinverse.
- The analytic two-electron derivative assembly in `x2c_grad` contracts the
  dense `int2e_ip1` tensor and is intended for small and medium bases; large
  bases should use the direct `_vhf` contraction path.
- Heavy-element four-component DHF references require careful basis
  orthogonalization and retention of overlap eigenvectors; see the benchmark
  documentation and the manuscript for protocol details.
- For extreme steep uncontracted bases (exponents up to 1.5e7),
  double-precision libcint fourth- and fifth-order `rinv` quantities can
  suffer cancellation. The package auto path refuses the double-precision
  origin-FD fallback for steep bases, and a 60-digit mpmath
  Hermite--Gaussian validation/repair library is available in
  `tools/highprec_rinv.py`. The extended-libcint fifth-order sources are in
  `libcint5/`; the 60-digit evaluator is useful for reference checks of steep
  cross-shell elements and for independent validation of the extended built
  library.
- Analytic X2C-KS/UKS/ROHF/ROKS Fock and CPKS property gradients support
  closed-shell RKS, open-shell UKS, and restricted open-shell ROHF/ROKS
  references with LDA, GGA, and meta-GGA functionals, including range-separated
  GGA hybrids and VV10/non-local correlation. `grid_response=True` includes
  grid coordinate/weight response; `grid_response=False` holds the nlcgrid
  fixed at the reference geometry. `LaplacianNumInt` must be attached to a
  real scalar-X2C RKS/UKS/ROKS object before SCF (`mf._numint =
  LaplacianNumInt()` or `apply_laplacian_mgga(mf)`). The dense two-electron
  derivative tensor for QZ Fock/CPKS gradients is memory limited.
- The restricted open-shell CPKS solver assembles the orbital Hessian
  explicitly in the closed/open/virtual rotation space; a matrix-free
  iterative version for large systems remains future work.
- Linear open-shell references with near-degenerate Kohn--Sham density
  manifolds may not define a unique relaxed-gradient reference; fixed-density
  derivatives can be used for such cases.
- Numerical thresholds for X2C contracted/uncontracted bases follow PySCF
  defaults.

## License and citation

Released under the BSD 3-Clause License (see `LICENSE`). If you use this
package, please cite the accompanying manuscript and the repository:

`https://github.com/jqChen1566/relx2c-prop`
