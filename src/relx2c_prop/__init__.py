"""relx2c_prop: relativistic X2C picture-change property kernels and response methods.

The package provides reusable numerical kernels for:

- scalar spatial integrals for X2C EFG and magnetic hyperfine operators;
- X2C picture-change wrappers for even and odd (including spin-dependent) operators;
- spin-orbital (GHF-X2C) and j-adapted spinor / 4-component DHF operator lifting;
- Kramers-doublet hyperfine tensor utilities (Feng et al. Eq. 14);
- analytic spin-orbital GHF-X2C X1/R1, hcore/overlap/veff derivatives, complete
  analytic GHF-X2C energy gradient, and static CPHF responses;
- analytic nuclear derivatives of GHF-X2C picture-changed EFG/hyperfine
  operators and orbital-relaxed property gradients;
- UHF-CPHF spin-density response and hybrid gradient helpers;
- analytic spin-free X2C-RKS/UKS/ROHF/ROKS hcore/overlap/veff/XC/NLC
  derivatives (LDA/GGA/MGGA, laplacian-dependent meta-GGAs including built-in
  hybrid laplacian meta-GGAs and custom HF/RSH linear combinations,
  range-separated hybrids, VV10 non-local correlation and laplacian+VV10
  combinations, with optional Becke grid response), closed-shell RKS,
  unrestricted UKS and restricted open-shell ROHF/ROKS CPKS responses with
  XC/NLC kernels, and orbital-relaxed X2C EFG Vzz property gradients;
- JAX differentiable X2C picture-change kernels (optional JAX dependency).
"""

__version__ = "0.16.0"

from .constants import BOHR_PER_ANG, F_PREF, PAULI, I2, UT
from .integrals import (
    analytic_rinv_d2,
    analytic_ll_derivatives,
    analytic_ss_w,
    analytic_ss_vzz_derivative,
    fifth_order_ss_available,
    max_basis_exponent,
    hyperfine_raw_blocks,
    nuclear_efg_zz,
    second_origin_derivative,
    vzz_component,
)
from .picture_change import (
    manual_x2c_odd,
    x2c_picture_change_even,
    x2c_picture_change_odd,
)
from .response import (
    ghf_cphf_hessian,
    ghf_cphf_response,
    ghf_cphf_responses,
    ghf_hyperfine_cphf_responses,
    ghf_x2c_geometry_cphf_responses,
    rks_cpks_responses,
    uhf_cphf_density_response,
    uhf_cphf_spin_response,
)
from .rks_grad import (
    rks_gga_xc_potential_derivatives,
    rks_xc_potential_derivatives,
    rks_x2c_cpks_efg_vzz_property_gradient,
    rks_x2c_efg_vzz_operator_and_derivatives,
    rks_x2c_fock_derivatives,
    spin_free_overlap_derivatives,
    spin_free_two_e_potential_derivatives,
    spin_free_x2c_xr_derivatives,
    vnlc_potential_derivatives,
)
from .uks_grad import (
    uks_cpks_density_responses,
    uks_two_e_potential_derivatives,
    uks_x2c_cpks_efg_vzz_property_gradient,
    uks_x2c_fock_derivatives,
    uks_xc_potential_derivatives,
)
from .rohf_grad import (
    rohf_cpks_density_responses,
    rohf_x2c_cpks_efg_vzz_property_gradient,
    rohf_x2c_fock_derivatives,
    roks_x2c_cpks_efg_vzz_property_gradient,
    roks_x2c_fock_derivatives,
)
from .laplacian_mgga import (
    LaplacianNumInt,
    apply_laplacian_mgga,
    eval_xc_laplacian,
    is_laplacian_xc,
    laplacian_xc_potential_derivatives,
)
from .x2c_grad import (
    constituent_derivatives,
    constituent_matrices,
    ghf_veff_derivatives,
    ghf_x2c_energy_gradient,
    ghf_x2c_fock_derivatives,
    ghf_x2c_hcore_derivatives,
    ghf_x2c_overlap_derivatives,
)
from .property_grad import (
    efg_vzz_operator_and_derivatives,
    efg_vzz_operator_value,
    efg_vzz_raw_operators,
    efg_vzz_raw_operators_and_derivatives,
    efg_vzz_spinor_operator_value,
    efg_vzz_spinor_raw_operators,
    ghf_x2c_efg_vzz_property_gradient,
    ghf_x2c_hyperfine_property_gradients,
    ghf_x2c_xr_derivatives,
    hyperfine_operator_and_derivatives,
    hyperfine_operator_value,
    hyperfine_raw_blocks_and_derivatives,
    hyperfine_raw_derivatives,
    nuclear_efg_vzz_derivatives,
    orbital_relaxed_property_gradient,
    picture_change_even_with_derivatives,
    picture_change_odd_with_derivatives,
)
from .hyperfine import (
    SpinOrbitalOps,
    adjugate,
    build_hyperfine_operators,
    build_hyperfine_4c_spinor,
    kramers_doublet_tensor,
    kramers_hamiltonians,
    spin_orbital_ops,
    spinor_ops_from_mol,
    time_reversal_4c_matrices,
)

__all__ = [
    "__version__",
    "BOHR_PER_ANG", "F_PREF", "PAULI", "I2", "UT",
    "analytic_rinv_d2", "analytic_ll_derivatives", "analytic_ss_w", "analytic_ss_vzz_derivative", "fifth_order_ss_available",
    "max_basis_exponent", "hyperfine_raw_blocks",
    "nuclear_efg_zz", "second_origin_derivative", "vzz_component",
    "manual_x2c_odd", "x2c_picture_change_even", "x2c_picture_change_odd",
    "SpinOrbitalOps", "adjugate", "build_hyperfine_operators",
    "build_hyperfine_4c_spinor", "kramers_doublet_tensor",
    "kramers_hamiltonians", "spin_orbital_ops", "spinor_ops_from_mol",
    "time_reversal_4c_matrices",
    "ghf_cphf_hessian", "ghf_cphf_response", "ghf_cphf_responses",
    "ghf_hyperfine_cphf_responses",
    "ghf_x2c_geometry_cphf_responses",
    "rks_cpks_responses",
    "rks_gga_xc_potential_derivatives",
    "rks_xc_potential_derivatives",
    "rks_x2c_cpks_efg_vzz_property_gradient",
    "rks_x2c_efg_vzz_operator_and_derivatives",
    "rks_x2c_fock_derivatives",
    "spin_free_overlap_derivatives",
    "spin_free_two_e_potential_derivatives",
    "spin_free_x2c_xr_derivatives",
    "vnlc_potential_derivatives",
    "uks_cpks_density_responses",
    "uks_two_e_potential_derivatives",
    "uks_x2c_cpks_efg_vzz_property_gradient",
    "uks_x2c_fock_derivatives",
    "uks_xc_potential_derivatives",
    "rohf_cpks_density_responses",
    "rohf_x2c_cpks_efg_vzz_property_gradient",
    "rohf_x2c_fock_derivatives",
    "roks_x2c_cpks_efg_vzz_property_gradient",
    "roks_x2c_fock_derivatives",
    "LaplacianNumInt",
    "apply_laplacian_mgga",
    "eval_xc_laplacian",
    "is_laplacian_xc",
    "laplacian_xc_potential_derivatives",
    "constituent_derivatives", "constituent_matrices",
    "ghf_veff_derivatives", "ghf_x2c_energy_gradient",
    "ghf_x2c_fock_derivatives", "ghf_x2c_hcore_derivatives",
    "ghf_x2c_overlap_derivatives",
    "efg_vzz_operator_and_derivatives", "efg_vzz_operator_value",
    "efg_vzz_raw_operators", "efg_vzz_raw_operators_and_derivatives",
    "efg_vzz_spinor_operator_value", "efg_vzz_spinor_raw_operators",
    "ghf_x2c_efg_vzz_property_gradient",
    "ghf_x2c_hyperfine_property_gradients", "ghf_x2c_xr_derivatives",
    "hyperfine_operator_and_derivatives", "hyperfine_operator_value",
    "hyperfine_raw_blocks_and_derivatives", "hyperfine_raw_derivatives",
    "nuclear_efg_vzz_derivatives", "orbital_relaxed_property_gradient",
    "picture_change_even_with_derivatives",
    "picture_change_odd_with_derivatives",
]

from ._native import load_fifth_order_libcint as _load_fifth_order_libcint
_load_fifth_order_libcint()
