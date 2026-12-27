"""Command line benchmark for relx2c_prop.

Quick mode (default) reproduces the OH UHF-X2C full hyperfine Q_zz benchmark.
Full mode additionally runs the GHF-X2C spin-orbit/Kramers tensor versus the
4-component DHF comparison, which takes about 10 s on a laptop.
"""

import argparse
import json
import sys
import time

import numpy as np
import scipy.linalg
from pyscf import scf

from .constants import BOHR_PER_ANG, UT
from .efg import efg_vzz_operator_scalar_pc, efg_vzz_operator_spinorbital_pc
from .hyperfine import (
    build_hyperfine_4c_spinor,
    build_hyperfine_operators,
    build_hyperfine_spin_orbital,
    kramers_doublet_tensor,
    time_reversal_4c_matrices,
)
from .integrals import analytic_rinv_d2, hyperfine_raw_blocks, nuclear_efg_zz
from .response import build_uhf


def tr(W, dm):
    return float(np.real(np.einsum("ij,ji->", W, dm)))


def run_quick():
    t0 = time.time()
    symbols = ["O", "H"]
    coords = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.97]]) * BOHR_PER_ANG
    mol, mf = build_uhf(coords, symbols, spin=1, basis="x2c-SVPall")
    ops = build_hyperfine_operators(mol, mf, 0)
    P = mf.make_rdm1()
    Pz = P[0] - P[1]
    Ptot = P[0] + P[1]
    q_zz = tr(ops["spin_pc"][2, 2], Pz)
    q_pso = tr(ops["pso_pc"][2], Ptot)
    xmol = ops["xmol"]
    D = ops["D"]
    sym_err = float(np.max(np.abs(D + D.transpose(0, 1, 3, 2) - analytic_rinv_d2(xmol, 0))))
    # nonrel-limit contraction check
    Dm, Cm, Mm = hyperfine_raw_blocks(mol, 0)
    Tzz = (2 * analytic_rinv_d2(mol, 0)[2, 2]
           - analytic_rinv_d2(mol, 0)[0, 0] - analytic_rinv_d2(mol, 0)[1, 1]) / 3.0
    from .constants import F_PREF
    c = mol.atom_coord(0, unit="Bohr")
    ao = mol.eval_gto("GTOval", c[None, :])[0]
    q_fc = tr(np.outer(ao, ao), Pz)
    q_sd = tr(Tzz, Pz)
    raw = Dm[2, 2] + Dm[2, 2].T
    trD = Dm[0, 0] + Dm[1, 1] + Dm[2, 2]
    q_raw = tr(F_PREF * (raw - trD - trD.T), Pz)
    q_formula = F_PREF * ((8 * np.pi / 3) * q_fc + q_sd)
    return {
        "system": "OH", "basis": "x2c-SVPall", "method": "UHF-X2C full hyperfine (Feng Eq.7-10)",
        "Q_zz_pc": q_zz, "PSO_contraction_pc": q_pso,
        "D_plus_Dt_vs_analytic_rinv_d2_maxdiff": sym_err,
        "nonrel_raw_zz": q_raw, "nonrel_formula_zz": q_formula,
        "nonrel_identity_diff": q_raw - q_formula,
        "Q_fc_delta": q_fc, "Q_sd_Tzz": q_sd,
        "seconds": round(time.time() - t0, 2),
    }


def run_full():
    t0 = time.time()
    quick = run_quick()
    symbols = ["O", "H"]
    coords = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.97]]) * BOHR_PER_ANG
    mol, mfu = build_uhf(coords, symbols, spin=1, basis="x2c-SVPall")
    nao = mol.nao
    P_u = mfu.make_rdm1()
    dm0_so = scipy.linalg.block_diag(P_u[0], P_u[1])

    # GHF-X2C broken-symmetry doublet (from UHF density)
    mfg = scf.GHF(mol).x2c()
    mfg.conv_tol = 1e-10
    mfg.verbose = 0
    e_g = mfg.kernel(dm0=dm0_so)
    assert mfg.converged
    dm_g = mfg.make_rdm1()
    ghf_ops = build_hyperfine_spin_orbital(mol, mfg, 0)
    pso_pc = ghf_ops["pso_pc"]
    spin_pc = ghf_ops["spin_pc"]
    full_pc = ghf_ops["full_pc"]
    spin_tot_pc = np.stack([spin_pc[u].sum(axis=0) for u in range(3)])
    Cocc_g = mfg.mo_coeff[:, mfg.mo_occ > 0]
    Ug = np.kron(UT, np.eye(nao))
    Coccp_g = Ug @ Cocc_g.conj()
    Sg = mfg.get_ovlp()
    kr_g = {}
    for name, ops_arr in [("full", full_pc), ("pso", pso_pc), ("spin", spin_tot_pc)]:
        kr_g[name] = kramers_doublet_tensor(ops_arr, Cocc_g, Coccp_g, Sg)
    # EFG
    Wefg_g = efg_vzz_operator_spinorbital_pc(mol, mfg, 0)
    efg_g = tr(Wefg_g, dm_g) + nuclear_efg_zz(mol, 0)

    # 4c DHF broken-symmetry doublet (from projected UHF LL density)
    T, Usp, U4 = time_reversal_4c_matrices(mol)
    P_ll = T.conj().T @ dm0_so @ T
    dm0_4c = np.zeros((4 * nao, 4 * nao), dtype=complex)
    dm0_4c[:2 * nao, :2 * nao] = P_ll
    mfd = scf.DHF(mol)
    mfd.conv_tol = 1e-9
    mfd.max_cycle = 80
    mfd.verbose = 0
    e_d = mfd.kernel(dm0=dm0_4c)
    assert mfd.converged
    dm_d = mfd.make_rdm1()
    hf4 = build_hyperfine_4c_spinor(mol, 0)
    Cocc_d = mfd.mo_coeff[:, mfd.mo_occ > 0]
    Coccp_d = U4 @ Cocc_d.conj()
    S4 = mfd.get_ovlp()
    kr_d = {}
    for name in ["full", "pso", "spin"]:
        kr_d[name] = kramers_doublet_tensor(hf4[f"O4_{name}"], Cocc_d, Coccp_d, S4)

    def exp4(O):
        return float(np.real(np.einsum("ij,ji->", O, dm_d)))

    def expk(kr):
        return {name: {"A_zz": float(kr[name]["A"][2, 2]),
                       "transverse_trace": float(kr[name]["A"][0, 0] + kr[name]["A"][1, 1]),
                       "transverse_eigs": np.sort(np.linalg.eigvalsh(kr[name]["A"][:2, :2])).tolist()}
                for name in ["full", "pso", "spin"]}

    return {
        "quick": quick,
        "ghf_x2c": {
            "energy": float(e_g),
            "expect_pso_z": tr(pso_pc[2], dm_g),
            "expect_spin_z": tr(spin_tot_pc[2], dm_g),
            "expect_full_z": tr(full_pc[2], dm_g),
            "efg_vzz_total": float(efg_g),
            "kramers": expk(kr_g),
            "kramers_overlap_det_abs": kr_g["full"]["info"]["det_abs"],
        },
        "dhf_4c": {
            "energy": float(e_d),
            "expect_pso_z": exp4(hf4["O4_pso"][2]),
            "expect_spin_z": exp4(hf4["O4_spin"][2]),
            "expect_full_z": exp4(hf4["O4_full"][2]),
            "kramers": expk(kr_d),
            "kramers_overlap_det_abs": kr_d["full"]["info"]["det_abs"],
        },
        "seconds": round(time.time() - t0, 2),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="relx2c_prop OH benchmark")
    parser.add_argument("--full", action="store_true", help="also run GHF-X2C vs 4c DHF comparison")
    parser.add_argument("--json", metavar="PATH", help="write JSON results to PATH")
    args = parser.parse_args(argv)
    res = run_full() if args.full else run_quick()
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
