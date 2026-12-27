"""OH UHF-X2C full magnetic hyperfine Q_zz using relx2c_prop."""

import numpy as np
from relx2c_prop.constants import BOHR_PER_ANG
from relx2c_prop.hyperfine import build_hyperfine_operators
from relx2c_prop.response import build_uhf


def main():
    symbols = ["O", "H"]
    coords = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.97]]) * BOHR_PER_ANG
    mol, mf = build_uhf(coords, symbols, spin=1, basis="x2c-SVPall")
    ops = build_hyperfine_operators(mol, mf, atom_idx=0)
    P = mf.make_rdm1()
    Pz = P[0] - P[1]
    q_zz = float(np.real(np.einsum("ij,ji->", ops["spin_pc"][2, 2], Pz)))
    pso = float(np.real(np.einsum("ij,ji->", ops["pso_pc"][2], P[0] + P[1])))
    print(f"OH UHF-X2C full hyperfine Q_zz = {q_zz:.10e} a.u.")
    print(f"PSO contraction (real UHF density) = {pso:.3e} a.u.")
    return {"Q_zz": q_zz, "PSO": pso}


if __name__ == "__main__":
    main()
