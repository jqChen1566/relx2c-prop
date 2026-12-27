"""OH GHF-X2C spin-orbit/Kramers hyperfine tensor vs 4-component DHF."""

import numpy as np
import scipy.linalg
from pyscf import scf

from relx2c_prop.benchmark import run_full


if __name__ == "__main__":
    res = run_full()
    print("GHF-X2C vs 4c DHF (OH, x2c-SVPall)")
    for method in ("ghf_x2c", "dhf_4c"):
        r = res[method]
        print(method, "E=", r["energy"], "PSO_z=", r["expect_pso_z"],
              "spin_z=", r["expect_spin_z"], "full_z=", r["expect_full_z"])
        print("  Kramers A_zz full/pso/spin:", r["kramers"]["full"]["A_zz"],
              r["kramers"]["pso"]["A_zz"], r["kramers"]["spin"]["A_zz"])
