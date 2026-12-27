import numpy as np
import pytest

pytest.importorskip("jax")
from relx2c_prop.jax_picture_change import x2c_picture_change_from_xr


def test_from_xr_matches_manual():
    rng = np.random.default_rng(11)
    n = 6
    x = rng.standard_normal((n, n))
    r = rng.standard_normal((n, n))
    ll = rng.standard_normal((n, n))
    ss = rng.standard_normal((n, n))
    out = np.asarray(x2c_picture_change_from_xr(x, r, ll, ss))
    ref = r.T @ (ll + x.T @ ss @ x) @ r
    assert np.max(np.abs(out - ref)) < 1e-10
