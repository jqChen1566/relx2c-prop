"""JAX differentiable X2C X/R and picture-change kernels (optional JAX dependency).

For linear symmetric molecules the direct eigenvalue derivative of the mDE
generalized eigenproblem can be singular (NaN). In that case evaluate the X/R
matrices or the X1/R1 derivatives with PySCF's analytic routines and use
`x2c_picture_change_from_xr`, which is differentiable in (x, r, ll, ss).
"""

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp


def x2c_xmatrix_jax(t, v, w, s, c):
    nao = s.shape[0]
    z = jnp.zeros_like(s)
    h = jnp.block([[v, t], [t, w * (0.25 / c ** 2) - t]])
    m = jnp.block([[s, z], [z, t * (0.5 / c ** 2)]])
    chol = jnp.linalg.cholesky(m)
    h_tilde = jnp.linalg.solve(chol, h)
    h_tilde = jnp.linalg.solve(chol, h_tilde.T).T
    h_tilde = 0.5 * (h_tilde + h_tilde.T)
    _, a_tilde = jnp.linalg.eigh(h_tilde)
    a = jnp.linalg.solve(chol.T, a_tilde)
    cl = a[:nao, nao:]
    cs = a[nao:, nao:]
    return jnp.linalg.solve(cl.T, cs.T).T


def x2c_rmatrix_jax(t, s, x, c):
    s_nesc = s + (x.T @ t @ x) * (0.5 / c ** 2)
    w_s, v_s = jnp.linalg.eigh(s)
    w_sqrt = jnp.sqrt(w_s)
    w_invsqrt = 1.0 / w_sqrt
    s_nesc_b = v_s.T @ s_nesc @ v_s
    r_mid = (w_invsqrt[:, None] * s_nesc_b) * w_invsqrt[None, :]
    w1, v1 = jnp.linalg.eigh(r_mid)
    r_mid_invsqrt = (v1 / jnp.sqrt(w1)) @ v1.T
    r = (w_invsqrt[:, None] * r_mid_invsqrt) * w_sqrt[None, :]
    return v_s @ r @ v_s.T


def x2c_picture_change_from_xr(x, r, v_ll, w_ss):
    h = v_ll + x.T @ w_ss @ x
    return r.T @ h @ r


def x2c_picture_change_jax(v_ll, w_ss, t, v, w, s, c):
    x = x2c_xmatrix_jax(t, v, w, s, c)
    r = x2c_rmatrix_jax(t, s, x, c)
    return x2c_picture_change_from_xr(x, r, v_ll, w_ss)


def vzz_component_jax(tensor):
    return (2.0 * tensor[2, 2] - tensor[0, 0] - tensor[1, 1]) / 3.0
