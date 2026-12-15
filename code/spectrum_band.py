#!/usr/bin/env python3
"""Certified bands for the signal eigenspectrum of a two-repeat recording.

Notation follows the paper.  Y1, Y2 are (neurons x stimuli) response matrices
from two repeats.  A = (Y1+Y2)/2 is the repeat average, D = (Y1-Y2)/2 the
repeat half-difference, both centred over the stimuli in use.

  lower_band   Theorem 1: lower bounds from a subspace chosen on held-out stimuli
  upper_band   Theorem 2: upper bounds from the repeat average
  global_radius  Theorem 3: one error radius for every eigenvalue (comparison method)

The guarantees assume Gaussian noise, independent across repeats and stimuli,
with one (arbitrary, unknown) noise covariance across stimuli.
"""
import numpy as np
from scipy.linalg import LinAlgError, cholesky, eigh
from scipy.optimize import brentq


def centre(y):
    return y - y.mean(axis=1, keepdims=True)


def chernoff_fraction(nu, x):
    """Root q in (0,1) of q - 1 - log q = 2x/nu."""
    target = 2.0 * x / nu
    z = brentq(lambda z: z + np.expm1(-z) - target, 0.0, 1.0 + target, xtol=1e-15)
    q = float(np.exp(-z))
    if q < 1e-200:
        raise ValueError("failure probability too small for this number of stimuli")
    return q


def _gram(y):
    return np.asarray(y.T @ y if y.shape[0] > y.shape[1] else y @ y.T, dtype=float)


def norms(y):
    """Operator and Frobenius norms."""
    g = _gram(y)
    n = len(g)
    top = eigh(g, eigvals_only=True, subset_by_index=[n - 1, n - 1])[0]
    return float(np.sqrt(top)), float(np.sqrt(np.trace(g)))


def split_spectrum(y1, y2):
    """All non-trivial eigenvalues of the split-repeat covariance, descending."""
    n, m = y1.shape
    if n <= 2 * (m - 1):
        a, d = centre((y1 + y2) / 2), centre((y1 - y2) / 2)
        ev = np.linalg.eigvalsh(np.asarray(a @ a.T, dtype=float) - np.asarray(d @ d.T, dtype=float))
        return ev[::-1] / (m - 1)
    # z = [A, D] in Helmert coordinates (mean removed); eigenvalues of z J z' are those of L' J L, z'z = L L'
    z = np.empty((n, 2 * (m - 1)), dtype=y1.dtype)
    j = np.arange(1, m)
    scale = (1 / np.sqrt(j * (j + 1.0))).astype(y1.dtype)
    for half, sign in ((0, 1), (1, -1)):
        x = (y1 + sign * y2) / 2
        block = z[:, half * (m - 1):(half + 1) * (m - 1)]
        np.cumsum(x[:, :-1], axis=1, out=block, dtype=np.float64 if y1.dtype == np.float64 else y1.dtype)
        block -= x[:, 1:] * j.astype(y1.dtype)
        block *= scale
        del x
    g = np.asarray(z.T @ z, dtype=float)
    del z
    try:
        low = cholesky(g, lower=True, check_finite=False)
    except LinAlgError:                       # rank-deficient input: use the symmetric square root
        val, vec = eigh(g)
        low = vec * np.sqrt(np.clip(val, 0, None))
    del g
    h = low[:m - 1].T @ low[:m - 1] - low[m - 1:].T @ low[m - 1:]
    del low
    return eigh(h, eigvals_only=True, overwrite_a=True, check_finite=False)[::-1] / (m - 1)


def _split_eig(y1, y2, vectors):
    """Eigen-decomposition of A A' - D D' through the 2m x 2m Gram matrix."""
    m = y1.shape[1]
    z = np.hstack([(y1 + y2) / 2, (y1 - y2) / 2])
    g = np.asarray(z.T @ z, dtype=float)
    val, q = eigh(g)
    keep = val > 1e-9 * val[-1]
    root = np.sqrt(val[keep])
    q = q[:, keep]
    sign = np.r_[np.ones(m), -np.ones(m)]
    mid = (root[:, None] * q.T) @ (sign[:, None] * q * root)
    w, v = eigh((mid + mid.T) / 2)
    w, v = w[::-1], v[:, ::-1]
    if not vectors:
        return w, None
    u = z @ (q / root @ v[:, :vectors])
    u, _ = np.linalg.qr(u)
    return w, u


def root_draws(k, nu, draws, seed=None, nu_noise=None):
    """Monte Carlo draws of the two largest-root statistics (Bartlett decomposition)."""
    if not k < nu:
        raise ValueError("need k < nu")
    nu_noise = nu if nu_noise is None else nu_noise
    rng = np.random.default_rng(seed)

    def wishart(dof):
        if dof >= k:
            t = np.tril(rng.standard_normal((k, k)), -1)
            t[np.diag_indices(k)] = np.sqrt(rng.chisquare(dof - np.arange(k)))
            return t @ t.T
        g = rng.standard_normal((k, dof))
        return g @ g.T

    top = [k - 1, k - 1]
    w, r = np.empty(draws), np.empty(draws)
    for b in range(draws):
        d, er = wishart(nu_noise), wishart(k)
        e = er + wishart(nu - k)
        w[b] = eigh(e, d, eigvals_only=True, subset_by_index=top)[0]
        r[b] = eigh(er, d, eigvals_only=True, subset_by_index=top)[0]
    return w, r


def root_quantiles(k, nu, alpha, draws=4999, seed=20261215, nu_noise=None):
    """Monte Carlo critical values (w, r) of the two largest-root statistics.

    w: largest root of (D D')^{-1} E E'          (E, D independent, k x nu, N(0,1))
    r: largest root of (D D')^{-1} E_R E_R'      (E_R the first k columns of E)
    Each is the ceil((1-alpha/2)(draws+1))-th order statistic.
    The seed is fixed so that results can be reproduced.  The exact joint guarantee needs fresh
    random draws (seed=None); with a fixed seed, check the values with independent draws, as
    check_independent.py does for the values used in the paper.
    With R > 2 repeats the noise matrix has nu_noise = (R-1) nu degrees of freedom.
    """
    w, r = root_draws(k, nu, draws, seed, nu_noise)
    idx = int(np.ceil((1 - alpha / 2) * (draws + 1))) - 1
    if idx >= draws:
        raise ValueError("too few draws for this alpha")
    return float(np.sort(w)[idx]), float(np.sort(r)[idx])


EPS_GRID = np.geomspace(0.02, 3.0, 25)


def lower_from_moments(aa, dd, w, r, divisor):
    """Lower bounds max_eps eig_j([AA' - (w + r/eps) DD'] / (1+eps)) / divisor."""
    best = None
    for eps in EPS_GRID:
        ev = np.linalg.eigvalsh((aa - (w + r / eps) * dd) / (1 + eps))[::-1]
        best = ev if best is None else np.maximum(best, ev)
    return np.maximum(best, 0.0) / divisor


def lower_band(y1, y2, k=80, select=0.3, alpha=0.025, critical=None):
    """Theorem 1.  The first `select` fraction of columns chooses the subspace."""
    m = y1.shape[1]
    ma = int(select * m)
    _, u = _split_eig(centre(y1[:, :ma]), centre(y2[:, :ma]), vectors=k)
    p1 = centre(np.asarray(u.T @ y1[:, ma:], dtype=float))
    p2 = centre(np.asarray(u.T @ y2[:, ma:], dtype=float))
    nu = m - ma - 1
    if critical is None:
        critical = root_quantiles(k, nu, alpha)
    a, d = (p1 + p2) / 2, (p1 - p2) / 2
    low = lower_from_moments(a @ a.T, d @ d.T, *critical, divisor=m - 1)
    return low, {"u": u, "p1": p1, "p2": p2, "nu": nu, "critical": critical}


def upper_band(y1, y2, kmax=500, alpha=0.025, lower=None):
    """Theorem 2.  Upper bounds for lambda_1..lambda_kmax, using `lower` if given."""
    m = y1.shape[1]
    nu = m - 1
    a, d = centre((y1 + y2) / 2), centre((y1 - y2) / 2)
    kmax = min(kmax, nu, y1.shape[0])
    x = np.log((kmax + 1) / alpha)
    v = norms(d)[0] ** 2 / (nu * chernoff_fraction(nu, x))
    ev = np.clip(np.linalg.eigvalsh(_gram(a))[::-1][:kmax], 0, None) / nu
    partial = (np.sqrt(np.cumsum(ev)) + np.sqrt(2 * x * v / nu)) ** 2
    low = np.zeros(kmax)
    if lower is not None:
        n = min(kmax, len(lower))
        low[:n] = lower[:n]
    up = np.empty(kmax)
    for j in range(kmax):
        # largest t with t + sum_{i<j} max(low_i, t) <= partial_j  (low is non-increasing)
        s, t = 0.0, partial[j] / (j + 1)
        for i in range(j):
            if low[i] <= t:
                break
            s += low[i]
            t = (partial[j] - s) / (j - i)
        up[j] = t
    return np.minimum.accumulate(up), {"v": v, "partial": partial}


def global_radius(y1, y2, delta=0.05):
    """Theorem 3: ||Chat - C|| <= radius with probability at least 1 - delta."""
    m = y1.shape[1]
    nu = m - 1
    y1, y2 = centre(y1), centre(y2)
    (aop, afr), (dop, dfr), (yop, yfr) = norms((y1 + y2) / 2), norms((y1 - y2) / 2), norms(y1)
    x = np.log(6 / delta)
    q = chernoff_fraction(nu, x)
    v, t = dop ** 2 / (nu * q), dfr ** 2 / (nu * q)
    g = np.sqrt(2 * x * v)

    def product(op, fro):
        return (op * (np.sqrt(2 * t) + np.sqrt(4 * x * v)) + fro * np.sqrt(2 * v)) / nu

    return float(product(yop, yfr) + product(aop + g, afr + g))


def power_law_set(low, up, a, b, grid=None):
    """Exponents s for which some amplitude c has low_j <= c j^-s <= up_j on ranks a..b."""
    grid = np.round(np.arange(0.0, 4.0001, 0.01), 2) if grid is None else grid
    j = np.arange(a, b + 1)
    keep = [s for s in grid if np.max(low[a - 1:b] * j ** s) <= np.min(up[a - 1:b] * j ** s)]
    return (float(min(keep)), float(max(keep))) if keep else None
