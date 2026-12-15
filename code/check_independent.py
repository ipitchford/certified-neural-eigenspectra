#!/usr/bin/env python3
"""Second implementation of the band, written from the formulas in the paper, plus two checks.

1. critical values: exceedance measured with raw Gaussian matrices (no Bartlett decomposition)
2. lower, upper and global bounds on a small synthetic recording: explicit projections, full SVDs
   and bisection, compared with spectrum_band.py
3. limiting constant of the population law: quadrature of the oscillatory integral at high degree
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import gammaln, roots_legendre
from scipy.stats import beta

sys.path.insert(0, str(Path(__file__).resolve().parent))
import spectrum_band as sb  # noqa: E402
from model_spectrum import spectrum

if sys.flags.optimize:
    raise SystemExit("assertions are the checks: do not run with python -O")
OUT = Path(__file__).resolve().parents[1] / "results" / "independent.json"


def pivot(k=80, nu=1959, runs=2000):
    w, r = sb.root_quantiles(k, nu, 0.025)
    rng = np.random.default_rng(99)
    over = np.zeros(2, int)
    for _ in range(runs):
        g, h = rng.standard_normal((k, nu)), rng.standard_normal((k, nu))
        inv = np.linalg.inv(np.linalg.cholesky(h @ h.T))
        over[0] += np.linalg.norm(inv @ g, 2) ** 2 > w
        over[1] += np.linalg.norm(inv @ g[:, :k], 2) ** 2 > r
    # many fresh draws through the faster decomposition, with another seed
    fresh = 40000
    ww, rr = (np.sort(v) for v in sb.root_draws(k, nu, fresh, seed=424242))
    big = [int((ww > w).sum()), int((rr > r).sum())]
    upper = [float(beta.ppf(0.995, b + 1, fresh - b)) for b in big]
    return {"fresh_draws": fresh, "fresh_exceed_w": big[0], "fresh_exceed_r": big[1],
            "upper_99_percent_limit_on_sum_of_rates": round(sum(upper), 4),
            "k": k, "nu": nu, "w": round(w, 4), "r": round(r, 4), "runs": runs,
            "exceed_w": int(over[0]), "exceed_r": int(over[1]), "nominal_rate_each": 0.0125}


def bands():
    rng = np.random.default_rng(5)
    N, m, k = 60, 150, 8
    mix = rng.standard_normal((N, N)) * 0.1
    sig = rng.standard_normal((N, N)) @ np.diag(np.arange(1, N + 1) ** -1.0) @ rng.standard_normal((N, m))
    y1, y2 = (sig + mix @ rng.standard_normal((N, m)) for _ in range(2))
    H = lambda n: np.eye(n) - np.ones((n, n)) / n
    c = int(0.3 * m)
    A, D = (y1 + y2) / 2, (y1 - y2) / 2
    s = A[:, :c] @ H(c) @ A[:, :c].T - D[:, :c] @ H(c) @ D[:, :c].T
    val, vec = np.linalg.eigh(s)
    U = vec[:, np.argsort(-val)[:k]]
    n = m - c
    crit = sb.root_quantiles(k, n - 1, 0.025, draws=999)
    M, W = (U.T @ z[:, c:] @ H(n) @ z[:, c:].T @ U for z in (A, D))
    low = np.max([np.linalg.eigvalsh((M - (crit[0] + crit[1] / e) * W) / (1 + e))[::-1] for e in sb.EPS_GRID], 0)
    low = np.maximum(low, 0) / (m - 1)
    got_low, _ = sb.lower_band(y1, y2, k=k, critical=crit)

    def frac(x):
        a, b = 1e-12, 1.0
        for _ in range(200):
            q = (a + b) / 2
            a, b = (q, b) if q - 1 - np.log(q) > 2 * x / (m - 1) else (a, q)
        return q

    J, nu = 40, m - 1
    x = np.log((J + 1) / 0.025)
    v = np.linalg.norm(D @ H(m), 2) ** 2 / nu / frac(x)
    sv = np.linalg.svd(A @ H(m), compute_uv=False)
    part = [(np.sqrt((sv[:j] ** 2).sum() / nu) + np.sqrt(2 * x * v / nu)) ** 2 for j in range(1, J + 1)]
    up = []
    for j in range(J):
        a, b = 0.0, part[j]
        for _ in range(200):
            t = (a + b) / 2
            need = t + sum(max(low[i] if i < k else 0.0, t) for i in range(j))
            a, b = (t, b) if need <= part[j] else (a, t)
        up.append(a)
    up = np.minimum.accumulate(up)
    got_up, _ = sb.upper_band(y1, y2, kmax=J, lower=got_low)

    x = np.log(6 / 0.05)
    q = frac(x)
    cen = H(m)
    op, fr = (lambda z: np.linalg.norm(z @ cen, 2)), (lambda z: np.linalg.norm(z @ cen))
    v, t = op(D) ** 2 / nu / q, fr(D) ** 2 / nu / q
    g = np.sqrt(2 * x * v)
    Pi = lambda o, f: o * (np.sqrt(2 * t) + 2 * np.sqrt(x * v)) + f * np.sqrt(2 * v)
    rad = (Pi(op(y1), fr(y1)) + Pi(op(A) + g, fr(A) + g)) / nu
    gaps = [np.max(np.abs(low - got_low)) / low[0], np.max(np.abs(up - got_up) / up), abs(rad / sb.global_radius(y1, y2) - 1)]
    assert (low > 0).sum() >= 3 and max(gaps) < 1e-7, gaps
    return {"modes_certified_in_test_case": int((low > 0).sum()), "all_relative_gaps_below": 1e-7}


def degenerate():
    zero = np.zeros((3, 2))
    assert np.allclose(sb.split_spectrum(zero, zero), 0) and sb.global_radius(zero, zero) == 0
    rng = np.random.default_rng(8)
    y = rng.standard_normal((40, 3)) @ rng.standard_normal((3, 9))
    want = np.sort(np.linalg.eigvalsh(np.cov(y)))[::-1][:3]
    assert np.allclose(sb.split_spectrum(y, y)[:3], want)
    return "passed"


def constant(d, p, c, ell):
    """mu_ell(c) L^s / (A exp(-c^2/2)) by quadrature of eq. (osc)."""
    a, q, L = (d - 2) / 2, p + (d - 2) / 2, ell + (d - 2) / 2
    x, wx = roots_legendre(1200)
    u, wu = (x + 1) / 2, wx / 2
    lo, hi = abs(c), np.sqrt(d) + 10
    R = lo + (hi - lo) * u ** 2
    wr = wu * 2 * (hi - lo) * u * np.exp((1 - d / 2) * np.log(2) - gammaln(d / 2) + (d - 1) * np.log(R) - R ** 2 / 2)
    th = np.arccos(-c / R)
    y, wy = roots_legendre(2400)
    z, wz = (y + 1) / 2, wy / 2
    J = np.empty_like(R)
    for i, t0 in enumerate(th):
        t = t0 * (1 - z ** 2)                       # resolves the endpoint power
        h = 2 * np.sin((t0 + t) / 2) * np.sin((t0 - t) / 2)
        J[i] = np.sum(wz * 2 * t0 * z * h ** q * np.cos(L * t))
    D2 = 2 * (a * np.log(2) + gammaln(d / 2) + gammaln(p + 1) - np.log(np.pi) - gammaln(q + 1))
    mu = np.exp(D2) * np.sum(wr * R ** (2 * p) * J ** 2)
    logA = (p + d - 3) * np.log(2) + gammaln(d / 2) + gammaln(p + d / 2) + 2 * gammaln(p + 1) - 2 * np.log(np.pi)
    return float(mu * np.exp((d + 2 * p) * np.log(L) - logA + c * c / 2))


def main():
    cases = [(2, 1.0, 1.0), (3, 1.0, 0.5), (4, 1.0, -1.0), (3, 0.0, 0.7), (4, 2.0, -0.6), (3, 0.5, -1.0), (5, 1.5, -0.8)]
    con = {f"d={d}, p={p}, c={c}": round(constant(d, p, c, 400), 4) for d, p, c in cases}
    # in high dimension the oscillatory integral loses all digits to cancellation, so for p = 1
    # use the closed form in model_spectrum.py (a different formula for the same coefficient)
    for d, c in ((4, -1.0), (8, 1.0), (16, 1.0), (16, 0.5)):
        mu = spectrum(d, c, 400)[400]
        logA = (d - 2) * np.log(2) + gammaln(d / 2) + gammaln(1 + d / 2) - 2 * np.log(np.pi)
        con[f"closed form d={d}, p=1.0, c={c}"] = round(float(mu * np.exp((d + 2) * np.log(400 + (d - 2) / 2) - logA + c * c / 2)), 4)
    print(con)
    assert all(abs(v - 1) < 0.02 for v in con.values())
    res = {"pivot": pivot(), "bands": bands(), "rank_deficient_inputs": degenerate(), "population_constant_ratio_at_degree_400": con}
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
