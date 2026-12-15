#!/usr/bin/env python3
"""What the population-level sampling theorem gives at real recording sizes (ReLU, zero bias, no noise)."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import beta, betainc, gammaincc, gammaln

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model_spectrum import multiplicity  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results" / "sampling_budget.json"


def zero_bias_blocks(d, lmax=4000):
    ell = np.arange(2, lmax + 1, 2)
    mu = np.exp(np.log(d / (16 * np.pi ** 2)) + 2 * (gammaln(d / 2) + gammaln((ell - 1) / 2) - gammaln((ell + d + 1) / 2)))
    h = np.array([float(multiplicity(int(l), d)) for l in ell])
    return np.r_[1 / (4 * d), mu], np.r_[float(d), h]


def lipschitz_envelope(D, t):
    """K_D(t): largest ridge leverage of a centred 1-Lipschitz function on S^D."""
    F = lambda w: betainc(D / 2, D / 2, w * w / 4)
    mom = lambda q, w: 2 ** q * beta((D + q) / 2, D / 2) / beta(D / 2, D / 2) * betainc((D + q) / 2, D / 2, w * w / 4)
    u = mom(1, 2.0)
    if t >= 2 * u - 2:
        return u * u / (t + 2 - u * u)
    w = brentq(lambda w: w * mom(1, w) - mom(2, w) - t, 1e-9, 2.0, xtol=1e-14)
    a = w * F(w) - mom(1, w)
    return (w - a) / a


def budget(d, n, m, lam, mu, h, tail, delta=0.01):
    """(a_N, b_m, c_m) at ridge lam; each of five events gets probability delta."""
    top = mu[0]
    eff = float(np.sum(h * mu / (mu + lam))) + tail / lam     # tail: variance in omitted degrees
    bt = top / (top + lam)
    b2 = 2 * brentq(lambda y: n * gammaincc(d / 2, y) - delta, 0.01, 500)       # P(max radius^2 > b2) <= delta
    L = min(b2 / d * eff, b2 / (d * lam))
    tau = bt * gammaincc(d / 2 + 1, b2 / 2)
    hn = np.log(8 * eff / (bt * delta))
    a = tau + np.sqrt(2 * L * bt * hn / n) + 2 * L * hn / (3 * n)
    lip = 1 + np.sqrt(d / n) + np.sqrt(2 * np.log(1 / delta) / n)
    kap = lipschitz_envelope(d - 1, lam / lip ** 2)
    hm = np.log(8 * n / delta)
    b = np.sqrt(2 * kap * hm / m) + 2 * kap * hm / (3 * m)
    c = (np.sqrt(min(n, kap)) + np.sqrt(2 * kap * np.log(1 / delta))) ** 2 / m
    return a, b, c


def main():
    res = {}
    for n, m in ((10_000, 2_800), (100_000, 100_000), (1_000_000, 1_000_000)):
        for d in (2, 4, 8, 16):
            mu, h = zero_bias_blocks(d)
            rank_end = np.cumsum(h)
            mean = np.exp(gammaln(d / 2) - gammaln((d + 1) / 2)) / (2 * np.sqrt(np.pi))
            tail = max(0.5 - d * mean ** 2 - float(np.sum(h * mu)), 0.0) + 1e-12   # total variance is 1/2 - d mean^2
            assert tail < 1e-5
            best_low = np.zeros(len(mu))
            width = np.full(len(mu), np.inf)
            for lam in np.geomspace(mu[0] * 1e-4, mu[0] * 10, 150):
                a, b, c = budget(d, n, m, lam, mu, h, tail)
                if a >= 1:
                    continue
                low = (1 - a) * max(1 - b - c, 0) * (mu + lam) - lam
                up = (1 + a) * (1 + b) * (mu + lam) - lam
                best_low = np.maximum(best_low, low)
                width = np.minimum(width, np.maximum(up - mu, mu - np.maximum(low, 0)) / mu)
            pos = rank_end[best_low > 0]
            half = rank_end[width <= 0.5]
            res[f"N={n}, m={m}, d={d}"] = {"relative_error_top": float(f"{width[0]:.3g}"),
                                           "ranks_certified_positive": int(pos.max()) if len(pos) else 0,
                                           "ranks_within_50_percent": int(half.max()) if len(half) else 0}
            print(n, m, d, res[f"N={n}, m={m}, d={d}"], flush=True)
    OUT.write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
