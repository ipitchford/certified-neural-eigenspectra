#!/usr/bin/env python3
"""Population spectrum of the spherical ReLU model (by quadrature) and its slope over a fitted window.

For p = 1 and R = |G| > |c| the harmonic coefficient of degree l >= 2 is
  u_l(R,c) = b_d R (1-c^2/R^2)^((d+1)/2) P_{l-2}^{(d+4)}(-c/R) / (d^2-1),
with P^{(n)} the Legendre polynomial of dimension n, and mu_l = E u_l(R,c)^2, R ~ chi_d.
The sum rule sum_l h_l mu_l = total variance checks the quadrature and bounds every omitted degree.
"""
import json
from math import comb
from pathlib import Path

import numpy as np
from scipy.special import betainc, gammaln, ndtr, roots_legendre

OUT = Path(__file__).resolve().parents[1] / "results" / "model_spectrum.json"


def legendre(n, lmax, t):
    """P_0..P_lmax in dimension n >= 3 at points t (normalised to 1 at t = 1)."""
    p = [np.ones_like(t), t.copy()]
    for l in range(1, lmax):
        p.append(((2 * l + n - 2) * t * p[l] - l * p[l - 1]) / (l + n - 2))
    return p


def multiplicity(l, d):
    if l == 0:
        return 1
    if d == 2:
        return 2
    return comb(l + d - 1, d - 1) - (comb(l + d - 3, d - 1) if l >= 2 else 0)


def spectrum(d, c, lmax, nodes=3000):
    """mu_1..mu_lmax for the ReLU model with bias c."""
    hi = max(np.sqrt(d), abs(c)) + 12
    lo = abs(c)
    x, w = roots_legendre(nodes)
    # substitute R = lo + (hi-lo) s^2 to resolve the threshold
    s, w = (x + 1) / 2, w / 2
    R = lo + (hi - lo) * s ** 2
    dens = np.exp((1 - d / 2) * np.log(2) - gammaln(d / 2) + (d - 1) * np.log(R) - R ** 2 / 2)
    wt = w * 2 * (hi - lo) * s * dens
    b = np.exp(gammaln(d / 2) - gammaln((d - 1) / 2)) / np.sqrt(np.pi)
    t = -c / R
    base = b * R * np.maximum(1 - t ** 2, 0) ** ((d + 1) / 2) / (d * d - 1)
    P = legendre(d + 4, max(lmax - 2, 1), t)
    mu = [0.0] * (lmax + 1)
    # degree 1: b/(d-1) R int_{t0}^1 (1-t^2)^((d-1)/2) dt
    full = np.sqrt(np.pi) * np.exp(gammaln((d + 1) / 2) - gammaln((d + 2) / 2))
    tail = full * betainc((d + 1) / 2, (d + 1) / 2, (1 - t) / 2)
    mu[1] = float(np.sum(wt * (b / (d - 1) * R * tail) ** 2))
    if c > 0:  # whole sphere active: linear response, only degree 1
        y, v = roots_legendre(200)
        r = c * (y + 1) / 2
        f = np.exp((1 - d / 2) * np.log(2) - gammaln(d / 2) + (d - 1) * np.log(r) - r ** 2 / 2)
        mu[1] += float(np.sum(v * c / 2 * f * r ** 2)) / d ** 2
    for l in range(2, lmax + 1):
        mu[l] = float(np.sum(wt * (base * P[l - 2]) ** 2))
    return mu


def total_variance(d, c):
    """Trace of the centred population covariance: E(x+c)_+^2, x ~ N(0,1), minus E u_0(R)^2."""
    x, w = roots_legendre(400)
    hi = max(np.sqrt(d), abs(c)) + 12
    cuts = [0.0, abs(c), hi] if c else [0.0, hi]
    mean2 = 0.0
    b = np.exp(gammaln(d / 2) - gammaln((d - 1) / 2)) / np.sqrt(np.pi)
    for lo, up in zip(cuts[:-1], cuts[1:]):
        s = (x + 1) / 2
        for R, wr in zip(lo + (up - lo) * s ** 2, w * (up - lo) * s):
            end = np.pi if R <= c else (0.0 if R <= -c else np.arccos(-c / R))
            th = end * s
            u0 = b * np.sum(w / 2 * end * (R * np.cos(th) + c) * np.sin(th) ** (d - 2))
            mean2 += wr * np.exp((1 - d / 2) * np.log(2) - gammaln(d / 2) + (d - 1) * np.log(R) - R * R / 2) * u0 ** 2
    return float((1 + c * c) * ndtr(c) + c * np.exp(-c * c / 2) / np.sqrt(2 * np.pi) - mean2)


def ranked(d, c, count):
    """The `count` largest eigenvalues; degrees are added until none omitted can enter the list."""
    lmax = 2
    while sum(multiplicity(l, d) for l in range(1, lmax + 1)) < 2 * count:
        lmax += 2
    trace = total_variance(d, c)
    while True:
        mu = spectrum(d, c, lmax)
        if c == 0:
            mu = [m if (l == 1 or l % 2 == 0) else 0.0 for l, m in enumerate(mu)]
        ev = np.concatenate([np.full(min(multiplicity(l, d), count), mu[l]) for l in range(1, lmax + 1)])
        ev = np.sort(ev)[::-1][:count]
        omitted = trace - sum(multiplicity(l, d) * mu[l] for l in range(1, lmax + 1))
        assert omitted > -1e-9 * trace
        if (max(omitted, 0) + 1e-12) / multiplicity(lmax + 1, d) < ev[-1]:
            return ev, mu
        lmax = int(1.3 * lmax) + 2


def slope(ev, a=11, b=500):
    """Least-squares log-log slope with weights 1/rank, so each octave counts equally."""
    j = np.arange(a, b + 1)
    return float(-np.polyfit(np.log(j), np.log(ev[a - 1:b]), 1, w=1 / np.sqrt(j))[0])


def sampled(d, c, neurons, stimuli, seed):
    assert neurons % 1000 == 0
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((stimuli, d))
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    g = np.zeros((stimuli, stimuli))
    for _ in range(neurons // 1000):
        y = np.maximum(z @ rng.standard_normal((d, 1000)) + c, 0)
        y -= y.mean(0)
        g += y @ y.T
    return np.linalg.eigvalsh(g / neurons / (stimuli - 1))[::-1]


def main():
    # check against the closed zero-bias formula
    for d in (3, 16):
        mu = spectrum(d, 0.0, 8)
        for l in (2, 4, 8):
            exact = d * np.exp(2 * (gammaln(d / 2) + gammaln((l - 1) / 2) - gammaln((l + d + 1) / 2))) / (16 * np.pi ** 2)
            assert abs(mu[l] / exact - 1) < 1e-8
        assert abs(mu[1] * 4 * d - 1) < 1e-10
    res = {}
    for d in (3, 4, 6, 8, 12, 16, 24, 32):
        row = {"limit": round(1 + 3 / (d - 1), 3)}
        for c in (0.0, 0.5, 1.0):
            s = slope(ranked(d, c, 500)[0])
            row[f"c={c}"] = {"window_slope": round(s, 2), "dimension_read_from_limit_formula": round(1 + 3 / (s - 1), 1)}
        if d in (4, 8, 16, 32):
            row["sampled 10000 x 2800, c=0"] = round(slope(sampled(d, 0.0, 10000, 2800, d)), 2)
            row["sampled 10000 x 2800, c=1"] = round(slope(sampled(d, 1.0, 10000, 2800, d)), 2)
        res[str(d)] = row
        print(d, row, flush=True)
    OUT.write_text(json.dumps({"window": [11, 500], "rows": res}, indent=1) + "\n")


if __name__ == "__main__":
    main()
