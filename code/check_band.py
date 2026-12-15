#!/usr/bin/env python3
"""Coverage of the certified band on synthetic recordings, inside and outside its assumptions.

300 neurons, 600 stimuli, two repeats, k = 30, joint failure budget 0.05, 400 runs a row.
A run fails if any bound is on the wrong side of the true eigenvalue of the presented list.
"""
import json
import sys
from pathlib import Path

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import spectrum_band as sb  # noqa: E402

N, M, K, RUNS = 300, 600, 30, 400
OUT = Path(__file__).resolve().parents[1] / "results" / "coverage.json"


def sig(x, n=4):
    return float(f"{float(x):.{n}g}")


def main():
    rng = np.random.default_rng(20261215)
    basis = np.linalg.qr(rng.standard_normal((N, N)))[0]
    scale = np.arange(1, N + 1) ** -0.5
    signal = basis @ (scale[:, None] * rng.standard_normal((N, M)))
    signal /= np.sqrt((sb.centre(signal) ** 2).sum() / (M - 1))
    truth = np.linalg.eigvalsh(np.cov(signal))[::-1]
    iso = np.ones(N) / np.sqrt(N)
    other = np.linalg.qr(rng.standard_normal((N, N)))[0]
    shared = np.sqrt(0.7 / N + 0.3 * np.arange(1, N + 1) ** -1.0 / np.sum(1.0 / np.arange(1, N + 1)))
    rank1 = np.zeros(N)
    rank1[0] = 1.0
    drive = np.sqrt((signal ** 2).sum(0))
    drive /= np.sqrt((drive ** 2).mean())
    logn = np.exp(rng.standard_normal(M))
    logn /= np.sqrt((logn ** 2).mean())
    outlier = np.ones(M)
    outlier[-1] = 100.0
    walk = np.sin(2 * np.pi * np.arange(M) / M * 3)

    def ar(z, rho):
        x = z.copy()
        for j in range(1, M):
            x[:, j] = rho * x[:, j - 1] + np.sqrt(1 - rho ** 2) * z[:, j]
        return x

    gauss = lambda: rng.standard_normal((N, M))
    rows = {
        "inside: equal independent noise": (other * iso, gauss, 1, 0),
        "inside: 30% of noise shared across neurons": (other * shared, gauss, 1, 0),
        "inside: noise aligned with the signal": (basis * (scale / np.sqrt((scale ** 2).sum())), gauss, 1, 0),
        "inside: one noise direction only": (other * rank1, gauss, 1, 0),
        "outside: heavy-tailed noise (t, 5 d.f.)": (other * iso, lambda: rng.standard_t(5, (N, M)) / np.sqrt(5 / 3), 1, 0),
        "outside: noise s.d. proportional to response": (other * shared, gauss, drive, 0),
        "outside: lognormal noise level per stimulus": (other * shared, gauss, logn, 0),
        "outside: one stimulus with 100 times the noise s.d.": (other * shared, gauss, outlier, 0),
        "outside: correlation 0.5 between successive stimuli": (other * shared, lambda: ar(gauss(), 0.5), 1, 0),
        "outside: correlation 0.9 between successive stimuli": (other * shared, lambda: ar(gauss(), 0.9), 1, 0),
        "outside: slow component common to both repeats (5% of signal)": (other * shared, gauss, 1, 0.05),
        "outside: slow component common to both repeats (50% of signal)": (other * shared, gauss, 1, 0.5),
    }
    nu = M - int(0.3 * M) - 1
    crit = sb.root_quantiles(K, nu, 0.025)
    res = {"design": {"neurons": N, "stimuli": M, "k": K, "runs": RUNS, "noise_to_signal_single_trial": 2.0,
                      "joint_delta": 0.05}, "critical": [sig(c) for c in crit], "rows": {}}
    for name, (factor, draw, col, common) in rows.items():
        bad_low = bad_up = 0
        count, ratio_low, ratio_up, false = [], [], [], 0
        slow = np.sqrt(common) * np.sqrt(2) * np.outer(other[:, 5], walk)
        for _ in range(RUNS):
            y = [signal + slow + np.sqrt(2.0) * (factor @ draw()) * col for _ in range(2)]
            low, _ = sb.lower_band(y[0], y[1], k=K, critical=crit)
            up, _ = sb.upper_band(y[0], y[1], kmax=100, lower=low)
            bad_low += bool((low > truth[:K] * (1 + 1e-9)).any())
            bad_up += bool((up < truth[:100] * (1 - 1e-9)).any())
            count.append((low > 0).sum())
            ratio_low.append(low[0] / truth[0])
            ratio_up.append(up[0] / truth[0])
        res["rows"][name] = {"lower_failures": bad_low, "upper_failures": bad_up,
                             "median_modes_certified": sig(np.median(count)),
                             "median_lower_over_truth_mode1": sig(np.median(ratio_low)),
                             "median_upper_over_truth_mode1": sig(np.median(ratio_up))}
        print(name, res["rows"][name], flush=True)
    # no signal at all: any certified mode is a false positive
    for name, factor in (("equal independent noise", other * iso), ("30% shared noise", other * shared)):
        false = 0
        for _ in range(RUNS):
            y = [factor @ gauss() for _ in range(2)]
            false += bool((sb.lower_band(y[0], y[1], k=K, critical=crit)[0] > 0).any())
        res["rows"]["no signal: " + name] = {"runs_with_any_certified_mode": false}
        print("no signal:", name, false, flush=True)
    OUT.write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
