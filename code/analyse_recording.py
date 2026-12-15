#!/usr/bin/env python3
"""Apply the certified band and its diagnostics to one public recording.

usage: analyse_recording.py natimg2800_<mouse>_<date>.mat out.json
Data: Stringer et al., figshare, doi:10.25378/janelia.6845348 (CC BY-NC 4.0; not redistributed here).

Rules fixed on the 2017-09-11 recording of mouse MP034 before the other six were analysed:
first 30% of presentations choose the subspace, k = 80, joint failure budget 0.05
(0.025 lower, 0.025 upper), z-scoring by spontaneous activity, 32 spontaneous
components removed.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.linalg import eigh

sys.path.insert(0, str(Path(__file__).resolve().parent))
import spectrum_band as sb


def sig(x, n=5):
    if isinstance(x, (list, tuple, np.ndarray)):
        return [sig(v, n) for v in x]
    return float(f"{float(x):.{n}g}")


def load(path, components):
    """z-score by spontaneous activity, remove components, pair the two repeats."""
    d = loadmat(path, variable_names=["stim"])["stim"][0, 0]
    spont, resp = d["spont"].astype(np.float32), d["resp"].astype(np.float32)
    ident = d["istim"].ravel().astype(int)
    sd = spont.std(0)
    use = sd > 1e-3
    mu = spont.mean(0)
    spont, resp = ((spont - mu) / sd.clip(1e-3))[:, use], ((resp - mu) / sd.clip(1e-3))[:, use]
    t = spont.shape[0]
    if components:
        val, vec = eigh(np.asarray(spont @ spont.T, dtype=float), subset_by_index=[t - components, t - 1])
        v, _ = np.linalg.qr((spont.T @ vec / np.sqrt(val)).astype(np.float32))
        resp -= (resp @ v) @ v.T
    first, second = [], []
    for s in range(1, 2801):
        k = np.flatnonzero(ident == s)
        if len(k) >= 2:
            first.append(k[0])
            second.append(k[1])
    first, second = np.array(first), np.array(second)
    order = np.argsort(first)
    first, second = first[order], second[order]
    y = resp / np.sqrt(resp.shape[1])
    info = {"neurons": int(use.sum()), "stimuli": int(len(first)), "spontaneous_samples": int(t),
            "same_order_in_both_repeats": bool(np.all(np.diff(second) > 0)),
            "presentation_gap": [int((second - first).min()), int((second - first).max())]}
    return y[first].T, y[second].T, info


def moments(p1, p2):
    a, d = sb.centre(p1 + p2) / 2, sb.centre(p1 - p2) / 2
    return a @ a.T, d @ d.T


def top_root(a, d):
    n = len(a)
    return float(eigh(a, d, eigvals_only=True, subset_by_index=[n - 1, n - 1])[0])


def diagnostics(p1, p2, critical, draws=400):
    k, n = p1.shape
    w, r = critical
    rng = np.random.default_rng(7)
    out = {}
    # 1. mismatched repeats: no common signal, real noise.  Lags 30 .. n-30.
    lags = np.unique(np.linspace(30, n - 30, 200).astype(int))
    roots, false = [], 0
    for h in lags:
        aa, dd = moments(p1, np.roll(p2, -h, axis=1))
        roots.append(top_root(aa, dd))
        false += bool((sb.lower_from_moments(aa, dd, w, r, n) > 0).any())
    out["mismatched_pairs"] = {"lags": int(len(lags)), "any_mode_certified": int(false),
                               "root_exceeds_w": int(np.sum(np.array(roots) > w)),
                               "median_root_over_w": sig(np.median(roots) / w)}
    # 2. cross-repeat product against presentation lag, relative to lag 0
    c1, c2 = sb.centre(p1), sb.centre(p2)
    tr = lambda h: float(np.sum(c1[:, :n - h] * c2[:, h:]) + np.sum(c1[:, h:] * c2[:, :n - h])) / (2 * (n - h))
    base = np.array([tr(h) for h in range(200, 700)])
    zero = float(np.sum(c1 * c2)) / n
    out["lag_curve_percent_of_lag0"] = {str(h): sig(100 * tr(h) / zero, 3) for h in (1, 2, 3, 5, 10, 20, 50)}
    out["lag_baseline_percent"] = {"mean": sig(100 * base.mean() / zero, 3), "sd": sig(100 * base.std() / zero, 3)}
    # 3. shape and evenness of the noise contrast, in noise-whitened coordinates
    d = sb.centre((p1 - p2) / 2)
    val, vec = np.linalg.eigh(d @ d.T / n)
    z = (vec / np.sqrt(val)).T @ d
    energy = (z ** 2).sum(0)
    size = (sb.centre((p1 + p2) / 2) ** 2).sum(0)
    dec = np.argsort(size)
    t = n // 10
    out["noise"] = {"median_excess_kurtosis": sig(np.median((z ** 4).mean(1) - 3), 3),
                    "max_excess_kurtosis": sig(np.max((z ** 4).mean(1) - 3), 3),
                    "energy_top_over_bottom_response_decile": sig(energy[dec[-t:]].mean() / energy[dec[:t]].mean(), 3),
                    "lag1_correlation": sig(np.sum(z[:, 1:] * z[:, :-1]) / (n * k), 3),
                    "energy_cv": sig(energy.std() / energy.mean(), 3)}
    # 4. surrogate pivot built from recorded noise.  Neighbours in response size supply two
    #    noise columns, given random signs; their sum and difference play E and D, as in
    #    (e1 + e2)/2 and (e1 - e2)/2.
    pairs = dec[: 2 * (n // 2)].reshape(-1, 2)
    w2, r2 = sb.root_quantiles(k, len(pairs) - 1, 0.1, draws=1999, seed=3)
    q = []
    for _ in range(draws):
        s = rng.choice([-1.0, 1.0], size=(2, len(pairs)))
        x1, x2 = z[:, pairs[:, 0]] * s[0], z[:, pairs[:, 1]] * s[1]
        e_, d_ = sb.centre(x1 + x2), sb.centre(x1 - x2)
        q.append(top_root(e_ @ e_.T, d_ @ d_.T))
    ratio = float(np.quantile(q, 0.95) / w2)
    out["recorded_noise_pivot"] = {"nominal_exceedance": 0.05, "observed_exceedance": sig(np.mean(np.array(q) > w2), 3),
                                   "q95_over_gaussian_q95": sig(ratio, 4)}
    aa, dd = moments(p1, p2)
    f = max(ratio, 1.0)
    out["certified_modes_if_critical_values_inflated_by_that_ratio"] = int(
        (sb.lower_from_moments(aa, dd, w * f, r * f, n) > 0).sum())
    return out


def band(y1, y2, critical, k=80, select=0.3):
    low, info = sb.lower_band(y1, y2, k=k, select=select, critical=critical)
    return low, info


def main(path, out):
    res = {"file": Path(path).name, "rule": {"k": 80, "select": 0.3, "joint_delta": 0.05}}
    y1, y2, info = load(path, 32)
    res.update(info)
    m = y1.shape[1]
    nu = m - int(0.3 * m) - 1
    crit = sb.root_quantiles(80, nu, 0.025)
    low, li = band(y1, y2, crit)
    up, ui = sb.upper_band(y1, y2, lower=low)
    est = sb.split_spectrum(y1, y2)
    cert = int((low > 0).sum())
    rad = sb.global_radius(y1, y2)
    sigvar = float(est.sum())
    noise = float(np.sum(sb.centre((y1 - y2) / 2) ** 2) / (m - 1) * 2)
    res.update({"critical": sig(crit), "certified_modes": cert, "lower": sig(low[:80]), "upper": sig(up[:80]),
                "estimate": sig(est[:500]), "estimate_negative_end": sig(est[est < 0][-5:]),
                "signal_variance_fraction_single_trial": sig(sigvar / (sigvar + noise)),
                "signal_trace": sig(sigvar), "global_radius": sig(rad), "global_radius_modes": int((est > rad).sum()),
                "power_law_exponents": {f"1-{cert}": sb.power_law_set(low, up, 1, cert),
                                        f"11-{cert}": sb.power_law_set(low, up, 11, cert)}})
    res["diagnostics"] = diagnostics(li["p1"], li["p2"], crit)
    sens = {}
    for k, s in ((40, 0.3), (160, 0.3), (80, 0.5)):
        n2 = m - int(s * m) - 1
        c = sb.root_quantiles(k, n2, 0.025, draws=1999)
        sens[f"k={k},select={s}"] = int((band(y1, y2, c, k, s)[0] > 0).sum())
    del y1, y2, li, est
    y1, y2, _ = load(path, 0)
    low0, li0 = band(y1, y2, crit)
    sens["no spontaneous components removed"] = int((low0 > 0).sum())
    res["sensitivity_certified_modes"] = sens
    res["no_removal_lag_curve"] = diagnostics(li0["p1"], li0["p2"], crit, draws=50)["lag_curve_percent_of_lag0"]
    Path(out).write_text(json.dumps(res, indent=1) + "\n")
    print(res["file"], "certified", cert, "| global radius certifies", res["global_radius_modes"], "|", sens)
    print(json.dumps(res["diagnostics"], indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
