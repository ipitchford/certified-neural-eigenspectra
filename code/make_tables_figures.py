#!/usr/bin/env python3
"""Write every table (tex/tab_*.tex) and figure of the paper from results/*.json."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import model_spectrum as ms  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES, TEX, FIG = ROOT / "results", ROOT / "tex", ROOT / "figures"
load = lambda name: json.loads((RES / name).read_text())
BLUE, ORANGE, GREEN, GREY = "#2a5d9f", "#c8641b", "#3b7d4f", "#777777"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})


def table(name, caption, label, spec, head, rows, note=""):
    body = "\n".join(" & ".join(map(str, r)) + r" \\" for r in rows)
    (TEX / f"tab_{name}.tex").write_text(
        "\\begin{table}[tbp]\\centering\\small\n\\caption{" + caption + "}\\label{tab:" + label + "}\n\\setlength{\\tabcolsep}{4.2pt}\\begin{tabular}{" + spec
        + "}\\toprule\n" + head + " \\\\ \\midrule\n" + body + "\n\\bottomrule\\end{tabular}" + note + "\n\\end{table}\n")


def recordings():
    return [(f.stem, json.loads(f.read_text())) for f in sorted(RES.glob("natimg2800_*.json"))]


def short(stem):
    return " ".join(stem.split("_")[2:])


def main():
    recs = recordings()
    rng = lambda p: "--".join(f"{v:.2f}" for v in p) if p else "none"
    rows = []
    for s, d in recs:
        n = d["certified_modes"]
        dev = r"$^\dagger$" if "MP034" in s else ""
        rows.append([short(s) + dev, f"{d['neurons']:,}", f"{d['stimuli']:,}", f"{100 * d['signal_variance_fraction_single_trial']:.0f}\\%",
                     n, d["global_radius_modes"], rng(d["power_law_exponents"][f"1-{n}"]), rng(d["power_law_exponents"][f"11-{n}"])])
    table("recordings", "Certified signal dimensions in seven public recordings, at a joint failure budget of 0.05 per recording "
          "(nominal, under the assumptions of \\cref{sec:setup}). The last two columns give the exponents $s$ for which some power law $a\\,j^{-s}$ fits "
          "inside the band, over all certified ranks and from rank 11, searched from 0 to 4. $^\\dagger$Development recording: the analysis rule was fixed on it.",
          "recordings", "lrrrrrrr", r"Recording & Neurons & Images & \shortstack{Signal share\\(one trial)} & \shortstack{Dimensions\\certified} & "
          r"\shortstack{By single\\radius} & \shortstack{Exponents,\\all ranks} & \shortstack{Exponents,\\rank $\ge11$}", rows)
    rows = []
    for s, d in recs:
        g, e = d["diagnostics"], d["sensitivity_certified_modes"]
        mm, nz, pv = g["mismatched_pairs"], g["noise"], g["recorded_noise_pivot"]
        rows.append([short(s), f"{mm['any_mode_certified']}/{mm['lags']}", f"${g['lag_curve_percent_of_lag0']['1']:.1f}$\\%",
                     f"{nz['median_excess_kurtosis']:.1f}", f"{nz['energy_top_over_bottom_response_decile']:.1f}",
                     f"{pv['q95_over_gaussian_q95']:.2f}", d["certified_modes"],
                     g["certified_modes_if_critical_values_inflated_by_that_ratio"],
                     "/".join(str(e[k]) for k in ("k=40,select=0.3", "k=160,select=0.3", "k=80,select=0.5", "no spontaneous components removed"))])
    table("diagnostics", "Checks of the noise assumptions on the same recordings; each column is explained in \\cref{sec:diagnostics}. "
          "The last column gives the number of certified dimensions under four other choices: $k=40$; $k=160$; half the images used for selection; no spontaneous components removed.",
          "diagnostics", "lrrrrrrrr", r"Recording & \shortstack{False\\alarms} & \shortstack{Lag-1\\product} & \shortstack{Excess\\kurtosis} & "
          r"\shortstack{Noise\\ratio} & \shortstack{Inflation\\factor} & \shortstack{Dims} & \shortstack{Dims,\\inflated} & \shortstack{Other\\choices}", rows)
    cov = load("coverage.json")["rows"]
    rows = []
    for k, v in cov.items():
        if "lower_failures" in v:
            rows.append([k.replace("%", r"\%").replace("d.f.", "d.f.").replace("inside: ", "\\emph{Inside.} ").replace("outside: ", "\\emph{Outside.} "),
                         v["lower_failures"], v["upper_failures"], f"{v['median_modes_certified']:.0f}",
                         f"{v['median_lower_over_truth_mode1']:.2f}", f"{v['median_upper_over_truth_mode1']:.2f}"])
        else:
            rows.append([k.replace("no signal: ", "\\emph{No signal at all.} ").replace("%", r"\%"), v["runs_with_any_certified_mode"], "--", "--", "--", "--"])
    table("coverage", "Failures of the certified band in 400 synthetic recordings per row (300 neurons, 600 images, $k=30$, single-trial noise variance twice the signal variance). "
          "``Inside'' and ``outside'' refer to the assumptions. A lower failure means that at least one lower bound exceeded the true eigenvalue. The last two columns are medians of bound over truth for the largest eigenvalue.",
          "coverage", "p{7.6cm}rrrrr", r"Noise & \shortstack{Lower\\failures} & \shortstack{Upper\\failures} & \shortstack{Dims\\certified} & \shortstack{Lower/\\true $\lambda_1$} & \shortstack{Upper/\\true $\lambda_1$}", rows)
    pl = load("planning.json")
    two, spl = pl["two_repeats_by_images_and_k"], pl["fixed_presentations_k40_images_x_repeats"]
    left = [[f"{int(m):,}"] + [f"{v:.2f}" for v in r.values()] for m, r in two.items()]
    table("planning", "Planning with two repeats: the smallest single-presentation signal-to-noise ratio (signal variance over noise variance, in one direction of the selected subspace) that can be certified, "
          "by number of images and number $k$ of directions examined. Large-sample guide, see \\cref{sec:planning}.",
          "planning", "rrrrrr", r"Images & $k=10$ & $k=20$ & $k=40$ & $k=80$ & $k=160$", left)
    right = [[f"{int(t):,}"] + [f"{v:.3f}" for v in r.values()] for t, r in spl.items()]
    table("split", "The same threshold for a fixed number of presentations, divided between images and repeats ($k=40$, noise pooled over repeats as in \\cref{rem:repeats}).",
          "split", "rrrrr", r"Presentations & 2 repeats & 4 repeats & 8 repeats & 16 repeats", right)
    sl = load("model_spectrum.json")["rows"]
    rows = []
    for d, r in sl.items():
        rows.append([d, f"{r['limit']:.2f}"] + [f"{r[f'c={c}']['window_slope']:.2f}" for c in ("0.0", "0.5", "1.0")]
                    + [f"{r[k]:.2f}" if k in r else "--" for k in ("sampled 10000 x 2800, c=0", "sampled 10000 x 2800, c=1")]
                    + [f"{r['c=1.0']['dimension_read_from_limit_formula']:.1f}"])
    table("slope", "Slope fitted over ranks 11--500 in the ReLU model, against the slope of the limiting law. The first three slope columns use the infinite-population spectrum, computed by quadrature; the next two use 10,000 sampled neurons and 2,800 sampled states without noise. "
          "The last column is the dimension one would report by reading the slope at $c=1$ through the limiting formula.",
          "slope", "rrrrrrrr", r"\shortstack{True\\$d$} & \shortstack{Limit\\$1+3/(d-1)$} & $c=0$ & $c=0.5$ & $c=1$ & \shortstack{sampled\\$c=0$} & \shortstack{sampled\\$c=1$} & \shortstack{$d$ inferred\\from slope}", rows)
    sb = load("sampling_budget.json")
    rows = []
    for k, v in sb.items():
        n, m, d = (x.split("=")[1] for x in k.split(", "))
        rows.append([f"{int(n):,}", f"{int(m):,}", d, f"{100 * v['relative_error_top']:.0f}\\%", v["ranks_certified_positive"], v["ranks_within_50_percent"]])
    table("sampling", "What \\cref{prop:sampling} guarantees at zero bias without measurement noise, optimised over the ridge (a separate 95\\% statement for each ridge, so the table is a generous reading). The half-width is relative to the top eigenvalue.",
          "sampling", "rrrrrr", r"Neurons & States & $d$ & \shortstack{Half-width,\\top eigenvalue} & \shortstack{Ranks shown\\positive} & \shortstack{Ranks within\\50\%}", rows)

    # figure 1: bands
    fig, ax = plt.subplots(2, 4, figsize=(7.4, 4.1), sharex=True, sharey=True)
    ax = ax.ravel()
    for a, (s, d) in zip(ax, recs):
        n = d["certified_modes"]
        j = np.arange(1, n + 1)
        a.fill_between(j, d["lower"][:n], d["upper"][:n], color=BLUE, alpha=0.25, lw=0)
        a.plot(np.arange(1, 81), d["upper"], color=BLUE, lw=0.9)
        a.plot(j, d["lower"][:n], color=BLUE, lw=0.9)
        e = np.array(d["estimate"][:300])
        a.plot(np.arange(1, 301), np.where(e > 0, e, np.nan), color="black", lw=0.9)
        a.axhline(d["global_radius"], color=ORANGE, ls="--", lw=0.9)
        a.set(xscale="log", yscale="log", ylim=(1e-5, 0.3), xlim=(1, 300))
        a.set_title(f"{short(s)}: {n}", fontsize=8)
    for a in ax[4:7]:
        a.set_xlabel("rank")
    for a in ax[::4]:
        a.set_ylabel("eigenvalue")
    ax[3].set_xlabel("rank")
    ax[3].tick_params(labelbottom=True)
    h = [plt.Rectangle((0, 0), 1, 1, color=BLUE, alpha=0.25), plt.Line2D([], [], color="black", lw=0.9), plt.Line2D([], [], color=ORANGE, ls="--", lw=0.9)]
    ax[7].axis("off")
    ax[7].legend(h, ["certified band", "split-repeat estimate", "single error radius"], loc="center", frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "bands.pdf", metadata={"CreationDate": None})

    # figure 2: the model
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.9))
    j = np.arange(1, 3001)
    for c, col in ((0.0, BLUE), (1.0, GREEN)):
        ev, _ = ms.ranked(16, c, 3000)
        ev0 = ev[0] if c == 0 else ev0
        a.plot(j, ev / ev[0], color=col, lw=1.2, label=f"computed, bias {c:g}")
    const = 2.0 ** 18 * np.exp(2 * ms.gammaln(8) - 1.2 * ms.gammaln(16)) / np.pi ** 2
    a.plot(j, const * j ** -1.2 / ev0, color=GREY, ls="--", lw=1, label="limiting law, bias 0")
    a.axvspan(11, 500, color=ORANGE, alpha=0.1, lw=0)
    a.set(xscale="log", yscale="log", xlabel="rank", ylabel="eigenvalue / largest", ylim=(1e-5, 2))
    a.set_title("(a) 16-dimensional code", fontsize=9, loc="left")
    a.legend(frameon=False, fontsize=7.5, loc="lower left")
    ds = [int(d) for d in sl]
    b.plot(ds, [r["limit"] for r in sl.values()], color=GREY, ls="--", lw=1, label="limiting law")
    for c, col, mk in (("0.0", BLUE, "o"), ("0.5", ORANGE, "s"), ("1.0", GREEN, "^")):
        b.plot(ds, [r[f"c={c}"]["window_slope"] for r in sl.values()], color=col, marker=mk, ms=4, lw=1.1, label=f"ranks 11-500, bias {float(c):g}")
    b.set(xlabel="true latent dimension d", ylabel="slope", ylim=(1, 3.2))
    b.set_title("(b) fitted slope", fontsize=9, loc="left")
    b.legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIG / "model.pdf", metadata={"CreationDate": None})


if __name__ == "__main__":
    main()
