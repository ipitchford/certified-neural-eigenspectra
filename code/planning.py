#!/usr/bin/env python3
"""Planning table: how strong must a signal direction be to be certified?

R repeats of m images.  In one direction let rho = (signal variance over images) /
(noise variance of ONE presentation).  For large samples the averaged moment is
proportional to rho + 1/R and the noise moment to (R-1)/R, so the lower bound of
Theorem 1 with eps = 3 (the largest grid value) is positive once
        rho > ((w + r/3)(R-1) - 1) / R .
First table: two repeats, by images and k.  Second table: a fixed number of presentations
split between images and repeats, k = 40.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import spectrum_band as sb  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results" / "planning.json"


def threshold(m, repeats, k, draws=999):
    nu = m - int(0.3 * m) - 1
    w, r = sb.root_quantiles(k, nu, 0.025, draws=draws, nu_noise=(repeats - 1) * nu)
    return round(((w + r / 3) * (repeats - 1) - 1) / repeats, 3)


def main():
    two = {str(m): {str(k): threshold(m, 2, k) for k in (10, 20, 40, 80, 160)}
           for m in (700, 1400, 2800, 5600, 11200, 22400)}
    split = {str(total): {f"{total // r} x {r}": threshold(total // r, r, 40) for r in (2, 4, 8, 16)}
             for total in (2800, 5600, 11200, 22400)}
    res = {"two_repeats_by_images_and_k": two, "fixed_presentations_k40_images_x_repeats": split}
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
