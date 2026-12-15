#!/usr/bin/env python3
"""Exact onset of 10% agreement with the limiting law (d = 16, ReLU, zero bias).

Integer and rational arithmetic only.  With P(l) = prod_{q=0}^{8} (l-1+2q) the block of
even degree l has eigenvalue 2A/P(l)^2 and the limiting constant is C = 2A/15!^(6/5), so
the ratio R_j = t_j / (C j^(-6/5)) satisfies R_j^5 = (15! j)^6 / P(l)^10.
The proof for all ranks: put l = 186 + x; both inequalities become polynomials in x whose
coefficients are all positive.
"""
import json
import sys
from fractions import Fraction
from math import comb, factorial
from pathlib import Path

if sys.flags.optimize:
    raise SystemExit("assertions carry the proof: do not run with python -O")

F = factorial(15)
OUT = Path(__file__).resolve().parents[1] / "results" / "onset.json"


def mult(l, d=16):
    return comb(l + d - 1, d - 1) - (comb(l + d - 3, d - 1) if l >= 2 else 0)


def block(l):
    """First and last rank of even degree l (degree one occupies ranks 1..16)."""
    last = 16 + sum(mult(q) for q in range(2, l + 1, 2))
    return last - mult(l) + 1, last


def P(l):
    r = 1
    for q in range(9):
        r *= l - 1 + 2 * q
    return r


def mul(a, b):
    r = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            r[i + j] += x * y
    return r


def power(a, n):
    r = [1]
    for _ in range(n):
        r = mul(r, a)
    return r


def linear_product(shifts):
    r = [1]
    for s in shifts:
        r = mul(r, [186 + s, 1])
    return r


def add(a, b, sign=1):
    n = max(len(a), len(b))
    return [(a[i] if i < len(a) else 0) + sign * (b[i] if i < len(b) else 0) for i in range(n)]


def main():
    # polynomials in x, l = 186 + x
    p10 = power(linear_product([-1 + 2 * q for q in range(9)]), 10)
    last = add(linear_product(range(1, 16)), [15 * F])            # 15! * (last rank of block)
    first = add(linear_product(range(-1, 14)), [16 * F])          # 15! * (first rank of block)
    for l in (186, 188, 200):                                     # the polynomials are the ranks
        x = l - 186
        ev = lambda c: sum(v * x ** i for i, v in enumerate(c))
        assert ev(last) == F * block(l)[1] and ev(first) == F * block(l)[0]
    upper = add([11 ** 5 * v for v in p10], [10 ** 5 * v for v in power(last, 6)], -1)
    lower = add([10 ** 5 * v for v in power(first, 6)], [9 ** 5 * v for v in p10], -1)
    assert len(upper) == len(lower) == 91
    assert all(v > 0 for v in upper) and all(v > 0 for v in lower)
    end = block(184)[1]
    assert 10 ** 5 * (F * end) ** 6 > 11 ** 5 * P(184) ** 10      # rank just before the onset fails
    onset = block(186)[0]
    assert onset == 16 + comb(199, 15) == end + 1

    def ratio(j, l):
        return float(Fraction((F * j) ** 6, P(l) ** 10)) ** 0.2

    # onset for other tolerances (first block from which every later block passes, scanned to degree 4000)
    table = {}
    for num, den in ((1, 10), (1, 5), (1, 2)):
        bad, rank = 0, 16
        for l in range(2, 4001, 2):
            a, b = rank + 1, rank + mult(l)
            rank = b
            hi, lo = (den + num) ** 5, (den - num) ** 5
            if den ** 5 * (F * b) ** 6 > hi * P(l) ** 10 or den ** 5 * (F * a) ** 6 < lo * P(l) ** 10:
                bad = b
        table[f"{num / den:.0%}"] = f"{bad + 1:.3g}"
    res = {"onset_rank": str(onset), "last_failing_rank": str(end), "ratio_at_last_failing_rank": round(ratio(end, 184), 5),
           "blocks": {str(l): block(l) for l in (2, 4, 6)}, "ratio_first_rank_degree4": round(ratio(152, 4), 4),
           "ratio_rank_2799": round(ratio(2799, 4), 4), "onset_by_tolerance_scan_to_degree_4000": table}
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
