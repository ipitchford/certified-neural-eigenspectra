#!/usr/bin/env python3
"""Are published descriptions of these recordings inside the certified bands?

Shapes: (i) a single power law with the published weighted cvPCA exponent, ranks 11..K;
(ii) the published broken power law (early exponent, breakpoint, later exponent), ranks 1..K.
The amplitude is left free, because processing scales differ.
Parameters: recording-level estimates released by Pospisil and Pillow (2025),
github.com/dapospisil/revisit_hid_geom, commit afcd3018e4e238211c02c62b3e150674d12bd3cc.
"""
import json
from pathlib import Path

import numpy as np

RES = Path(__file__).resolve().parents[1] / "results"
TABLE = {  # recording: cvPCA exponent, early exponent, breakpoint, later exponent
    "MP033_2017-08-20": (0.987, 0.567, 22, 1.225), "MP032_2017-08-07": (1.027, 0.505, 10, 1.202),
    "MP034_2017-09-11": (0.963, 0.463, 12, 1.118), "MP031_2017-06-28": (1.032, 0.519, 16, 1.230),
    "MP032_2017-09-14": (0.976, 0.468, 10, 1.170), "MP027_2016-12-14": (1.094, 0.603, 16, 1.269),
    "MP030_2017-05-29": (1.016, 0.444, 14, 1.172)}


def inside(shape, low, up):
    return bool(np.max(low / shape) <= np.min(up / shape))


def main():
    out = {}
    for f in sorted(RES.glob("natimg2800_*.json")):
        d = json.loads(f.read_text())
        key = "_".join(f.stem.split("_")[2:])
        cv, a, b, c = TABLE[key]
        n = d["certified_modes"]
        j = np.arange(1, n + 1.0)
        low, up = np.array(d["lower"][:n]), np.array(d["upper"][:n])
        broken = np.where(j <= b, j ** -a, b ** (c - a) * j ** -c)
        out[key] = {"ranks": n, "cvpca_power_law_from_rank_11": inside(j[10:] ** -cv, low[10:], up[10:]),
                    "cvpca_power_law_from_rank_1": inside(j ** -cv, low, up), "broken_power_law_from_rank_1": inside(broken, low, up)}
    (RES / "published_shapes.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
