# How many signal dimensions can two repeats certify?

Version 0.1.0-candidate. DOI [10.5281/zenodo.25244384](https://doi.org/10.5281/zenodo.25244384) (all versions: [10.5281/zenodo.25244383](https://doi.org/10.5281/zenodo.25244383)). Repository https://github.com/ipitchford/certified-neural-eigenspectra. Page https://evidencepress.org/releases/certified-neural-eigenspectra/

Confidence bands for neural eigenspectra, and why a fitted slope need not reveal latent dimension.

**In plain English.** Neuroscientists show an animal the same images twice and ask how many independent patterns of response are real rather than noise. This package gives a method that answers "at least this many", with a stated failure probability, and applies it to seven public recordings of mouse visual cortex. It also shows, in a model that can be solved exactly, that the slope of the eigenspectrum over the ranks people fit can be far from the theoretical value that links slope to dimension.

Read `manuscript.pdf`. The guarantee assumes Gaussian noise that is independent across presentations and has one covariance matrix; real recordings depart from this, and the paper reports by how much. Not peer reviewed. Proofs are not formalised in a proof assistant. Prepared with substantial AI assistance.

## Use it on your own recording

```python
import sys; sys.path.insert(0, "code")
import spectrum_band as sb
# y1, y2: neurons x images arrays, same image order, one per repeat
low, info = sb.lower_band(y1, y2, k=80, select=0.3, alpha=0.025)
up, _ = sb.upper_band(y1, y2, alpha=0.025, lower=low)
print((low > 0).sum(), "signal dimensions certified")
```

Fix `k`, `select` and `alpha` before looking at the result. Columns should be in presentation order or in an order chosen without looking at the responses.

## Reproduce the numbers

Run from this folder with [uv](https://docs.astral.sh/uv/) (any Python 3.12 with numpy 2.5.5, scipy 1.18.1 and matplotlib 3.11.2 will do):

```sh
export OMP_NUM_THREADS=1
RUN="uv run --no-project --python 3.12 --with numpy==2.5.5 --with scipy==1.18.1 --with matplotlib==3.11.2 python3 -I -B"
$RUN code/onset.py                 # exact onset, Proposition on the 10% rank
$RUN code/check_independent.py     # second implementation, critical values, limiting constant
$RUN code/planning.py              # planning tables
$RUN code/sampling_budget.py       # population-to-recording table
$RUN code/model_spectrum.py        # slopes over ranks 11-500
$RUN code/check_band.py            # failures on synthetic recordings
$RUN code/published_shapes.py      # published spectral shapes against the bands
$RUN code/make_tables_figures.py   # every table and figure
pdflatex manuscript.tex            # three times
```

In `zsh`, write `${=RUN}` instead of `$RUN`. `onset.py` and `check_independent.py` contain assertions and refuse to run with `-O`.

The continuous-integration run on GitHub repeats these commands except `check_band.py`, which takes several minutes and was
run in the release replay (`REPLAY_RECEIPT.md`). Neither run reprocesses the recordings.

### The recordings

`results/natimg2800_*.json` were computed from seven files of the public data set [doi:10.25378/janelia.6845348](https://doi.org/10.25378/janelia.6845348) (version 4, CC BY-NC 4.0, about 0.25 GB each). To recompute one, download the file and run

```sh
$RUN code/analyse_recording.py natimg2800_M170717_MP034_2017-09-11.mat out.json
```

This needs up to about 4 GB of memory. The data are not included here.

## Files

| Path | Content |
|---|---|
| `manuscript.pdf`, `manuscript.tex`, `refs.tex`, `tex/` | the paper |
| `code/spectrum_band.py` | the method |
| `code/analyse_recording.py` | recordings and noise diagnostics |
| `code/check_band.py`, `code/check_independent.py` | tests |
| `code/model_spectrum.py`, `code/onset.py`, `code/sampling_budget.py` | the solvable model |
| `code/planning.py`, `code/published_shapes.py`, `code/make_tables_figures.py` | planning, comparison, tables and figures |
| `results/` | outputs behind every number |
| `REVIEW.md` | objections raised during internal review and how each was handled |
| `AI_INDEX.md` | guide for automated readers |
| `SHA256SUMS` | checksums |

Licences: text, figures and results CC0 1.0; code MIT. See `LICENSE.md`.
