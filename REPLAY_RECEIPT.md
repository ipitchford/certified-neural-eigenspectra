# Release replay

One replay of the frozen candidate bytes (before the DOI was added), from a fresh extraction, 15 December 2026, on macOS
(Apple silicon) with one thread. Interpreter and packages: CPython 3.12.11 macOS-27.2.1-arm64-arm-64bit numpy 2.5.5 scipy 1.18.1 matplotlib 3.11.2. Only release metadata changed afterwards: the version
and DOI line of `manuscript.tex` and `manuscript.pdf`, two paragraphs of `README.md` (identifiers, and what the GitHub run
covers), a release section at the end of `AI_INDEX.md`, `SHA256SUMS`, and the new files `CITATION.cff`, `.zenodo.json`,
`ENVIRONMENT.txt`, `RESEARCH_GATES.json`, `REPLAY_RECEIPT.md` and `.github/workflows/verify.yml`.

## What was run

The eight README commands that need no recordings: `onset.py`, `check_independent.py`, `planning.py`, `sampling_budget.py`,
`model_spectrum.py`, `check_band.py`, `published_shapes.py` and `make_tables_figures.py`. All exited 0. Afterwards every file
of the package, including every result file, table and figure these programs write, was identical to the shipped copy, byte
for byte. Elapsed time 315 s on a shared laptop.

## What was not run

The replay did not download or reprocess the recordings, so `analyse_recording.py` was not part of it. The programs above read
the stored summaries `results/natimg2800_*.json`. In a separate internal rerun on the same day, on the same machine with the
same code, three of the seven recordings (MP027 2016-12-14, MP030 2017-05-29 and MP034 2017-09-11) were reprocessed from the
public files; the three result files were identical to the shipped ones, byte for byte. The other four were not rerun.

## Negative controls

| Altered copy | Result |
|---|---|
| `onset.py` made to claim that agreement starts one block of ranks earlier | stops on a failed check, exit 1 |
| Exponent of the limiting law changed by 0.1 in `check_independent.py` | stops on a failed check, exit 1 |
| Sign of the cross term in the lower bound reversed in `spectrum_band.py` | the second implementation disagrees, exit 1 |
| `onset.py` and `check_independent.py` run with `python -O` | both refuse to run, exit 1 |

## Manuscript

`pdflatex` (three passes, `-halt-on-error`) of the frozen `manuscript.tex` reproduced the text of the frozen PDF (19 pages).
After the DOI line was added the PDF was rebuilt the same way; its text differs from the approved PDF only by that line, and
every page was inspected.

## Continuous integration

GitHub Actions (`.github/workflows/verify.yml`, ubuntu-24.04) repeats the commands above except `check_band.py`, and
compares the regenerated results and tables with the stored copies: all text and the count of numbers must match exactly, and a number may differ by at most one unit in its last printed digit (maths libraries on Linux and macOS may round differently).
