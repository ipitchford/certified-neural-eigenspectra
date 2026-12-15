# Index for automated readers

Start with [README.md](README.md) and [manuscript.pdf](manuscript.pdf) (source: [manuscript.tex](manuscript.tex)).

## Claims and where they are supported

| Claim | Proof or computation | Output |
|---|---|---|
| Simultaneous lower bounds on signal eigenvalues from two repeats | [tex/app_bands.tex](tex/app_bands.tex), [code/spectrum_band.py](code/spectrum_band.py) | [results/coverage.json](results/coverage.json), [results/independent.json](results/independent.json) |
| Simultaneous upper bounds; a single error radius | [tex/app_bands.tex](tex/app_bands.tex) | same |
| Certified dimensions in seven public recordings | [code/analyse_recording.py](code/analyse_recording.py) | `results/natimg2800_*.json` |
| Limiting power law of the spherical rectified-power model for every power and bias | [tex/app_population.tex](tex/app_population.tex) | constants checked in [results/independent.json](results/independent.json) |
| Slope over ranks 11-500 differs from the limiting exponent | [code/model_spectrum.py](code/model_spectrum.py) | [results/model_spectrum.json](results/model_spectrum.json) |
| Exact 10% onset rank for d = 16, zero bias | [tex/app_onset.tex](tex/app_onset.tex), [code/onset.py](code/onset.py) | [results/onset.json](results/onset.json) |
| Scaling of neurons and stimuli needed | [tex/app_sampling.tex](tex/app_sampling.tex) | [results/sampling_budget.json](results/sampling_budget.json) |
| Planning thresholds | [code/planning.py](code/planning.py) | [results/planning.json](results/planning.json) |

## Boundaries

- Guarantees assume Gaussian noise, independent across all presentations, with one unknown covariance. Recordings depart from this; see the diagnostics table.
- The target is the covariance of reproducible activity for the images shown. It would include any effects that recur with the presentation sequence.
- A certified count is a lower bound, not an estimate of dimension.
- The solvable model is not proposed as a description of responses to natural images.
- Proofs are not formalised. The work is not peer reviewed. It was prepared with substantial AI assistance.
- Objections and responses: [REVIEW.md](REVIEW.md). Licences: [LICENSE.md](LICENSE.md), [LICENSE-CODE.txt](LICENSE-CODE.txt).

## Release

Version 0.1.0-candidate, DOI 10.5281/zenodo.25244384 (concept DOI 10.5281/zenodo.25244383), repository https://github.com/ipitchford/certified-neural-eigenspectra.
Records: [RESEARCH_GATES.json](RESEARCH_GATES.json) (prior-art and limitation records), [REPLAY_RECEIPT.md](REPLAY_RECEIPT.md) (release replay), [ENVIRONMENT.txt](ENVIRONMENT.txt), [CITATION.cff](CITATION.cff).
