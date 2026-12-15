# Objections and responses

An earlier draft was read critically from five standpoints (editorial, statistical methods, spectral theory, practical use in neuroscience, and strongest opposing argument) before this version was written. This file lists the substantive objections, what was done, and what remains open. It is an internal review with AI assistance, not journal peer review.

## Objections that changed the paper

1. **The error bars were empty at recording size.** The earlier draft bounded the error in every direction at once. On a real recording that radius exceeds every eigenvalue. *Response:* a new method (Theorem on lower bounds) chooses directions on some images and tests them on others, so the noise covariance cancels. The single radius was sharpened and is kept for comparison; tables show how many dimensions each certifies.
2. **No real data.** *Response:* seven public recordings were analysed. The rule was fixed on one of them before the other six were opened.
3. **The sampling theorem says nothing at 10,000 neurons and 2,800 images.** *Response:* it is now in an appendix, presented as a scaling statement, with a table of its values at recording size and beyond.
4. **The enormous onset rank was read as a general fact.** It belongs to one dimension, zero bias and one tolerance, and much of it reflects the staircase of the zero-bias spectrum. *Response:* it is no longer a headline. The paper now leads with the slope over ranks 11-500 for a range of dimensions and biases, and gives the onset for three tolerances.
5. **Assumptions were missing from the summary.** *Response:* Gaussian noise, independence and a common covariance are stated in the abstract, the theorem and the status table.
6. **A fluctuation shared by both repeats looks like signal.** *Response:* stated as a limit of any two-repeat design in fixed order, demonstrated on synthetic data, examined through products between repeats at non-zero lag, and turned into advice (use a new random order in each repeat).
7. **Noise that depends on the image breaks the guarantee.** *Response:* tested on synthetic recordings, including a case that fails in every run, and measured in the real recordings.
8. **The low-dimensional model does not describe responses to natural images,** as its authors say. *Response:* said explicitly; the model is used only to test the inference from slope to dimension.
9. **Two inequalities in the sampling argument used a quantity not defined as needed.** *Response:* the argument was restated with a leverage bound that holds for every sample of neurons.
10. **Write-up gaps in the proof of the limiting law** (derivative bound near the threshold, power zero, inversion of the counting function, two-dimensional case). *Response:* filled.
11. **Missing literature** on variance components, largest-root inference, kernel spectra and neural dimension. *Response:* added and compared.
12. **Too long.** *Response:* rewritten as a short paper with four appendices and a reading guide. Results on slowly varying bias and several thresholds were removed as a separate subject.

## Open points

- The guarantee is proved for Gaussian noise with one covariance. For the recordings the stated level is therefore nominal.
- The method is conservative, and no optimality is claimed.
- No claim of priority is made. A literature search did not find the limiting law proved for every power and bias, or this use of split samples for eigenvalue bounds, but a search cannot settle that.
- No proof is formalised in a proof assistant.
