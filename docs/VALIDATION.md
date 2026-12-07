# Final-project validation and reproducibility

## Reference evidence

`results/final/` and `results/extra/` are the original Windows measurements, preserved byte-for-byte. The raw 10,000-row CSV is also unchanged. These directories support the PDF and slides. New reproduction outputs should go to `results/reproduction/`, not replace the archived evidence.

## Refactoring checks

- Python 3.13.5 development environment with NumPy 2.3.5, SciPy 1.17.0, pandas 2.2.3 and scikit-learn 1.8.0: 16 pytest cases passed, including original tests and new cached KNN selection, three batch sizes/ties, invalid inputs, fused logistic fitting/reproducibility, parallel SVM selection and known ROC AUC tests. One sklearn warning concerns `C=np.inf` in the unregularized logistic reference; it is not a failed test.
- The refactored real-data demo ran once: all eight model/method records reproduced the original model parameters, held-out AUC, accuracy and CV AUC to the printed precision (CSV numeric differences were zero in this environment). Loop/full/batch KNN probabilities agreed.
- The reorganized supplementary experiments ran once on the real data: KNN scaling and sampled-memory prediction differences were zero; all five SVM strategies selected C=0.5 and matched the serial decision scores; the extreme-logit comparison again showed 8/18 nonfinite naive losses and 0/18 stable losses. These verification runs do not replace the three-repeat Windows performance benchmarks. The subsequent import cleanup did not change calculations.
- `python -m optimization.verify_results` checks key rounded performance claims against archived CSVs. `make -n all` shows setup, test and benchmark stages for Linux and Windows path conventions.

## Reproduce on the intended system

Run `make demo` from the complete archive with Python 3.13 and GNU Make. Run `make all` for tests and all benchmarks, or `make all REPEATS=1` for one-repeat validation. On a network-connected machine, confirm fresh environment creation and installation, and record the demo wall-clock duration to establish the under-30-minute requirement on that machine. Flexible minimum dependency versions address version pinning but are not proof of compatibility with every new interpreter. Fresh dependency downloads and Python 3.15 have not been verified here.

## Scope and limitations

Performance is hardware and library dependent. The 3-repeat timing medians are not confidence intervals for AUC. KNN boundary ties and floating-point near-ties can affect agreement on other datasets. The RBF memory guard covers explicit kernel arrays, not entire process RSS. Halving can select different hyperparameters. Stable logistic arithmetic is an improvement over the naive formula, not evidence of superiority over sklearn. The original 10,000 rows are complete, but datasets with missing values need fold-local imputation to ensure leakage-free CV. Do not publish the raw dataset without confirming its redistribution terms; the private complete ZIP is suitable for the instructor's direct execution.
