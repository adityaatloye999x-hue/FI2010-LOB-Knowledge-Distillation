# Final exploratory Teacher A optimization

This is a separate training entry point. It imports, but does not alter, `experiments/exploratory_deeplob/model.py` and `data.py`.

## Locked experiment controls

- CF2 training matrix only; SHA-256 is checked against the previously audited configuration.
- Target source row 145; sequence length 100; 40 model inputs; existing inferred segment starts and 80/20 within-segment split are reused.
- Before training, generated validation endpoints are compared exactly against the prior saved validation prediction artifact. The derived train/validation endpoints are frozen into the new run directory for all three seeds.
- cuDNN is disabled for the known local RTX 4060 workaround. CUDA is mandatory; there is no CPU fallback.
- Training labels only determine class counts and mild weights. Mild weights use square-root inverse frequency `sqrt(N / (K * n_c))`, normalized to mean one. Validation uses unweighted cross-entropy.
- Gradient norm clipping threshold: 1.0. `ReduceLROnPlateau` uses validation loss, mode `min`, factor 0.5, patience 2, threshold 1e-4, minimum LR 1e-6. Early stopping monitors validation macro-F1 with patience 5. Maximum 30 epochs.
- Three independent seeds: 42, 123, 2026. Training window order is chronological (`shuffle=False`).

The run is exploratory. Candidate segment starts are not verified stock/day boundaries, and the mapping from target row 145 to a named horizon is unresolved. No CF2 test file is opened.
