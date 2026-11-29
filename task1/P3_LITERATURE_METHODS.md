# Task 1 P3: published nonuniform sparsity allocations

This is an experimental-method record (not assignment report prose).

## Comparison conditions

- `wanda50`, `wanda75`: uniform Wanda reference.
- `adaptive50`, `adaptive75`: original bounded inverse-probe-MSE heuristic, retained separately.
- `owl50`, `owl75`: OWL outlier-distribution block allocation + Wanda weight ranking.
- `alpha50`, `alpha75`: AlphaPruning PL_Alpha_Hill block allocation + Wanda ranking.

All use exactly the same eligible 7 linear projections per Transformer block. Existing unchanged baselines are reused from their immutable archived GPU runs; only four newly added P3 conditions require additional model evaluations.

## Papers and original procedures

- **OWL**, Yin et al., *ICML 2024*: https://proceedings.mlr.press/v235/yin24e.html
  Uses an outlier ratio of activation-weighted importance scores to infer layer sensitivity; greater prevalence of exceptionally high scores implies lower assigned sparsity. This implementation counts scores above **5 times their projection mean**, pools outlier counts within each Transformer block, and assigns each block one sparsity.
- **AlphaPruning**, Lu et al., *NeurIPS 2024*: https://proceedings.neurips.cc/paper_files/paper/2024/hash/10fc83943b4540a9524af6fc67a23fef-Abstract-Conference.html
  Uses PL_Alpha_Hill obtained from full FP32 singular-value spectra (squared singular values), fixed-finger midpoint cutoff `xmin_mid` (`i=int(N/2)`, consistent with the authors' published code), mean value across the seven eligible weight matrices in each block, and the paper's linear min-max sparsity mapping. Greater exponent corresponds to higher sparsity.

AlphaPruning authors' code: https://github.com/haiquanlu/AlphaPruning
OWL authors' code: https://github.com/luuyin/OWL

## Assignment-constrained adaptations (not claims of exact reference reproduction)

- Compression is restricted to the exact seven eligible projections. We assign at **Transformer-block granularity** rather than separately per projection.
- All allocations must keep block and projection sparsity between **10% and 85%**, and exactly match the global count of zero eligible weights at **50% or 75%**.
- To satisfy those constraints, the published monotone mappings are followed by a bounded weighted shift and deterministic integer apportionment. We use a preset **±0.10 absolute sparsity mapping width** for both methods. These values were fixed before held-out evaluation and not chosen using WikiText-2/C4 validation/HellaSwag.
- All weights are selected *within each projection output row* with the same Wanda score/masking implementation as the uniform baseline.
- Source model and data revisions are locked to the successful original Task 1 baseline; all new outputs are archived under their own immutable GitHub run IDs.
- Dense FP16 inference is retained for numerical assessment. Packed sparse storage is reported separately; no sparse-kernel speedup is claimed.
- The AlphaPruning metric is **computationally expensive** because we use complete singular-value spectra of each eligible matrix. This is intentional, not a substitute random sketch.

## Statistical evaluation

`task1/summarize.py` generates window-paired perplexity changes and 2,000-resample example-paired HellaSwag bootstrap confidence intervals for OWL/AlphaPruning against uniform Wanda, the previous inverse-error heuristic, and each other. Per-block sensitivity and allocation maps are plotted by `task1/figures.py`.

Never infer results from the source papers; report only measured outcomes on our Qwen2.5-1.5B setup.
