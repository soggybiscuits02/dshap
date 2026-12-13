
## Real-data exact KNN-Shapley: radix sort change

Run: [`workflow_dispatch` run 49131416424](https://github.com/soggybiscuits02/dshap/actions/runs/49131416424)
on commit `398ceae`, job *Real-data KNN benchmark (manual)*. The job builds the
branch head and `main` (the pre-radix baseline), then runs each twice in
interleaved order on the same runner.

**Data.** The ggplot2 `diamonds` table (53,940 real listings), taken unmodified
from `plotnine/data/diamonds.csv` in the pinned plotnine 0.15.9 wheel. SHA-256 of
the CSV: `9574730b03aba241d899c4a97511c5061b19358fab89510774fb6c24168345c4`.
Features: carat, depth, table, x, y, z, color and clarity as ordinal codes,
standardised. Label: cut, 5 ordered classes. Price is excluded. A seeded shuffle
gives a 52,940-row training pool and 1,000 held-out queries. Nothing is
generated or altered beyond encoding. Scripts: `scripts/bench/`.

**Method.** Exact KNN-Shapley (`knn_shapley_with_utility`, discrete-match utility,
K = 5, no Sybil dedup), 7 timed repetitions after one warm-up, median reported.
Harness: `crates/dshap-core/examples/bench_real.rs`.

| N | baseline median (s), run 1 / 2 | head median (s), run 1 / 2 | speedup (mean of medians) | max abs Δφ, head vs baseline | efficiency residual (max) |
|---:|:---:|:---:|---:|---:|---:|
| 10,000 | 0.1035 / 0.1039 | 0.0860 / 0.0887 | 1.19× | 2.2e-19 | 5.6e-16 |
| 25,000 | 0.2720 / 0.2691 | 0.2141 / 0.2128 | 1.27× | 1.1e-19 | 1.1e-15 |
| 52,940 | 0.5971 / 0.6044 | 0.4675 / 0.4649 | 1.29× | 1.1e-19 | 7.8e-16 |

**What this supports.**
- The speedup is consistent across sizes and across both runs, so it is not
  noise at the level of run-to-run variation (a few percent). The change touches
  only the per-query sort, so a 1.2–1.3× end-to-end gain is consistent with the
  sort being a large share of the exact kernel on this data.
- Efficiency holds to about 1e-15 for every run.
- The head payouts match the baseline to rounding, and the sort permutation is
  identical by construction and by unit test.

**What this does not support.**
- **Payouts are not bit-reproducible run to run, in either tree.** Repeating the
  same binary changes the low bits of `phi` at some sizes. The batch path combines
  per-query results with a rayon `reduce`, whose association order depends on
  scheduling. The variation is about 1e-19, and it predates this change. The
  README's "reproducible from committed bytes" and the requirement that the
  estimator be worker-count invariant (`docs/MANIFEST.md`) are not met by this
  path. A deterministic reduction order would fix this, at a memory cost. It is
  not yet implemented.
- These timings come from a shared GitHub-hosted runner, not the reference
  laptop in the table above. Use them for relative comparison, not absolute
  throughput.
- The baseline is `main` at the time of the run. Once this change merges, the
  job compares the merged code against itself, so re-run it against the
  pre-merge commit to reproduce this table.

## Downstream data curation: poison, Sybil clones, and pruning

Script: `scripts/bench_data_curation.py`. Five seeds. Each seed draws a new split,
new label flips, and new clones. Reproduce with
`python scripts/bench_data_curation.py --model {logistic,hist_gbm,knn}`.

**Data and perturbations.** Base rows are the real ggplot2 `diamonds` table
(same provenance as the real-data kernel benchmark above). Per seed:

- 4,000 training rows, 1,000 clean validation rows (valuation queries), 5,000
  clean test rows.
- **Label flips:** 20% of the training rows (800) receive a different, uniformly
  random cut label.
- **Sybil clones:** 1,000 exact copies (features and label) of random training
  rows, appended after the originals. Clones are 20% of the final 5,000 rows.
- Valuation: exact KNN-Shapley, K = 5, `sybil_epsilon = 0` (exact duplicates
  removed), numpy backend, float64. The efficiency residual is at most 5e-16 on
  every seed.

**Pruning:** keep the top fraction of rows under each ranking, retrain, score on
the clean test set. Centroid = keep rows nearest their labelled class centroid.

### Detection (mean ± std over 5 seeds)

| metric | value | target from proposal |
|---|---:|---|
| AUROC, flip vs −φ (original rows) | 0.875 ± 0.005 | — |
| precision of the lowest-φ K rows (K = #flips) | 0.628 ± 0.014 | — |
| precision of φ < 0 | 0.486 ± 0.010 | > 90% — **not met** |
| recall of flips within φ < 0 | 0.798 ± 0.009 | — |
| clone rows with φ = 0.0 exactly | 1.000 ± 0.000 | exactly 0 — **met** |

Negative φ catches most flips (recall 0.80), but only about half of the rows it
flags are flips. The >90% precision target is not reached on this data.

### Downstream test accuracy (mean ± std over 5 seeds)

| downstream model | kept | dshap (top φ) | random | centroid |
|---|---:|---:|---:|---:|
| logistic regression | 60% | 0.622 ± 0.006 | 0.627 ± 0.010 | 0.589 ± 0.008 |
| logistic regression | 100% (raw) | 0.637 ± 0.011 | 0.637 ± 0.011 | 0.637 ± 0.011 |
| gradient-boosted trees | 60% | 0.705 ± 0.003 | 0.679 ± 0.010 | 0.606 ± 0.007 |
| gradient-boosted trees | 100% (raw) | 0.702 ± 0.006 | 0.702 ± 0.006 | 0.702 ± 0.006 |
| k-NN, k = 15 | 60% | 0.631 ± 0.004 | 0.604 ± 0.007 | 0.568 ± 0.011 |
| k-NN, k = 15 | 100% (raw) | 0.607 ± 0.008 | 0.607 ± 0.008 | 0.607 ± 0.008 |

Clean reference (no flips, no clones, all 4,000 rows): logistic 0.643,
gradient-boosted 0.742, k-NN 0.641.

**Top 60% minus raw 100%, per downstream model, and seed count:**

| downstream model | difference (mean ± std) | top 60% wins on |
|---|---:|---:|
| logistic regression | −0.015 ± 0.008 | 1 of 5 seeds |
| gradient-boosted trees | +0.003 ± 0.006 | 3 of 5 seeds |
| k-NN, k = 15 | +0.023 ± 0.007 | 5 of 5 seeds |

Dropping φ < 0 rows (inverse dshap): logistic 0.626, gradient-boosted 0.708,
k-NN 0.631.

### What this supports, and what it does not

- **The pruning-crossover claim is not supported in general.** Top-60% by dshap
  beats the raw 100% only under k-NN, and not under logistic regression. Under
  gradient-boosted trees the difference is within seed noise.
- **The k-NN result is in-family.** The valuation uses a k-NN utility with K = 5,
  and the k-NN downstream model is close to that utility. This is the most
  favourable setting for dshap and should not be read as evidence for other
  learners.
- **Why the poison matters less than expected.** Flipping 20% of labels costs
  the logistic model under one point (0.643 clean vs 0.637 raw). Gradient-boosted
  trees lose about four points (0.742 vs 0.702). There is room to recover for the
  latter, but dshap top-60% recovers almost none of it (0.705), while random
  top-60% reaches 0.679.
- Centroid-distance filtering is the worst ranking on every model. It removes
  rows far from their class centre, which tends to remove the hard but
  correctly labelled examples the classifier needs.
- The valuation time is about 0.56 s for N = 4,000 + 1,000 clones and 1,000
  queries on the numpy backend. This is not the "milliseconds" figure from the
  proposal. The Rust backend would be faster, but that path is not used here.

The benchmark is a single data set, a single corruption model (uniform label
flips and exact clones), and five seeds. It does not establish a general claim
about curation value.

## Query weighting under 95/5 validation imbalance

Script: `scripts/bench_query_weighting.py`. Five seeds, numpy backend, float64,
K = 5. Data: the same real ggplot2 `diamonds` table as the sections above, with no
injected perturbations. Rare manifold: the largest 5% of diamonds by carat in the
training pool. Validation set: 950 common-manifold queries and 50 rare-manifold
queries, so 5% of queries are rare. Payout share = share of `sum(phi)` on rare
training rows.

| weighting | rare-manifold payout share (mean ± std, 5 seeds) | rare-query weight share | ratio vs uniform |
|---|---:|---:|---:|
| uniform 1/M | 4.07% ± 0.41 | 5.0% | 1 |
| inverse-density | 5.11% ± 0.71 | 7.7% | 1.25× ± 0.07 |

**Acceptance check.**
- Uniform gives the rare manifold under 5% of total payout: **met** (4.07% mean;
  per seed 3.4%–4.7%).
- Inverse-density raises rare-manifold payout 4×–8×: **not met**. The measured
  ratio is 1.16×–1.34× across seeds. Inverse-density weights as defined here give
  the 50 rare queries about 1.5× their uniform query weight. Their mean distance
  to other validation queries is not much larger than the common queries', so the
  weighting has little to act on.
- Efficiency, Σφ = ν_w(D) against a brute-force ν_w: **met**. Maximum residual
  3.3e-16 across all seeds.

What this shows: the weighted efficiency identity holds. The claim that
within-query isolation weighting recovers a rare manifold 4–8× is not supported on
this data. A stronger effect would need weights based on training density near each
query. That is a different method and is not implemented here.

Ties: the diamonds table has 436 exact duplicate feature rows in the training pool.
The brute-force check uses the kernel's tie rule (row index). An earlier version of
the check used `argpartition` and reported residuals up to 3e-4. That came from the
check's tie handling, not the kernel. See `docs/MATH.md`.
