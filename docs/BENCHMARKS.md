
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

## Real-data exact KNN-Shapley: deterministic reduction

Run: [`workflow_dispatch` run 49139032455](https://github.com/soggybiscuits02/dshap/actions/runs/49139032455)
on commit `9e8b47d`, job *Real-data KNN benchmark (manual)*. Same harness, data
(ggplot2 `diamonds`, 53,940 rows, 1,000 held-out queries, K = 5, 7 repetitions after
warm-up) and runner setup as the radix section above. Each tree runs twice.

The head replaces rayon's `reduce` over queries in the exact path with fixed blocks
of 32 query indices. Each block is summed in query order, blocks run in parallel,
and block sums are folded in block-index order. The summation tree depends only on
query indices, so it does not depend on thread count or scheduling. The
checksum is FNV-1a 64-bit over the raw bits of every φ entry, not SHA-256.

| N | baseline median (s), run 1 / 2 | head median (s), run 1 / 2 | speedup (mean of medians) | head run 1 vs run 2 (FNV-1a) | baseline run 1 vs run 2 (FNV-1a) | head vs baseline: max abs Δφ | efficiency residual (max) |
|---:|:---:|:---:|---:|:---:|:---:|---:|---:|
| 10,000 | 0.1035 / 0.1035 | 0.0882 / 0.0872 | 1.18× | identical (`0686d06c25c0f5d8`) | differ (`b9ce1cf9308018f9` / `6f25b8c254030004`) | 3.3e-19 | 5.6e-16 |
| 25,000 | 0.2694 / 0.2724 | 0.2234 / 0.2247 | 1.21× | identical (`284054a5af5ec147`) | differ (`c9bb45427fe5c858` / `984f54c477651619`) | 2.7e-19 | 1.1e-15 |
| 52,940 | 0.6036 / 0.5972 | 0.4779 / 0.4829 | 1.25× | identical (`d03e3f91067cb080`) | differ (`29bddfa9798189f6` / `9f10819d5ab9be21`) | 2.7e-19 | 6.7e-16 |

**What this supports.**
- Head run-to-run output is bit-identical at all three sizes: the checksums match
  exactly, so the max Δφ between repeats is 0.0. Baseline `main` is not reproducible
  in the same run. This supersedes, for the head, the non-reproducibility noted in
  the radix section above, which describes commit `398ceae`.
- Speedup over `main` is 1.18–1.25×. That is in the same range as the radix-only
  measurement, so the deterministic reduction costs no measurable speed.
- Efficiency holds to about 1e-15 on every run.
- Worker-count invariance is checked by a unit test, not by this benchmark: the
  same inputs give identical bits on 1, 3 and 4 threads (`exact_path_is_bit_identical_across_thread_counts_and_runs`).
  That test runs in the Rust job of CI.

**What this does not support.**
- Head output is **not** bit-identical to `main`. The association order changed, so
  Δφ is about 3e-19. Reproducibility here means the head matches itself, not the
  previous build.
- The experimental `frontier_l` mode still uses rayon's `reduce`, so it stays
  non-deterministic. The benchmark does not run it, and the Python API does not
  expose it.
- The Sybil path is sequential over queries, so it is deterministic already. It is
  not in this benchmark.
- Parallelism is per block: a batch of B queries gives about B/32 tasks. At the
  default batch of M = 1,000 that is about 31 tasks, so very wide machines may not
  use all their cores on this path. That was not measured.
- Timings come from a shared GitHub-hosted runner. Use the ratios, not the absolute
  times.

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

| weighting | rare-manifold payout share (mean ± std, 5 seeds) | ratio vs uniform (per seed) | rare-query weight share (mean ± std) |
|---|---:|---:|---:|
| uniform 1/M | 4.07% ± 0.41 | 1 | 5.0% |
| validation-density: `compute_inverse_density_weights` | 5.11% ± 0.71 | 1.25× ± 0.07 (1.16–1.34) | 7.8% ± 0.2 |
| training-scarcity: `compute_training_scarcity_weights`, k = 10, power = 2 | 6.93% ± 1.27 | 1.71× ± 0.29 (1.27–2.05) | 20.0% ± 13.5 |

The validation-density row is the earlier measurement, rerun unchanged. Its
weight share was misreported as 7.7% in the first draft. The training-scarcity
row uses the k and power values fixed in the spec. They were not tuned. Seed 2
puts 47% of query weight on the rare queries, and the other seeds put 11–17%.

**Acceptance check.**
- Uniform gives the rare manifold under 5% of total payout: **met** (4.07% mean;
  per seed 3.4%–4.7%).
- Validation-density raises rare-manifold payout 4×–8×: **not met**. The measured
  ratio is 1.16×–1.34×. These weights give the 50 rare queries about 1.5× their
  uniform query weight. Their mean distance to other validation queries is not
  much larger than the common queries', so the weighting has little to act on.
- Training-scarcity raises rare-manifold payout 4×–8×: **not met**. The measured
  ratio is 1.27×–2.05× (mean 1.71×). The effect is larger than validation-density
  on every seed, but still well under 4×.
- Efficiency, Σφ = ν_w(D) against a brute-force ν_w: **met** for all three rows.
  Maximum residual 6.7e-16 across all seeds.

What this shows: the weighted efficiency identity holds for each scheme. Neither
spec weighting reaches the 4–8× target on this data.

**Upper bound, measured directly.** Putting all query weight on the 50 rare
queries (uniform among them, zero on the common queries) gives a rare-manifold
payout share of **30.4% ± 6.2** (5 seeds; per seed 20.1%–39.3%). Relative to the
uniform baseline, that is about **7.5×** on average (5.9×–8.4× per seed). So the
4–8× band is reachable on this benchmark, but only at extreme weight
concentration. This is a single oracle point, not a curve. The rare-query weight
needed for 4× was not measured.

*Correction to an earlier draft.* The draft estimated the rare-query payout share
at 22% (and so a 5.4× ceiling) by solving two linear equations: uniform and
training-scarcity. That estimate is invalid. It assumes the rare queries'
conditional payout share is the same under both schemes, but scarcity weights
concentrate on the most isolated rare queries, which have a higher share. The
direct measurement above replaces it.

**Target status: open.** Not met by any spec weighting. The direct bound shows the
band is not structurally unreachable. Whether to call the 4–8× target met, missed,
or out of scope is a decision for the authors, not for this benchmark.

Ties: the diamonds table has 436 exact duplicate feature rows in the training pool.
The brute-force check uses the kernel's tie rule (row index). An earlier version of
the check used `argpartition` and reported residuals up to 3e-4. That came from the
check's tie handling, not the kernel. See `docs/MATH.md`.
