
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
