# Prior art and clean-room rule

`dshap-engine` is an independent implementation. The equations come from the
papers; the architecture is informed by studying three reference projects as
*black boxes*. No source code is copied from any of them.

## Verified licences

Checked via the GitHub API on 2026-12-02:

| Repository | SPDX | Implication |
|---|---|---|
| [amiratag/DataShapley](https://github.com/amiratag/DataShapley) | MIT | permissive, but copying is still out of scope |
| [opendataval/opendataval](https://github.com/opendataval/opendataval) | MIT | permissive, but copying is still out of scope |
| [aai-institute/pyDVL](https://github.com/aai-institute/pyDVL) | **LGPL-3.0** | copying code would impose LGPL-3.0 on this Apache-2.0 project |

The third row is the one that matters. "Zero licensing ambiguity" is only true
while the implementation stays clean-room; vendoring any pyDVL source would
change this project's licence obligations, not merely its attribution. That is a
hard constraint, not a preference.

## Rules

1. **Implement from equations.** Every algorithm in `src/dshap/` traces to a
   numbered theorem or algorithm in [NOTICE](../NOTICE).
2. **Never vendor external code**, not even under MIT, because provenance drift
   is how licence boundaries get lost.
3. **Cross-validate outputs, not source.** External libraries would be installed
   in a separate environment and invoked as black boxes: given the same game,
   they must agree on rankings. This parity run has **not been executed yet**;
   see the status note below.
4. **Cite prior art** in `NOTICE` and in this file.

## What each project teaches (design only)

### amiratag/DataShapley — the reference behaviour

- TMC-Shapley and G-Shapley as the authors actually ran them, including the
  noisy-label detection experiment (corrupt a fraction of labels, then check
  whether the corrupted rows rank at the bottom).
- **What we deliberately reject:** a single stateful class that owns data
  loading, model cloning, the Monte Carlo loop and file I/O; global
  `np.random.permutation` (non-deterministic across worker counts); pickled
  arrays in flat directories instead of content-addressed keys.

### opendataval/opendataval — the boundary discipline

- Separating `DataFetcher`, `Model` and `DataEvaluator` validates our split
  between `ingest/`, `value.ValueFunction` and the algorithm drivers.
- Its standard corruption tasks (label noise, feature noise, class imbalance,
  point addition/removal curves) are the right template for `benchmarks/`.
- **What we add:** deterministic execution, content-addressed caching,
  crash-survivable checkpoints, memory admission control, payout manifests.
  opendataval is a comparison harness, not an engine.

### aai-institute/pyDVL — the production shape

- `Utility` + `CacheBackend` keyed by subset indices, which is what our
  `cache.py` does with `sha256(config ⊕ sorted subset ids)`.
- Separating the permutation sampler from stopping criteria
  (`RankCorrelation`, `StandardError`, `MaxUpdates`) informs our split between
  `runner.py` (sampling and scheduling) and `estimator.py` (uncertainty and
  convergence diagnostics).
- **Where we stay smaller:** no Ray, no Joblib, no distributed scheduler.
  `import dshap` pulls NumPy only; determinism comes from counter-based seeding
  rather than from serialising everything to one process.

## Black-box benchmark protocol (not yet executed)

Parity is only meaningful if the *game* matches. The protocol:

1. Same dataset, same train/validation split, same `nu`, same `K`, same seed
   budget.
2. Compare **Spearman rank correlation** between our `phi` and the external
   library's `phi`. Parity requires `rho >= 0.95` on the benchmark set; a lower
   number is a finding to investigate, never a value to tune away.
3. Report wall time, peak RSS and warm-cache hit rate, measured — with the
   measurement code in `benchmarks/`, not asserted in prose.
4. Known incomparability: if an external library implements distance-weighted
   KNN or normalises `nu` by `min(K, |S|)` instead of `K`, its values differ by
   construction. The comparison must state which `nu` is in force, or be
   discarded.

## Status

As of this release, the clean-room implementation is complete and tested against
its own exhaustive oracle, but the external parity run described above has not
been performed. The repository therefore makes **no claim** of numerical
agreement with `amiratag/DataShapley`, `opendataval` or `pyDVL`. The in-repo
benchmark (`benchmarks/bench_knn.py`) measures this engine only. Running the
parity protocol is a documented next step, not a completed gate.
