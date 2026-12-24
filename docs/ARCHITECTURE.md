# Architecture

## Layering

```
        CLI (argparse)          HTTP API (FastAPI)          library
                 \                    |                       /
                  \                   |                      /
                   +-------- jobs.run_job(spec) -------------+
                                     |
                              jobs.execute(spec)
                                     |
            +------------------------+------------------------+
            |                                                 |
       dshap.knn                                      dshap.tmc / dshap.exact
            |                                                 |
   similarity batches                              runner.iter_serial / iter_parallel
            |                                                 |
     exact recurrence                                permutation.scan_permutation
                                                              |
                                                        value.nu(subset)

  ingest (CSV / .npy) -> canonical row ids + hashes -> models.TabularTask
  results.ValuesTable -> manifest.build_manifest -> values.json + manifest.json
```

The single execution path is the point. `jobs.execute` is the only place that
decides what to compute; transports only validate input, enforce access rules and
serialise output. If the API grew its own estimation loop, the determinism tests
would stop covering it, and determinism is a contract, not a feature.

## Modules

| Module | Responsibility |
|---|---|
| `dshap.value` | `ValueFunction` protocol, cache protocol, canonical coalition keys |
| `dshap.exact` | exhaustive enumeration — the oracle |
| `dshap.permutation` | per-permutation seeding, ordering scan, truncation policies |
| `dshap.runner` | serial and process-pool execution, append-only checkpoints |
| `dshap.tmc` | Monte Carlo driver: Welford mean/variance, diagnostics |
| `dshap.gshap` | single-gradient-step driver |
| `dshap.knn` | exact KNN recurrence and MC fallback |
| `dshap.cache` | SQLite/WAL coalition-value cache, namespaced by configuration |
| `dshap.ingest` | CSV and `.npy` readers, canonical row hashes, deterministic splits |
| `dshap.models` | whitelisted deterministic `ridge` and `centroid` models |
| `dshap.results` | values-file schema, atomic writes |
| `dshap.prune` | pruning policies, exact keep masks, filtered datasets, canonical reports |
| `dshap.manifest` | canonical JSON, Merkle tree/proofs, payout apportionment |
| `dshap.jobs` | `JobSpec`, job store, admission, `execute`, `run_job`, artifacts |
| `dshap.cli` | console entry point |
| `dshap.api` | FastAPI transport (optional `[api]` extra) |
| `dshap.estimator` | confidence intervals, Spearman, split-half stability |
| `dshap.games` | synthetic games used by tests and the demo |

## Execution flow

1. A transport parses a `JobSpec`. Unknown fields are rejected, not ignored.
2. `JobSpec.config_hash()` folds in the resolved absolute input paths and the
   SHA-256 of every input file. Identical content produces the same job id;
   editing a file produces a new one.
3. `run_job` inserts the job into `jobs.db` with `INSERT OR IGNORE`, so two
   concurrent submissions of the same request cannot create two rows. A completed
   identical job is loaded from disk, re-verified, and returned with
   `reused=True`; a failed job is retried; a `running` row left by a crash is
   reclaimed atomically (`UPDATE ... WHERE status != 'completed'`).
4. `execute` reads and splits the data, checks admission, runs the estimator,
   then writes `spec.json`, `values.json` and `manifest.json` under
   `runs/<job_id>/`.
5. Pruning is a separate, reproducible action. `dshap prune` reads a completed
   `values.json`, computes a keep mask from exactly one policy, and writes the
   filtered dataset plus a canonical report. The API performs the same step under
   `runs/<job_id>/pruned/` after verifying the manifest. Pruning never runs an
   estimator and never mutates the original values file.

The API serialises step 3–4 under a global lock. That is a deliberate v1
trade-off: one heavy job at a time beats an OOM kill halfway through a long run.

## Determinism contract

```
SeedSequence(entropy=base_seed, spawn_key=(k,)) -> PCG64 -> ordering k
```

Derivation is `O(1)` per permutation and depends only on `(base_seed, k)`.
Therefore:

- the result does not depend on how permutations are distributed across
  processes (`workers` is a scheduling detail, never a mathematical one);
- an interrupted run resumes by recomputing permutations `k >= checkpoint`
  exactly as they would have been computed;
- the same seed on Linux and Windows produces the same ordering sequence, since
  PCG64 and SeedSequence are platform-independent and the cache/checkpoint
  encodings are explicitly little-endian.

Workers return per-permutation marginals; the parent applies Welford's
recurrence in ascending permutation index. That is why `workers=1` and
`workers=12` are bit-identical, and why resume equals an uninterrupted run.
No module touches the global NumPy random state.

## State layout

```
$DSHAP_HOME/                   # default: ./.dshap/
  cache.sqlite                 # coalition value cache, WAL
  jobs.db                      # job specs, status, idempotency keys
  data/                        # default API data root
  runs/<job_id>/
    spec.json                  # canonical job request
    checkpoint.bin             # per-permutation checkpoint log (TMC)
    values.json                # row ids, hashes, phi, stderr, metadata
    manifest.json              # Merkle-committed payout manifest
    pruned/                    # optional pruning output
      data.csv | vectors.npy   # filtered valued rows
      labels.npy               # filtered labels (embedding jobs)
      values.json              # filtered values with the prune report in metadata
      report.json              # canonical pruning impact report
```

`DSHAP_HOME` overrides the default. The CLI writes only under it; the API reads
only under `--data-root` and writes only under `DSHAP_HOME`.

## Numerical policy

- Value accumulation, means and variances: `float64`.
- KNN similarity ranking: `float32` by default, with `float64` available
  (`--precision`, recorded in the manifest). Inputs are centred by the float64
  training mean before the float32 cast. Without centring, coordinates with a
  large common offset (for example lat/lon) lost the ranking entirely: max
  relative error 13.02 and top-20 overlap 0.0 against float64 on a synthetic
  test. With centring, the same test gives 6.6e-6 and overlap 1.0. This applies
  to the Python path. The Rust kernel (`crates/dshap-core/src/knn.rs`) centres
  by the training mean in the same way before its f64 norm expansion; it still
  quantises distances to f32 for the sort key.
- Manifest floats use `format(x, ".17g")` and normalise negative zero, so the
  committed bytes are stable.
- Manifest verification compares totals with `rel_tol=1e-12, abs_tol=1e-12`.
  NumPy's default `isclose` tolerance is loose enough to accept a materially
  altered settlement.
- Tolerances are stated per test as absolute values. `pytest.approx` defaults are
  banned because they are relative and hide small-value errors badly.

## Crash safety

The checkpoint log is append-only and fixed-size. On load, a short trailing
record (a killed process mid-write) is discarded **and truncated from the file**
before any new append. Without the truncation, the next append would start
mid-record and every later record would decode as garbage. Negative indices,
duplicate indices, and out-of-range prefix lengths are rejected on load rather
than trusted.

Reused jobs and inclusion proofs call `verify_manifest` before using artifacts.
A `completed` row is a claim; the self-hash and Merkle root are the evidence.

## Failure policy

No silent fallbacks. Unsupported options raise, and the message names what is
missing:

- `n > 16` for exact → `ValueError` pointing at `tmc_shapley`.
- unknown truncation or payout policy → `JobError` at spec construction, before
  any compute.
- `sum(phi') == 0` → `ManifestError`; the builder never invents an equal split.
- over-budget job → `AdmissionError` before training starts.
- API maps `AdmissionError` to 413, containment violations to 403, missing jobs
  to 404, reading artifacts of a non-completed job to 409, and malformed specs
  or ambiguous pruning policies to 400. A `running` row left by a crash is
  reclaimed on resubmission rather than refused, because checkpoints make replay
  safe. Pruning output is written under `runs/<job_id>/pruned/`; filesystem
  failures surface as 422 rather than a partial success.

## Phase gates

| Phase | Gate | Evidence |
|---|---|---|
| 1 | axioms, oracle agreement, MC convergence, bit-identical reruns | `tests/test_axioms.py`, `test_exact.py`, `test_tmc.py` |
| 2 | KNN vs brute force for all `K`, `N < K` branch, measured benchmark | `tests/test_knn.py`, `benchmarks/results/knn.json` |
| 3 | `workers=1` vs `workers=N` identical; resume equals uninterrupted | `tests/test_runner.py`, `test_jobs.py`, `test_cache.py` |
| 4 | canonical JSON byte-stability, Merkle proofs, bps sum == 10000 | `tests/test_manifest.py` |
| 5 | idempotent submit, auth refusal off-loopback, over-budget rejected pre-train | `tests/test_api.py` |
| 6 | one-command noise-detection example and reproducible benchmark | `examples/02_noise_detection.py`, `benchmarks/bench_knn.py` |
| 7 | pruning policy determinism and measured downstream lift | `tests/test_prune.py`, `benchmarks/results/pruning_lift.json` |

## Deliberately absent

Web UI, blockchain adapters, GPU kernels, multi-tenant auth, distributed
scheduling, plugin loading of arbitrary model code. The last one is a security
decision, not a scope decision: the API accepts only whitelisted model specs,
because "load this pickle" is an RCE with extra steps.

The NumPy KNN path is the reference implementation. A Rust/PyO3 kernel is a
documented v1.2 extension point, not a hidden build dependency: `pip install
dshap-engine` must stay a zero-compile install.
