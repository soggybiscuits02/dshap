# Changelog

Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Versioning: [Semantic Versioning](https://semver.org/spec/v2.0.0.html), with the
pre-1.0 caveat below.

While the version is `0.x`, a **minor** bump may break the `dshap` Python API
(CLI flags, `JobSpec`, helper signatures). Every such break is listed here.
Two things are treated as stable even pre-1.0, because changing them strands
funds or invalidates artifacts: **the manifest schema** and **the contract
ABIs**.

## [Unreleased]

## [0.4.0] — 2026-12-11

### Added

- `knn_shapley(..., query_weights=...)` (Python), `knn_shapley_weighted` (Rust),
  and a `query_weights` argument on the PyO3 `knn_shapley_py`. Per-query weights
  $w_q \ge 0$ with $\sum_q w_q = 1$ give $\sum_i \phi_i = \sum_q w_q \nu_q(D_{\text{unique}})$.
  `None` keeps the uniform path unchanged. Weighted Rust calls run one query at a
  time, so they are slower than the batched uniform path. The Rust path was not
  compiled in the authoring sandbox; CI is the first compile.
- `dshap.knn.compute_inverse_density_weights(x_val, k)`: query weights
  proportional to each query's mean distance to its `k` nearest other queries.
  On the 95/5 real-data check it raised rare-manifold payout only 1.25× (target
  was 4–8×). See `docs/BENCHMARKS.md`.
- `dshap.knn.compute_training_scarcity_weights(x_val, x_train, k=10, power=2.0)`:
  query weights proportional to (mean distance to the `k` nearest training rows)
  raised to `power`. On the same check it raised rare-manifold payout 1.71×
  (1.27–2.05 across seeds). Target was 4–8×, so not met.

### Changed

- Exact KNN-Shapley reduction is now deterministic. Rayon's `reduce` over queries
  is replaced by fixed blocks of 32 query indices, summed in index order. Output
  is bit-identical across repeated runs and across thread counts. Measured in CI:
  head run-to-run checksums match at N = 10k, 25k and 52,940. The experimental
  `frontier_l` mode is still non-deterministic. Batches of 32 or more are rounded
  down to a multiple of 32, so the reported `query_batch_size` can be smaller than
  requested. See `docs/BENCHMARKS.md`.
- Rust KNN-Shapley kernel: the per-query packed-key sort is now a stable LSD
  radix sort on the f32 distance bits (`radix_sort_packed_keys`), instead of
  `sort_unstable` on the full u64 key. The resulting permutation is identical,
  because keys are packed in ascending index order and stability reproduces the
  tie-break. Games under 256 rows keep `sort_unstable`.
  `knn_shapley_abel_fast` takes one extra caller-owned scratch buffer.
  Measured on real data (ggplot2 diamonds, GitHub-hosted runner): exact-path
  median speedup 1.19–1.29× at N = 10k–53k, with payouts within 2.2e-19 of the
  previous build, so the output is **not** bit-identical to 0.3.0. Run-to-run
  determinism comes from the fixed-block reduction above. See `docs/BENCHMARKS.md`.

## [0.3.0] — 2026-12-12

First release published to an index. Git tags `v0.1.0` and `v0.2.0` predate it
and were never uploaded anywhere, so the number continues from them: installed
versions stay monotonic and a published artifact never shares a version with a
tag pointing at different code.

The sections below are the pre-release hardening review, folded in at the tag.
Initial scope: Rust core (KNN-Shapley kernels, RFC 6962 and
OpenZeppelin Merkle trees, streaming ingest), Python engine (exact / TMC / KNN
estimators, manifests, pruning, validator aggregation, local API), PyO3 bindings,
Stylus WASM verification crate, and the Solidity registry/escrow contracts with
stateful invariant fuzzing.

### Fixed

- **Hugging Face ingest produced environment-dependent row hashes.** Row hashes
  used BLAKE3 when the PyO3 extension happened to be built and silently fell back
  to SHA-256 otherwise, so the *same dataset* produced different row hashes — and
  a different manifest root — depending on the machine. `record_hash_hex` is now
  unconditionally SHA-256 over the canonical content fields, matching
  `ingest/hashing.py` and the on-chain verifiers. No algorithm fallback: one
  record identity, everywhere.
- **Silent estimator fallback.** `backend="rust"` used to fall back to NumPy when
  the extension was not importable, which turned a deployment mistake into
  quietly different (slower, and in edge cases differently rounded) results. It
  now raises. `Backend`/`BACKENDS`, `rust_backend_available()` and the
  `dshap value knn --backend` flag make the choice explicit.
- **Concurrent jobs could interleave on one state directory.** A cross-process
  advisory lock (`src/dshap/lock.py`) now guards execution; the loser gets
  `JobConflictError` (HTTP `409`) immediately instead of blocking or corrupting
  the store.
- **Unvalidated numeric bounds.** Row counts, dimensions, `k`, permutation
  counts and budget values are validated against named constants before any
  allocation.
- **`ProofIndex` disagreed with `merkle_proof` for some tree sizes.** The range
  walk built leaves top-down instead of leaf-up. Parity is now tested at
  `n ∈ {1, 2, 3, 5, 8, 17, 37, 64, 100}`.
- **KNN kernel: NaN handling and duplicate-norm dedup.** `knn.rs` now clamps with
  a total order (`f32::total_cmp`) so NaN scores cannot make the sort
  non-deterministic, dedups the norm window with `BTreeMap`, documents the f32
  key, and rejects `n > u32::MAX` instead of truncating. `merkle.rs` builds
  parent buffers with `copy_from_slice` rather than per-byte writes.
- **`VerifiableDataEscrow.deposit()` accepted fee-on-transfer tokens.** A token
  that takes a cut in transit latched an escrow whose balance was smaller than
  its accounting. The deposit now requires the exact expected amount and reverts
  with `UnexpectedDepositAmount(expected, received)`.
- **`AnonymousClaimEscrow` could be funded past its pool.** Deposits are capped
  at `totalDeposited`; over-funding reverts with `ExceedsTotalPool(requested,
  remaining)`.
- **`DatasetRegistry` challenges could be held hostage.** A challenger who never
  resolved their challenge kept a dataset unfinalizable forever. Added
  `abandonChallenge()` (challenger-only, resolution-window-only, refunds both
  bonds) with `NotChallenger`, `ResolutionWindowActive` and `NotChallenged`
  errors; upholding a challenge now also clears a duplicate root so the dataset
  can be re-registered.

### Added

- **Coverage gate** at 75% (branch coverage is currently ~79%), enforced in CI.
- **Python lint and type gates** in CI: `ruff check .` and `mypy --strict` are
  now blocking, and both are clean.
- **`?background=true`** on `POST /v1/jobs` returns `202` with a `poll` handle;
  `POST /v1/jobs/{id}/cancel` cancels queued work (running work answers `409`,
  because in-process numeric loops have no cancellation point).
- **`config_hash` passthrough** on job summaries, so a resubmitted config is
  recognisable as the same run.
- Tests for fee-on-transfer deposits, escrow over-funding, challenge
  abandonment, HF row hashing, backend dispatch, lock contention, `ProofIndex`
  parity and the API additions.
- `examples/01_quickstart.py`, a 30-second end-to-end path.
- `SECURITY.md`, `CONTRIBUTING.md`, `docs/API.md`, this file.
- `.dockerignore`, and a Dockerfile that actually builds: the previous one
  copied `Cargo.lock` from directories that do not contain one and ran `pytest`
  outside the virtualenv its dependencies were installed into.
- CI installs Solidity dependencies via `forge soldeer install`; the job claimed
  OpenZeppelin was vendored, but `contracts/lib/` is gitignored.

### Fixed (Sybil path)

- **The Abel recurrence indexed the ratio vector one position off.** `ratio[p]`
  multiplies the difference between sorted positions `p` and `p+1`, but the exact
  mode read `ratio[p + 1]` (`crates/dshap-core/src/knn.rs`). Two consequences,
  both reachable from Python with `sybil_epsilon` set: Efficiency broke — on the
  parity fixture the rows summed to `0.8212` against a reported `nu_full` of
  `0.92`, so ~11% of the value was never allocated — and when nothing was
  deduplicated the last iteration read `ratio[n - 1]` on a vector of length
  `n - 1`, an out-of-bounds panic. Existing Rust coverage missed it because the
  three-row fixture used `k = 3`, where `min(3,1)/1/3 == min(3,2)/2/3` makes the
  shift invisible. Three regression tests now cover it.
- **`sybil_epsilon = 0.0` was a silent payout wipe on the Rust backend.** The
  branch required `eps > 0.0`, so `Some(0.0)` fell through *both* code paths and
  returned an all-zero `phi` next to a non-zero `nu_full`. It now means what it
  looks like: exact duplicates (distance zero) are removed, everything else is
  kept.
- **The Abel kernel sorted scratch buffers sized for the full row count.** The
  deduplicated path hands `knn_shapley_abel_fast` buffers allocated once for the
  whole training set, but plays a smaller game (`n_unique < n`) and reuses those
  buffers across queries. The kernel packed the keys and then sorted the *whole*
  buffer, so stale keys from the previous query were dragged into the current
  game: row indices appeared twice, the payout collapsed onto a single row
  (`phi = [1.0, 0, 0, 0]` against `nu_full = 0.5`) and Efficiency broke while
  still returning a plausible total. Every read and sort is now confined to
  `keys[..n_unique]`, and a regression test drives the kernel through
  deliberately dirtied oversized buffers.
- **The two KNN backends implemented Sybil resistance differently.** NumPy
  coalesced near-duplicate *neighbours per query* into mean-utility clusters;
  Rust deduplicated *rows* once, before the recurrence. Same flag, two
  estimators, up to ~55% per-row divergence on a fixture with exact duplicates.
  NumPy now does the documented thing — first-seen winner-take-all over the
  training set, the earliest attested row keeps the whole contribution and every
  clone scores zero — so both backends agree row for row, `nu_full` is
  `nu(D_unique)` (the game the values were computed on), and Efficiency is exact.
  The two strict `xfail`s that pinned the old divergence are now passing parity
  tests, held to `rtol=1e-7` — the floor imposed by the Rust kernel packing
  distances as `f32` for its single-comparison sort — while efficiency and the
  zero clone payout are asserted at `1e-12` on each backend independently.
- **`pytest` no longer errors on a clean source checkout.** `tests/test_bittensor_hook.py`
  imported the compiled `dshap_python` extension at module scope, so a fresh
  clone that had not run `maturin develop` failed collection — the suite looked
  broken before a single test ran. The module now skips its five tests with a
  message naming the missing build step. A plain checkout reports 252 passed and
  12 skipped out of the same 264 tests CI runs; CI still runs all of them.

### Changed

- `setup.py` moved to `tools/bootstrap.py`. It was never a setuptools entry
  point — the wheel is built by hatchling — but its name made `pip install .`,
  `python -m build` and most editors assume a setuptools build that does not
  exist. `ROOT` now resolves one level up.
- The README's test counts were stale (it claimed 210 Python tests; the suite
  collects 264 with the compiled extension, and 252 pass with 12 skipping in a
  source checkout without it) and it documented a module that does not exist (`src/dshap/consensus/bft.py`; validator aggregation lives in
  `src/dshap/aggregate.py`). Counts are now per-suite and reproducible.
- `LockUnavailable` renamed to `LockUnavailableError` for consistency with the
  rest of the error hierarchy.
- Lint scoping: `examples/`, `scripts/`, `tools/` and `benchmarks/` relax the
  demo-code rules (docstring shape, `assert`, line length) but still enforce the
  defect-catching ones (`F`, `E9`).
