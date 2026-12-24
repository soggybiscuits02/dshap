# dshap

[![CI](https://github.com/soggybiscuits02/dshap/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/soggybiscuits02/dshap/actions/workflows/ci.yml)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)

`dshap` computes Shapley-value attribution for dataset rows — how much each row is
worth to a model — and emits a canonical, Merkle-committed payout manifest that a
contributor can prove against and an escrow contract can pay out from.

The estimator is not the interesting part; the guarantee is. Verification has
two levels, and only the second one checks the values:

- **Internal consistency** (`verify_manifest`, `dshap manifest verify`): the
  self-hash, Merkle root, basis-point apportionment and payee totals agree with
  each other. A manifest with a forged `phi` passes this check if its hashes are
  recomputed to match. It does not show the values are correct.
- **Independent re-execution** (`verify_knn_files`, `verify_manifest_from_data`):
  re-hashes the raw inputs, re-runs KNN-Shapley from the recorded parameters, and
  compares every `phi`, `payout_bps` and payee total. Same runner: bit-identical.
  Across platforms: within `rtol=1e-6`, `atol=1e-7`. kNN manifests only.

| Component | Language | Responsibility |
| :--- | :--- | :--- |
| `dshap-core` | Rust | Streaming Merkle ingestion, blocked-distance KNN-Shapley kernels, OpenZeppelin-compatible inclusion proofs |
| `dshap-engine` | Python | Estimators (exact / TMC / KNN), job orchestration, manifests, pruning, local HTTP API |
| `contracts/` | Solidity | `DatasetRegistry` (bonded challenges), `VerifiableDataEscrow`, `AnonymousClaimEscrow` |

The Python package is pure Python and installs with no toolchain. The Rust kernel
and the contracts are optional and additive: without them everything still works,
only slower and without on-chain settlement.

**Contents** — [Requirements](#requirements) · [Quickstart](#quickstart) ·
[Command line](#command-line) · [Optional components](#optional-components) ·
[What is verified](#what-is-verified) · [Operations](#operations) ·
[Engineering notes](#engineering-notes) · [Performance](#performance) ·
[Verification](#verification) ·
[Architecture](#architecture) · [Scope and limitations](#scope-and-limitations) ·
[Status](#status) · [Documentation](#documentation)

## Requirements

* **Python 3.11+** with NumPy 2.0+. Nothing else is required for the default
  path.
* **Rust** (stable) and `maturin` for the compiled KNN kernel — optional.
* **Foundry** for the contracts, **Nargo** for the zk circuit — optional.
* Extras: `[api]` for the HTTP server, `[text]` for sentence embeddings,
  `[tables]` for Arrow input.

`python tools/bootstrap.py --check-only` reports exactly what a machine is
missing; `python tools/bootstrap.py` installs the pieces it can and runs a smoke
test.

## Quickstart

```bash
git clone https://github.com/soggybiscuits02/dshap.git
cd dshap
pip install -e .          # numpy only; no Rust, no Foundry
dshap demo                # exact vs Monte Carlo on a synthetic game
```

Value a real CSV through the public job API — this is
[`examples/01_quickstart.py`](examples/01_quickstart.py), which prints a ranking
and then verifies its own manifest:

```bash
python examples/01_quickstart.py
```

```text
rows valued      : 30
permutations     : 200
efficiency error : 1.110e-16

rank        row_id         phi
   1    row-000021      0.0565
   2    row-000037      0.0530
   3    row-000012      0.0525
   4    row-000017      0.0450
   5    row-000019      0.0450
   6    row-000029      0.0445

manifest         : /tmp/.../manifest.json
merkle root      : d605e1e0af1c7d18c27f826237434eddc0762ea5f7f54838b2829e9282e43028
payout bps total : 10000 (must be 10000)
```

The `efficiency error` line is the invariant, not a statistic: the Shapley values
must sum to the value of the full coalition, and they do, to `1e-16`. The
`10000 bps` payout is the same identity expressed in the units the escrow
contract pays out.

## Command line

```bash
# Value a dataset. Every estimator writes values, and optionally a manifest.
dshap value knn   --data vectors.npy --labels labels.npy --k 10 --manifest out.json
dshap value tmc   --data dataset.csv --label-column label --permutations 200
dshap value exact --data small.csv   --label-column label        # exhaustive, n <= 16

# Build, check and prove a payout manifest. The check below is offline and needs
# no network access, but it only confirms internal consistency (see above).
dshap manifest build  --values values.json --out out.json
dshap manifest verify --manifest out.json    # internal consistency only
dshap manifest proof  --manifest out.json --row row-000021

# Independent re-execution (kNN manifests): re-hashes the raw inputs and re-runs KNN.
dshap manifest verify --manifest out.json --embeddings vectors.npy --labels labels.npy

# Precision and dedup are recorded in the manifest's run block and replayed on re-execution.
dshap value knn --data vectors.npy --labels labels.npy --k 5 \
    --precision float32 --sybil-epsilon 0 --manifest out.json

# Maintenance.
dshap prune       --values values.json --data dataset.csv --out-data kept.csv
dshap cache stats
dshap serve       --port 8787 --data-root ./data
```

`dshap --help` lists every command and flag. `--home DIR` (or `$DSHAP_HOME`)
selects the state directory; the default is `./.dshap`.

## Optional components

```bash
# Rust KNN kernel: 8-10x faster on large inputs, same numbers
pip install maturin
maturin develop --release --manifest-path crates/dshap-python/Cargo.toml
dshap value knn --data v.npy --labels l.npy --backend rust   # opt in explicitly

# HTTP API
pip install -e ".[api]"

# Contracts: 10,000-run stateful fuzzing
cd contracts && forge soldeer install && forge test --fuzz-runs 10000
```

`--backend rust` never falls back silently: if the extension is missing, the
request fails instead of quietly computing something else. `rust_backend_available()`
and `dshap value knn --backend numpy|rust` make the choice explicit.

## What is verified

Counts below come from CI on this commit. These are the commands CI runs;
`python tools/bootstrap.py --check-only` reports which prerequisites a machine is
missing.

| Suite | Command | Result |
| :--- | :--- | :--- |
| Python engine | `pytest` | **329 tests** collected; 317 pass and 12 skip without the compiled extension¹ |
| Lint | `ruff check .` | clean |
| Types | `mypy` (strict) | clean, 29 source files |
| Rust core | `cargo test --all --release` | 72 `#[test]` functions: efficiency conservation, thread-invariance, RFC 6962 + OpenZeppelin byte vectors |
| Stylus WASM | `cargo test -p dshap-stylus` | 45 `#[test]` functions: BN254/Poseidon parity, Merkle verification, ABI narrowing |
| Solidity | `forge test --fuzz-runs 10000` | 97 test functions: stateful invariants, reentrancy, double-claim, fee-on-transfer tokens, bonded-challenge lifecycle |

¹ Counts come from `pytest` on the locked environment (`uv sync --frozen`) before
the compiled extension is built. The 12 skips are seven cross-backend parity tests
and five that drive the Bittensor hook through the compiled kernel. CI builds the
wheel before pytest, so nothing is skipped there. Coverage is measured in CI only.

The full protocol runs in one command, including the Rust and Solidity suites:

```bash
python tools/bootstrap.py
docker build -t dshap:verify . && docker run --rm -v "$(pwd)":/workspace -w /workspace dshap:verify
```

Rust, Stylus and Solidity run in CI (`rust-core-and-invariants`, `stylus-wasm`,
`solidity-foundry-invariants`); the counts are of declared tests, not a local
run. Python coverage is gated at 75% so an untested module cannot land silently.

## Operations

### State and concurrency

Every job runs under a state directory (`--home`, `$DSHAP_HOME`, or `./.dshap`).
One state directory supports **one writer at a time**: a cross-process advisory
lock ([`src/dshap/lock.py`](src/dshap/lock.py)) serialises execution, and a
second process gets `LockUnavailableError` — HTTP `409` on the API — immediately
rather than blocking or corrupting the store. Point replicas at separate state
directories instead of sharing one over a network filesystem.

### Resource budgets

Jobs are rejected before they allocate:

| Variable | Default | Meaning |
| :--- | :--- | :--- |
| `DSHAP_MAX_ROWS` | `1000000` | Row cap per job |
| `DSHAP_MAX_MEMORY` | 60% of physical RAM | Byte budget for a job's projected footprint |
| `DSHAP_GIT_SHA` | `unknown` | Build identity recorded into manifests |

Exceeding a budget raises `AdmissionError` with the estimate and the limit, so a
scheduler can surface it before anything is written.

### HTTP API

`dshap serve` binds `127.0.0.1:8787` by default and is loopback-only by intent.
It refuses to bind a non-loopback address unless a bearer token is supplied
(`--token` or `$DSHAP_AUTH_TOKEN`); `--data-root` confines which files the API may
read. Request bodies are capped at 1 MiB and rejected while streaming, job
payloads are validated against the same schema as the CLI, and cancellation is
cooperative.

Terminate TLS and handle rate limiting at a reverse proxy in front of it; the
server itself implements authentication and input containment, not traffic
shaping. The request schema is in [`docs/API.md`](docs/API.md).

### Reproducibility and release

A tag (`v*`) triggers `publish.yml`, which re-runs lint, types and tests on the
tagged commit before publishing with PyPI trusted publishing (OIDC — no tokens
are stored in this repository). PyPI uploads are immutable, so the cheap gates
run first. PyPI receives Linux wheels; macOS and Windows build the optional
extension from source or take the wheels attached to the GitHub release.

The version is hand-edited in three places (`pyproject.toml`, the Cargo
workspace, `CHANGELOG.md`) and checked by `tests/test_release_metadata.py` before
a tag can exist. The procedure is in [`docs/RELEASING.md`](docs/RELEASING.md);
`./scripts/release.sh v0.4.0` drives it.

### On-chain deployment

The contracts are **pre-1.0 and unaudited**. Do not deposit real value.

[`ARBITRUM_SEPOLIA_DEPLOYMENT.md`](ARBITRUM_SEPOLIA_DEPLOYMENT.md) is the
deployment checklist for a full lifecycle run (registration → funding → claims →
double-claim reversion). Its address and transaction fields are placeholders
until filled from a real run;
`scripts/orchestrate_arbitrum_sepolia.py` drives that run with a burner key from
the environment, and `BENCHMARKS.md` quotes `gasUsed` from the resulting
receipts in `benchmarks/artifacts/`.

## Engineering notes

Five defects found while building this, each now pinned by a regression test.
They are recorded because each was invisible to the metric being watched at the
time.

**1. Conserving the total is not the same as distributing it correctly.** A
Quickselect-Abel "tail factorization" sorted only the top *L* neighbours and
spread the residual uniformly. It reproduced efficiency exactly
($\sum\phi = \nu_{\text{full}}$ to $10^{-16}$) and still produced **141%–333%**
relative $L^2$ error on individual payouts, with top-1% ranking overlap near
**0.57**. It survives only as a named experimental parameter;
`scripts/bench_frontier_accuracy.py` reproduces the negative result, and the
documented API cannot reach it.

**2. A parallel kernel leaked state between queries.** `rayon::map_init` reuses
per-thread scratch across items, and the per-query accumulator was never cleared.
On 4,000×400×64d, $\sum\phi$ came out as **5.05 / 2.50 / 0.795** at 1 / 2 / 4
threads instead of **0.195**. Every test ran one query per batch, so nothing
caught it. Both branches now zero the accumulator per query, pinned by
`multi_query_results_do_not_depend_on_batch_size`.

**3. Proofs must match the chain byte for byte.** The bridge implements
OpenZeppelin's double-hashed leaf
(`keccak256(bytes.concat(keccak256(abi.encode(index, account, bps))))`) and
sorted-pair hashing, pinned against Solidity-computed constants in
`test_oz_merkle_leaf_encoding` / `test_oz_merkle_root_encoding`. A one-byte
disagreement here is not a rounding error; it is a claim that reverts on-chain.

**4. Clearing reused scratch is only half the invariant.** The Sybil path hands
the kernel buffers sized for the full training set, then plays a smaller game
over the deduplicated rows and reuses those buffers for every query. The keys
were repacked for the smaller game and then the *whole* buffer was sorted, so
leftover keys from the previous query were pulled into the current one: an index
appeared twice, `sum(phi)` stayed plausible while every payout collapsed onto one
row (`phi = [1.0, 0, 0, 0]` against `nu_full = 0.5`), and on the parity fixture
correct values were scattered onto the wrong rows with the total intact. Every
read and sort is now confined to `keys[..n_unique]`, pinned by
`abel_kernel_ignores_reused_buffer_tail`, which drives the kernel through
deliberately dirtied oversized buffers.

**5. An off-by-one in the recurrence stranded ~11% of the value.** The Abel
kernel multiplied the difference between sorted positions `p` and `p + 1` by
`ratio[p + 1]` instead of `ratio[p]`, so payouts summed to `0.8212` against a
reported `nu_full` of `0.92`; with nothing deduplicated it also read one element
past the end of the ratio vector. Three fixtures cover it now. The original test
missed it because its `k = 3` fixture makes the two indices arithmetically
indistinguishable (`min(3,1)/1/3 == min(3,2)/2/3`).

## Performance

**KNN precision.** `float32` is the default for the Python path, with inputs
centred first. On a synthetic offset-coordinate test it matches `float64` to
6.6e-6 relative error and top-20 overlap 1.0. Use `--precision float64` as the
reference. The Rust kernel also centres its inputs before the f64 norm
expansion (its own offset failure was found by emulation, and a translation test
covers it in CI). The Rust kernel still packs distances as `f32` into its sort
key, so ties closer than one f32 ulp are broken by row index. Neither path has
been benchmarked for accuracy at scale.

`scripts/bench_vs_python.py`, same process, same data, median of several runs.
Absolute times depend on the machine. The table is a point-in-time record: it has
not been re-measured against the current tree, and the Rust side was not re-run
for this revision. Re-run `scripts/bench_vs_python.py` before quoting these
ratios.

The KNN baseline is `dshap.knn.exact.knn_shapley` (float64 by default, which is
the reference). The Merkle ingest baseline is a pure-Python SHA-256 leaf hash.

| Workload | Scale | Baseline | `dshap-core` | Speedup |
| :--- | :--- | :---: | :---: | :---: |
| Exact KNN-Shapley | 4,000×400×64d | 0.180 s | 0.019 s | **9.7×** |
| Exact KNN-Shapley | 25,000×500×64d | 1.870 s | 0.235 s | **7.9×** |
| Merkle ingest (pure-Python SHA-256 leaves) | 10⁶ rows (92.5 MB) | 1.390 s | 0.137 s | **10.1×** |

Ingestion is I/O-bound and swings between roughly 3.7× and 10.1× with page-cache
state. Gas figures are in [`BENCHMARKS.md`](BENCHMARKS.md).

## Architecture

```text
Layer 1  Rust core (crates/dshap-core)
├── knn.rs                 blocked-distance dgemm, bit-packed u64 sort, 4 Shapley kernels
├── merkle.rs              O(log N) RFC 6962 SHA-256 and OpenZeppelin Keccak-256 trees
├── provenance/bridge.rs   Hamilton 10,000-bps apportionment, OZ inclusion proofs
└── provenance/stream.rs   streaming ingestion, resumable checkpoint frontier

Layer 2  Python engine (src/dshap) + PyO3 (crates/dshap-python)
├── knn/exact.py           exact KNN-Shapley; NumPy or Rust backend, never a silent fallback
├── exact.py, tmc.py       exhaustive oracle (n <= 16), truncated Monte Carlo
├── aggregate.py           alpha-trimmed mean across validators, Hamilton bps settlement
├── manifest.py            canonical bytes, Merkle root, offline verification
├── ingest/                CSV, Hugging Face and streaming ingestion with row hashes
├── jobs.py, lock.py       job store, admission control, cross-process exclusive lock
└── api.py                 loopback API: bounded bodies, path containment, cancellation

Layer 3  Contracts (contracts/src)
├── DatasetRegistry.sol          bonded challenge window, abandonable challenges
├── VerifiableDataEscrow.sol     SafeERC20 + ReentrancyGuard + BitMaps, OZ Merkle proofs,
│                                immutable Stylus verifier with bounded try/catch fallback
├── ZkVerifiableDataEscrow.sol   IUltraVerifier gate over [datasetRoot, payoutRoot]
└── AnonymousClaimEscrow.sol     Poseidon nullifier anonymous claims, capped at the pool

crates/dshap-stylus   Rust WASM: verify_rfc6962_proof, apportion_hamilton_bps,
                      poseidon2_hash, verify_single_contribution
```

[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) covers module boundaries and data
flow in prose. The module map below is generated from this repository by
[gitdiagram](https://gitdiagram.com/soggybiscuits02/dshap):

[![Architecture diagram of soggybiscuits02/dshap](https://gitdiagram.com/soggybiscuits02/dshap/diagram.png)](https://gitdiagram.com/soggybiscuits02/dshap?utm_source=readme&utm_medium=picture)

## Verification

```bash
python tools/bootstrap.py                  # prerequisites + extension build + smoke test
python -m pytest                           # engine (coverage gate is CI-only)
python -m ruff check . && python -m mypy
cargo test --all --release                 # Rust core
cd contracts && forge soldeer install && forge test -vvv --fuzz-runs 10000
python scripts/gen_poseidon_solidity.py --check   # measured gas baselines, never hand-edited
```

## Scope and limitations

* **Task fit.** KNN-Shapley scores marginal utility against a labeled, scored or
  preference-annotated validation set. For unlabeled web-scrape data, pair it
  with a domain quality scorer — see `examples/bittensor_validator_hook.py`,
  which requires the compiled extension, and
  `examples/03_text_embeddings_knn.py`.
* **Challenge governance.** `registerDataset` enforces a payable bond and a
  timelocked challenge window; disputes are adjudicated by a configurable
  `disputeResolver` (default: the owner). This is a timelock plus
  skin-in-the-game gate, not a decentralized court.
* **Unaudited.** The contracts are pre-1.0 and have not been audited. See
  [`SECURITY.md`](SECURITY.md) for the threat model and reporting process.
* **Trusted verifier.** `ZkVerifiableDataEscrow` trusts its `IUltraVerifier`; a
  verifier that always returns `true` reduces the contract to the parent escrow.
  The derivation circuit at `research/shapley_derivation/src/main.nr` does not compile
  and no contract uses it (see [`docs/SECURITY.md`](docs/SECURITY.md) §10). The
  anonymous-claim circuit is `zk/src`.
* **Sybil resistance is geometric.** First-seen deduplication compares $L_2$
  distance in embedding space, so paraphrased duplicates, or embeddings from an
  untrusted client, can slip past the norm window. See
  [`docs/SECURITY.md`](docs/SECURITY.md) §14.
* **Not a privacy system.** Contributing a row means hashing it into a public
  Merkle tree; `AnonymousClaimEscrow` anonymises the *claim*, not the data.

### Validation set as economic objective

KNN-Shapley computes marginal utility strictly relative to the validation
queries $Q = \{(x_q, y_q)\}_{q=1}^{M}$, under uniform $1/M$ query averaging.
Per query, a training row $x_i$ at rank $\alpha(i)$ receives a contribution
whose step size decays as $1/\max(i, K)$. Rows within the top-$K$ neighbourhood
($\alpha(i) \le K$) of a validation point carry the largest payouts for that
point; rows far beyond it receive contributions that vanish as $1/i$. Rare or
out-of-distribution training data is therefore rewarded only if the validation
benchmark actively probes those edge-case regions. Data buyers and subnet
validators determine market incentives through their curation of $Q$; the
valuation engine is neutral with respect to what $Q$ contains.

## Status

Pre-1.0 (`0.4.0`). While the version is `0.x`, the `dshap` Python public
surface — CLI commands, `JobSpec`/`run_job`, helper signatures — may change in a
minor release; [`CHANGELOG.md`](CHANGELOG.md) records every break.

Two things are treated as stable even pre-1.0, because changing them would strand
funds or invalidate artifacts: **the manifest schema** and **the contract ABIs**.
Manifests written today stay verifiable, and deployed escrows keep working.

## Documentation

| Document | Contents |
| :--- | :--- |
| [`docs/MATH.md`](docs/MATH.md) | Estimators, invariants, error bounds |
| [`docs/MANIFEST.md`](docs/MANIFEST.md) | Canonical manifest schema, Merkle construction, payout rules |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Module boundaries and data flow |
| [`docs/SECURITY.md`](docs/SECURITY.md) | Threat model and hardening rules |
| [`SECURITY.md`](SECURITY.md) | How to report a vulnerability |
| [`docs/API.md`](docs/API.md) | HTTP API schema |
| [`docs/RELEASING.md`](docs/RELEASING.md) | Tag → verify → publish, and what each artifact is |
| [`BENCHMARKS.md`](BENCHMARKS.md) | Throughput and measured gas costs |
| [`docs/PRIOR_ART.md`](docs/PRIOR_ART.md) | What this builds on, and what it does not claim |
| [`LITEPAPER.md`](LITEPAPER.md) | Protocol design and economics |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | Development setup and the bar for a PR |
| [`CHANGELOG.md`](CHANGELOG.md) | What changed, and why |

## Contributing

`CONTRIBUTING.md` covers the loop: `uv sync --frozen --extra api`, the same
gates CI runs, and the rule that a bug fix lands with the regression test that
fails without it. Security reports go through [`SECURITY.md`](SECURITY.md), not
the issue tracker.

## License

Apache License 2.0 — see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).
