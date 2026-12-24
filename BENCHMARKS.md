# Benchmarks

Production-condition benchmarks run on real Hugging Face datasets through the
dshap Rust engine (`dshap_python`), exported into the standard dshap benchmark
manifest format (`row_id`, `content_hash`, `embedding`, `label`, `timestamp`).

## Hardware and toolchain

| Component | Value |
|---|---|
| CPU | 12th Gen Intel Core i5-1235U (12 logical CPUs, 15 W laptop part) |
| RAM | 7.73 GiB |
| OS | Windows 11, x86-64 |
| Python | 3.12.10 |
| Rust | release profile (`opt-level=3`, `lto=true`, `codegen-units=1`) |
| Window | 64 MiB, newline-aligned |

## What is measured

Each HF benchmark tier runs the complete pipeline:

1. Load a Hugging Face dataset split via the `datasets` library.
2. Export to `data.jsonl` (standard manifest records) + `vectors.npy` / `labels.txt`.
3. Stream `data.jsonl` through the Rust RFC 6962 Merkle engine (`streaming_ingest`).
4. Run exact KNN-Shapley valuation (`knn_shapley`, recurrence branch).
5. Optionally append near-duplicate clones and verify first-seen Sybil dedup
   zeros clones while preserving `Σ φ = ν_full`.

## Hugging Face results

> **IMDB withdrawn.** The sanity run read the first 5,000 rows of `stanfordnlp/imdb`.
> Those rows are all one class, so `ν_full = 1.0000` follows from the data order, not
> from the method. The IMDB row, its correctness bound, and the IMDB dedup check are
> removed. They will return only from a run on shuffled rows, with the class balance
> reported. The `ag_news` row has not been checked for label ordering; treat it the same
> way until it has been rerun on shuffled rows.


| Tier | Dataset | Rows | Classes | Tier type | ν_full | φ_sum | Ingest MiB/s | Valuation s | Peak MiB |
|---|---|---|---|---|---|---|---|---|---|
| Sanity | fancyzhx/ag_news | 120,000 | 4 | Semantic | 0.6959 | 0.6959 | 148.0 | 24.5 | 1,428 |
| Throughput | HuggingFaceFW/fineweb | 200,000 | 1,000 pseudo | Systems | 0.0012* | 0.0012 | 87.1 | 46.0 | 1,423 |

\* fineweb is unlabeled raw web text; pseudo-labels (`pseudo-<hash % 1000>`) are
derived so the pipeline can run. ν_full is not a semantic quality signal here —
fineweb is tiered as **systems** (streaming throughput + bounded memory), not
semantic valuation. See "Tier framing" below.

*Benchmarked on a 12-core CPU (Intel64 Family 6 Model 154 Stepping 4,
GenuineIntel), Rust release profile, NumPy 2.x with OpenBLAS. Your absolute
numbers will vary by hardware — reproduce on your machine via
`python scripts/bench_vs_python.py`.*

### Sanity tier — correctness bounds

Both semantic datasets preserve the Efficiency Axiom exactly (`Σ φ == ν_full`):

- **ag_news** (4-class): `ν_full = 0.6959`, `φ_sum = 0.6959` — well above the
  random-guess baseline of 0.2500, confirming real semantic geometry rather than
  coin-flip hash embeddings.

### First-seen Sybil dedup

_Withdrawn. The check ran on the IMDB sanity tier, which has the label-order problem
described above. It will return from a shuffled-row run._



## Tier framing

| Tier | Datasets | Purpose |
|---|---|---|
| **Semantic** | imdb, ag_news | Measures both speed **and** semantic data quality. ν_full > random proves real word-level geometry. |
| **Systems** | fineweb (unlabeled) | Measures streaming throughput, bounded RAM (≤ ~1.43 GiB), and O(N log N) scaling at 200k rows / ~3 GB. Not a semantic quality test — pseudo-labels only. |

This distinction matters: publishing fineweb's ν_full (= 0.0012) as a "quality"
number would be wrong — it reflects random pseudo-labels on unlabeled text, not
the engine's capability.

## Scaling

Validation set size `M` is held fixed at 1,000 (not a fraction of `N`), so
valuation scales as O(N log N), not O(N² log N):

| N rows | M validation | Valuation s | Peak MiB |
|---|---|---|---|
| 5,000 | 1,000 | 0.42 | 156 |
| 120,000 | 1,000 | 24.5 | 1,428 |
| 200,000 | 1,000 | 46.0 | 1,423 |

Peak RAM stays flat (~1.43 GiB) from 120k to 200k rows — bounded by query batch
size, not dataset size.

## Reproduce

```bash
# Build the PyO3 extension (maturin, or the manual DLL rename on Windows)
python -m venv .venv && . .venv/bin/activate   # Windows: .venv\Scripts\activate
maturin develop --manifest-path crates/dshap-python/Cargo.toml --release
pip install datasets scikit-learn

# Sanity tier: IMDB binary classification + first-seen dedup
python benchmarks/bench_hf.py --dataset stanfordnlp/imdb --split train \
    --max-rows 5000 --embed-model hashing --k 5 --run-dedup --validation-size 1000

# Throughput tier: ag_news multi-class
python benchmarks/bench_hf.py --dataset fancyzhx/ag_news --split train \
    --max-rows 200000 --embed-model hashing --k 10 --validation-size 1000 --precision float32

# Systems tier: fineweb unlabeled streamed subset
python benchmarks/bench_hf.py --dataset HuggingFaceFW/fineweb --split train \
    --max-rows 200000 --embed-model hashing --streaming --validation-size 1000 --precision float32
```

Outputs are written to `benchmarks/hf_runs/<dataset>/<timestamp>/summary.json`.

## Stylus vs EVM: local measurements

This section answers a narrower question than the one it appears to answer, so it
is worth separating the sub-questions explicitly.

| Question | Status |
|---|---|
| What does the same BN254 Poseidon permutation cost in EVM bytecode? | **Measured — below** |
| What does the escrow's `MerkleProof.verify` cost per tree level? | **Measured — below** |
| What does the Stylus WASM program cost on Arbitrum Sepolia? | **Pending — not deployed** |

The third row is not estimated, extrapolated, or scaled from the first two.
A Stylus figure requires a deployed program and a real transaction; this
repository has neither yet, so `benchmarks/artifacts/` stays empty rather than
holding a placeholder that could be mistaken for evidence.

### Toolchain and provenance for this section

| Component | Value |
|---|---|
| forge | 1.10.1 (`7c15a1dd0ca75f2b4d6d7961ac55aacbe5cf6378`) |
| solc | 0.8.20, `viaIR = true`, optimizer on |
| EVM | Foundry's local `revm` — **not** an Arbitrum node |
| Chain ID | none (no chain involved in these numbers) |
| Measurement | `gasleft()` deltas inside a Foundry test |

That last row is the main caveat: these are EVM **execution** gas units, not
transaction `gasUsed`. Arbitrum additionally charges an L1 data cost, and Stylus
programs are metered in *ink* which the chain converts. Quote these numbers as a
baseline, never as a Stylus verdict.

### BN254 Poseidon, EVM baseline

`contracts/test/bench/PoseidonSolidity.sol` is a **test-only** baseline generated
from the same round-constant and MDS tables the Rust implementation uses
(`scripts/gen_poseidon_solidity.py` reads `crates/dshap-stylus/src/poseidon_consts.rs`).
It is not a strawman: `contracts/test/PoseidonSolidity.t.sol` asserts it produces
the byte-identical digest the Rust code pins, on three inputs.

Parameters: `t = 3`, `RF = 8`, `RP = 57`, `x^5` S-box, full-width ARK (195
constants), state layout `[0, a, b]`.

| Measurement | gas |
|---|---|
| `hash2`, constant tables materialised into memory | 122,684 |
| `hash2` core, tables already in memory | 118,121 |
| Constant-table fill alone (204 words) | 4,727 |

The decomposition is asserted consistent to 2% by the test itself, so the three
figures cannot drift apart silently.

**These are not the floor for EVM.** The baseline loops over rounds and indexes a
memory-resident table. A hand-unrolled contract with the constants inlined as
literals would be meaningfully cheaper, at the cost of a far larger contract.
Rather than guess the gap, the breakdown is published so a reader can subtract
the table fill and judge. The honest reading is: Poseidon over BN254 on the EVM
costs *on the order of* 10^5 gas for one hash, which is why this is the operation
worth moving.

### `MerkleProof.verify` cost per tree level

This is the exact subroutine `IStylusVerifier.verify_oz_proof` must reproduce, so
it is the right denominator for a future Stylus comparison.

| Proof depth | Leaves | gas | marginal |
|---|---|---|---|
| 1 | 2 | 374 | — |
| 2 | 4 | 650 | 276 |
| 4 | 16 | 1,217 | 291 |
| 8 | 256 | 2,321 | 276 |
| 12 | 4,096 | 3,440 | 276 |
| 16 | 65,536 | 4,559 | 291 |

Cost is `374 + 276 × (depth − 1)` to within memory-expansion noise. 291 rather
than 276 appears at power-of-two memory boundaries. The test asserts every
observed marginal lies in `[270, 300]`, so a non-linear regression fails rather
than being averaged away.

Two things follow, and both cut against the "put everything on Stylus" framing:

1. A Keccak fold of depth ≤ 16 costs under 4,600 gas. Stylus has a fixed call
   overhead, so **Merkle verification is probably not worth moving** — the
   escrow's Stylus path exists because the interface is shared with the
   operations that are, not because this one is.
2. The interesting target is Poseidon (10^5 gas), and a Poseidon Merkle tree
   replaces the Keccak fold entirely rather than optimising it. That is the
   design decision `IStylusVerifier.poseidon_merkle_verify` encodes.

Publishing the unfavourable half of this is deliberate: a benchmark section that
only lists the operation where the technique wins is an advertisement.

### Filling in the pending Stylus row

Once a program is deployed, the numbers come from receipts, not from estimates:

```bash
# 1. Build and deploy the WASM program (Linux/macOS; see the Windows note below)
cargo stylus build --features stylus-sdk -p dshap-stylus
cargo stylus deploy --private-key-env DEPLOYER_PRIVATE_KEY \
    --endpoint https://sepolia-rollup.arbitrum.io/rpc

# 2. Record the address, then deploy the escrow pointing at it
export STYLUS_VERIFIER_ADDRESS=0x...
forge script contracts/script/DeployArbitrumSepolia.s.sol \
    --rpc-url $ARB_SEPOLIA_RPC --broadcast

# 3. Claim, then capture the raw receipt
cast receipt <TX_HASH> --rpc-url $ARB_SEPOLIA_RPC > benchmarks/artifacts/claim-stylus.json
```

`benchmarks/artifacts/` is committed as-is; a number in this table without a
corresponding receipt file beside it is a bug.

**Windows note.** The Stylus entrypoints cannot be compiled on a Windows/MSVC
host: `stylus-sdk` 0.4 hard-enables alloy's `native-keccak`, which declares an
`extern "C"` symbol that only exists when linking for the Stylus VM, so the SDK's
proc-macro crate fails with `LNK2019` before any crate code is checked. The
`stylus-wasm` CI job (`.github/workflows/ci.yml`, `ubuntu-latest`) is where that
gate is compiled. All verification logic lives outside the wasm gate so
`cargo test -p dshap-stylus` covers it on any platform.

## Reproduce

```bash
# Need a Stylus program on Arbitrum Sepolia, and a private key. Nothing below
# works without both — the escrow's constructor takes the verifier address.
export DEPLOYER_PRIVATE_KEY=...   # never commit this
export ARB_SEPOLIA_RPC=https://sepolia-rollup.arbitrum.io/rpc

cargo stylus build --features stylus-sdk -p dshap-stylus
cargo stylus deploy --private-key-env DEPLOYER_PRIVATE_KEY --endpoint $ARB_SEPOLIA_RPC
export STYLUS_VERIFIER_ADDRESS=0x...

forge script contracts/script/DeployArbitrumSepolia.s.sol \
    --rpc-url $ARB_SEPOLIA_RPC --broadcast --verify
```

`BENCHMARKS.md` quotes `gasUsed` from the resulting receipts and commits the raw
JSON under `benchmarks/artifacts/`. Until that has been done, the Stylus column
stays empty.

## Previous benchmarks

The original synthetic Merkle ingestion and KNN-Shapley microbenchmarks remain
in `scripts/bench_e2e.py`, `scripts/bench_vs_python.py`, and
`benchmarks/bench_knn.py`. The HF benchmarks in `benchmarks/bench_hf.py` are
the production-condition complement — real data, real scale, verified end-to-end.
