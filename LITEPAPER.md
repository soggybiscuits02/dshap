# dshap Technical Note: Streaming Dataset Provenance, Surrogate KNN-Shapley Valuation, and On-Chain Escrow

**Version:** 0.2.0  
**License:** Apache-2.0  
**Repository:** `https://github.com/soggybiscuits02/dshap`

## Abstract

Decentralized data pipelines and machine learning teams need practical tools to
(1) verify that a training dataset matches a committed cryptographic manifest
without exhausting system memory, (2) estimate per-row data utility on labeled
tasks without retraining models $O(2^N)$ times, and (3) distribute payments
proportionally on-chain without rounding insolvency.

`dshap` implements a three-part engineering pipeline:

1. **Bounded-Memory RFC 6962 Streaming (`dshap-core`):** Processes line-delimited
   datasets in 64 MiB `memmap2` windows using an $O(\log N)$ subtree
   accumulator (`MerkleAccumulator`), achieving ~673 MB/s throughput in ~68 MB
   of resident memory with crash-recoverable frontier checkpoints.

2. **Surrogate KNN-Shapley Valuation with First-Seen Deduplication:** Implements
   Jia et al.'s (2019) $O(M \cdot N \log N)$ backward recurrence for
   $K$-Nearest Neighbors classification and continuous regression surrogates,
   paired with timestamp-ordered first-seen deduplication and KNN
   label-consistency filtering.

3. **Largest-Remainder EVM Escrow (`VerifiableDataEscrow.sol`):** Maps
   non-negative contributor utility vectors onto the discrete 10,000-basis-point
   simplex via Hamilton's method and settles ERC-20 payouts against an
   OpenZeppelin sorted-pair `keccak256` Merkle tree gated by a challengeable
   `DatasetRegistry`.

This document specifies the mathematical formulations, system invariants, and
explicit trust and threat boundaries of the implementation.

## 1. Bounded-Memory RFC 6962 Streaming & Checkpoint Recovery

### 1.1 Domain-Separated Tree Definition

To prevent second-preimage attacks where a 64-byte leaf is confused with a
concatenation of two 32-byte internal nodes, `dshap` follows RFC 6962
(Certificate Transparency) domain separation over SHA-256:

$$\text{Leaf}(r_i) = \text{SHA256}\big(\texttt{0x00} \parallel \text{canonical}(r_i)\big)$$

$$\text{Node}(L, R) = \text{SHA256}\big(\texttt{0x01} \parallel L \parallel R\big)$$

where $\text{canonical}(r_i)$ strips trailing `\r\n` or `\n` delimiters so LF
and CRLF files yield identical roots. For $N$ leaves where $N$ is not a power of
two, the tree splits at the largest power of two strictly less than $N$:
$k = 2^{\lfloor \log_2(N - 1) \rfloor}$.

On-chain settlement uses OpenZeppelin's sorted-pair `keccak256` tree with
double-hashed leaves
`keccak256(bytes.concat(keccak256(abi.encode(index, account, bps))))`,
matching `VerifiableDataEscrow.computeLeaf` byte-for-byte.

### 1.2 $O(\log N)$ Subtree Accumulator & Frontier Checkpoints

Storing all leaf hashes in memory requires $O(N)$ RAM and makes periodic root
checkpointing $O(N^2)$. Instead, `MerkleAccumulator` maintains a stack of
complete binary subtree roots ("peaks") indexed by height $h \in [0, 64)$.
Whenever two subtrees of equal height $h$ sit at the top of the stack, they are
immediately folded into a single subtree of height $h + 1$:

* **Space Complexity:** At most $\lfloor \log_2 N \rfloor + 1 \le 64$ hashes
  ($2$ KiB) are held in the accumulator for any dataset size $N < 2^{64}$.
* **Crash Recovery (`checkpoint.rs`):** After each chunk, `dshap` writes the
  current record count, committed root, and the $\le 64$ subtree peaks to disk
  (`MerkleAccumulator::peaks()`). If a job is killed,
  `MerkleAccumulator::from_peaks()` restores the exact accumulator state and
  resumes hashing remaining chunks without re-reading prior bytes.

## 2. Surrogate KNN-Shapley Valuation & Copycat Defense

### 2.1 Scope of the KNN Surrogate

For a dataset $D = \{z_1, \dots, z_N\}$ and validation utility function
$\nu: 2^D \to \mathbb{R}$, the Shapley value $\phi_i(\nu)$ is the unique
attribution satisfying Efficiency, Symmetry, Dummy, and Additivity. Computing
exact Shapley values by retraining a deep neural network requires $O(2^N)$
training runs.

Following Jia et al. (2019), `dshap` replaces the downstream model with a
**$K$-Nearest Neighbors surrogate** operating on feature or embedding vectors
$x \in \mathbb{R}^d$ evaluated against a validation holdout set
$Q = \{(x_{\text{val}}^{(j)}, y_{\text{val}}^{(j)})\}_{j=1}^M$.

> **Important Scope Limitation:** This yields exact Shapley values *for the KNN
> surrogate*, not for neural network gradient descent or RLHF policy
> optimization. It is effective when embeddings and labels/scores naturally
> capture task quality (e.g., classification, tabular curation, annotation, or
> preference scoring) and ineffective for unlabeled raw web scraping where
> freshness or provenance authenticity are the primary objectives.

### 2.2 First-Seen Deduplication (`filter_first_seen_unique`)

In open data markets, KNN-Shapley is vulnerable to **copycat and clone-account
farming**: if an attacker copies a high-value row $x_i$ (or perturbs it within a
small radius $\epsilon$) across $c$ Sybil accounts, the clones enter the
top-$K$ neighborhood of validation queries and capture up to
$\frac{c}{c+1}$ of the original author's payout. Simply dividing cluster
payouts by $\frac{1}{c+1}$ still transfers $\frac{c}{c+1}$ of the reward to
the copiers.

`dshap` resolves this by enforcing **Timestamp-Ordered First-Seen Priority
*before* the KNN recurrence**:

1. Training rows are ordered by their commitment timestamp (earliest first).
2. Any row $j$ whose Euclidean distance to an earlier retained row $i < j$
   satisfies $\|x_j - x_i\|_2 \le \epsilon$ is marked as a duplicate, removed
   from the candidate neighbor set $D_{\text{dedup}}$, and assigned
   $\phi_j = 0$.
3. Only the surviving unique set $D_{\text{dedup}}$ of size $N' \le N$
   participates in the KNN ranking and backward recurrence.

**Properties:**

* The earliest author $i$ retains $100\%$ of the point's marginal value.
* All later exact copies and $\epsilon$-ball clones receive $0$ bps and cannot
  crowd honest neighbors out of the top-$K$ window.
* Efficiency holds exactly over the deduplicated dataset:
  $\sum_{i=1}^N \phi_i = \nu(D_{\text{dedup}}) - \nu(\emptyset)$.

### 2.3 Backward Recurrence and Utility Kernels

For each validation query $q = (x_{\text{val}}, y_{\text{val}})$, distances
$\|x_i - x_{\text{val}}\|_2^2 = \|x_i\|_2^2 + \|x_{\text{val}}\|_2^2 -
2\langle x_i, x_{\text{val}}\rangle$ are computed over $D_{\text{dedup}}$ via
blocked DGEMM (`matrixmultiply::dgemm`) and sorted in ascending order
$\alpha_1, \dots, \alpha_{N'}$ (ties broken deterministically by index).

For any bounded utility kernel $u(y_i, y_{\text{val}})$
(`DiscreteMatch`, `ContinuousL1`, `GaussianRBF`, or `DirectScore`), the exact
single-query Shapley values follow the backward recurrence:

$$\phi_{\alpha_{N'}}(q) = \frac{u(y_{\alpha_{N'}}, y_{\text{val}})}{N'}$$

$$\phi_{\alpha_r}(q) = \phi_{\alpha_{r+1}}(q) + \frac{u(y_{\alpha_r}, y_{\text{val}}) - u(y_{\alpha_{r+1}}, y_{\text{val}})}{K} \cdot \frac{\min(K, r)}{r}, \quad r = N'-1, \dots, 1$$

Averaging over $j = 1, \dots, M$ in parallel via Rayon with thread-local
scratch buffers yields the global vector
$\Phi = \frac{1}{M}\sum_{j=1}^M \phi(q^{(j)})$.

### 2.4 Measured Performance & One Rejected Approximation

On $25{,}000 \times 500 \times 64$-dimensional float64 data, this exact kernel
runs in **0.235 s** versus **1.87 s** for the vectorized NumPy reference
(`dshap.knn.exact`) on the same machine — **7.9$\times$** (7.9–9.0$\times$
across repeated runs); at $4{,}000 \times 400 \times 64$d it is **9.7$\times$**
(8.2–9.7$\times$) — and the outputs match the reference to $\sim 10^{-7}$
absolute, with identical $K$-neighbour sets and ties broken by row index. The
gain comes from `dgemm` distances, $O(N)$ per-thread scratch instead of an
$O(M \cdot N)$ `argsort` matrix, and a register-packed recurrence that sorts
$(\text{distance}, \text{index})$ pairs as a single `u64` array with no
indirection. Results are independent of the Rayon thread count and reproducible
to $\sim 10^{-19}$ run to run.

#### Rejected Approximation: Abel Tail Factorization

We implemented and benchmarked a Quickselect-Abel "tail factorization" that
sorts only the top $L$ neighbours and allocates the residual uniformly over the
unsorted tail, promising $O(N + L\log L)$ per query.

It conserves Efficiency exactly (drift $\sim 10^{-16}$), which made it
tempting — but against the exact path it produced **141%–333% relative $L^2$
error** (top-1% ranking overlap near **0.57**), i.e. a correct total distributed
almost arbitrarily. It was also *slower* (0.259 s vs 0.232 s at
$N = 25{,}000$, $L = 128$) because sorting was never the bottleneck.

The negative result is kept in the repository rather than deleted silently:
the motivating argument is superficially convincing and would otherwise be
re-proposed. Reproduce with `scripts/bench_frontier_accuracy.py`.

### 2.5 Thread-Invariance Regression & Fix

During benchmarking we discovered that results depended on the Rayon thread
count. `knn_shapley_with_utility` uses `rayon::map_init` whose per-thread
scratch state is reused across items. The per-query $\phi$ accumulator was
never cleared, so every query's result carried the running total of all earlier
queries that thread had handled. On a $4{,}000 \times 400 \times 64$d run the
Efficiency invariant $\sum\phi$ came out as **5.05 / 2.50 / 0.795** for 1 /
2 / 4 threads; the correct value is **0.195**.

Tests missed it because they use one query per batch. Fixed by zeroing the
accumulator per query in both kernel branches, plus a regression test
(`multi_query_results_do_not_depend_on_batch_size`) that forces a 2-thread pool
and compares `batch=m` against `batch=1`. Verified to fail before the fix
($\phi[0]$: 0.1496 vs 0.0160) and pass after.

### 2.6 Combining KNN-Shapley with Label-Consistency Filtering

Empirical testing on noisy social/scraped datasets shows that negative
KNN-Shapley values alone catch only a fraction of mislabeled or spam rows when
the validation neighborhood is sparse. In production pipelines
(`examples/bittensor_validator_hook.py`), `dshap` pairs KNN-Shapley with a
direct **KNN label-consistency check** (zeroing rows whose label disagrees with
their $K$ nearest validation neighbors) before aggregating payouts per
contributor.

## 3. Multi-Validator Aggregation & On-Chain Settlement

### 3.1 Trimmed Aggregation and Holdout Trust (`aggregate.py`)

Because KNN-Shapley scores depend on the validation holdout set $Q$, a single
validator choosing $Q$ has unilateral control over payouts. When $V$
validators independently score contributors against separate holdout sets
$Q_1, \dots, Q_V$, `trimmed_aggregate` computes the coordinate-wise
$\alpha$-trimmed mean (discarding the lowest $\lfloor \alpha V \rfloor$ and
highest $\lfloor \alpha V \rfloor$ scores per contributor).

**Bounded Sensitivity:** Trimming prevents a colluding minority ($< \alpha V$
validators) from arbitrarily inflating a contributor's score, bounding their
maximum impact to the inter-quantile spread of the honest validators. When
honest validators have non-zero variance, a colluding validator can still shift
allocations within that honest spread (e.g., $\sim 100$ bps in 5-validator
tests).

### 3.2 Hamilton Apportionment (`bridge.rs`)

To map continuous scores $\Phi \in \mathbb{R}^N$ into integer basis points for
smart contract settlement:

1. Negative and zero scores are clipped: $\tilde{\Phi}_i = \max(0, \Phi_i)$.
2. If $\sum_{i=1}^N \tilde{\Phi}_i = 0$, all contributors receive $0$ bps
   (no equal-split fallback).
3. Otherwise, exact quotas $q_i = 10{,}000 \cdot \frac{\tilde{\Phi}_i}{\sum_j
   \tilde{\Phi}_j}$ are split into integer floors $\lfloor q_i \rfloor$ and
   fractional remainders $r_i = q_i - \lfloor q_i \rfloor$.
4. The residual $R = 10{,}000 - \sum_{i=1}^N \lfloor q_i \rfloor$ is
   distributed by awarding $+1$ bps to the $R$ contributors with the largest
   remainders $r_i$ (tie-broken by ascending index).

### 3.3 Dual-Tree Separation and Solidity Escrow (`contracts/`)

Off-chain dataset manifests use `Rfc6962Sha256Root`, while on-chain ERC-20
settlement (`VerifiableDataEscrow.sol`) uses `OzKeccak256Root`. Both tree types
use commutative sorted-pair hashing $\text{keccak256}(\min(L, R) \parallel
\max(L, R))$, matching OpenZeppelin `MerkleProof.verify`.

#### Leaf Construction (double-hashed, second-preimage resistant)

Requires a validated 20-byte Ethereum address per contributor and computes:

$$\text{Leaf}_i = \text{keccak256}\Big(\text{keccak256}\big(\text{abi.encode}(\text{index}_i, \text{account}_i, \text{bps}_i)\big)\Big)$$

The inner hash prevents a 64-byte internal-node concatenation from being
reinterpreted as a leaf preimage. `index` is the leaf's position in the
canonically sorted tree, so two contributors sharing `(account, bps)` still get
distinct leaves. The Rust bridge (`compute_oz_leaf_hash`, `oz_hash_pair`) is
pinned byte-for-byte to Solidity-computed constants in
`test_oz_merkle_leaf_encoding` / `test_oz_merkle_root_encoding`.

#### `VerifiableDataEscrow` — Stylus Interop (`contracts/src/IStylusVerifier.sol`)

The escrow constructor takes an optional immutable `stylusVerifier` address (10th
argument). When non-zero, `_verifyPayoutProof` first issues a bounded
`staticcall` (`STYLUS_GAS_DENOMINATOR = 2`, so half the remaining gas) to
`IStylusVerifier.verify_oz_proof`. On `true` the Solidity `MerkleProof.verify`
loop is skipped (gas saving); on `false` or `revert` the contract falls back to
its own `MerkleProof.verify`, which is authoritative. `useStylus()` is derived
(`stylusVerifier != address(0)`) so the two can never disagree.

Trust boundary: the fallback guarantees availability and sound rejection — a
broken or missing Stylus verifier can never change who gets paid, only cost gas.
The Stylus result is accepted as authoritative on `true`, so `stylusVerifier` is
a deployment-time trust assumption, mitigated by immutability and a pre-deploy
code-length check (`stylusVerifier.code.length > 0`). `StylusInterop.t.sol`
includes a 5,000-run differential fuzz proving the honest Stylus path agrees
with `MerkleProof.verify`, plus a test pinning the documented hazard that an
unconditional-`true` verifier admits invalid proofs.

| Invariant | Mechanism |
| :--- | :--- |
| ERC-20 transfer safety | `SafeERC20` (`safeTransfer`, `safeTransferFrom`) — handles non-standard tokens (USDT, BNB) that return `void` or `false` |
| Reentrancy | `ReentrancyGuard` (`nonReentrant`) on all state-changing functions; CEI ordering (state written before token transfer) |
| Claim tracking | `BitMaps.BitMap` (1 bit per claim index, ~2,500 gas warm, strict index boundary) |
| Payout cap | `totalClaimedBps <= 10_000` — prevents overpayment even with a buggy proof |
| Claim window | `expiryTimestamp`; claims revert with `ClaimWindowClosed` after expiry |
| Fund recovery | `sweepUnclaimed(recipient)` — depositor only, after `expiryTimestamp + gracePeriod`, returns the full remaining balance (the previous `totalBudget - totalClaimed` reserve caused a permanent lockup) |
| Zero-bps leaves | Can be marked claimed without a token transfer (no brick on zero-amount transfers) |

#### `DatasetRegistry` — Bonded Challenge Window

`registerDataset(root, challengeDuration)` is `payable`: it enforces
`minChallengeDuration` and `minChallengeBond`, computes
`datasetId = keccak256(root, sender, timestamp)`, and returns it to the escrow.
The bond is refunded on `finalizeDataset` (after the challenge window elapses
without a challenge). A challenge can be opened during the window by anyone
posting a matching `minChallengeBond` counter-bond via `challengeDataset`;
adjudication is then performed by the configurable `disputeResolver`
(defaulting to the owner) via `resolveChallenge(datasetId, upheld)`. If upheld,
the submitter's bond is forfeited to the challenger and the dataset is
invalidated; if rejected, the challenger's bond is forfeited to the submitter
and the dataset is finalized. Roots are immutable per registration — a
corrected dataset must be registered as a new record.

Bonds are paid by pull, not push. Every settlement credits `claimableBonds`,
and the owner calls `withdrawBonds()`. A receiver whose `receive` reverts
therefore cannot block a lifecycle transition; it can only fail its own
withdrawal. If the resolver never answers, anyone may call `abandonChallenge`
after the resolution deadline. Both bonds are credited back to their owners and
the dataset becomes valid again.

`isValidDataset(datasetId, expectedRoot)` returns `true` **only** when
`finalized && !invalidated && !challenged && root == expectedRoot`. Claims
against a root still inside its challenge window revert with
`ChallengeWindowClosed` — this prevents a malicious submitter from registering
a fake root and draining an escrow before the dispute period expires.

#### `ZkVerifiableDataEscrow` — Proof-Gated Subclass

`ZkVerifiableDataEscrow` extends `VerifiableDataEscrow` and adds
`verifyShapleyProof(bytes proof)`, which verifies an `IUltraVerifier` proof over
`[datasetRoot, payoutRoot]` before any claim is allowed. The verifier is
trusted; a malicious verifier that always returns `true` reduces the contract
to the parent escrow. The proof does not bind `address(this)` or
`totalBudget`, so one valid proof can be replayed into any other escrow
constructed with the same `(datasetRoot, payoutRoot)` pair — that is harmless
for the payout tree itself but means the proof does not bind the funding.
Adding `address(this)`/`totalBudget` to the public inputs is the fix, and it
requires a circuit change.

The Noir circuit is implemented at `research/shapley_derivation/src/main.nr` with a
Rust witness generator in `crates/dshap-core/src/zk.rs` (BN254 Poseidon hash,
OpenZeppelin sorted-pair Merkle verification, integer backward recurrence). It
proves that `payoutRoot` was correctly derived from `datasetRoot` via the
double-hashed leaf tree, without revealing individual contributor entries.

The original Poseidon-nullifier anonymous-claim path is preserved as a separate
contract, `AnonymousClaimEscrow` (with `SafeERC20`, `ReentrancyGuard`, and an
aggregate `totalClaimedBps` cap), so both cryptographic primitives remain
cleanly decoupled.

## 4. Zero-Knowledge Gates

`ZkVerifiableDataEscrow` extends `VerifiableDataEscrow` and adds
`verifyShapleyProof(bytes proof)`, which verifies an `IUltraVerifier` proof over
`[datasetRoot, payoutRoot]` before any claim is allowed. The `IUltraVerifier`
interface is defined in `contracts/src/IUltraVerifier.sol`; the contract treats
a verifier `revert` as a bug (not a rejection) and requires `verify` to return
`false` on invalid proofs.

The original Poseidon-nullifier anonymous-claim path is preserved as a separate
contract, `AnonymousClaimEscrow` (`SafeERC20`, `ReentrancyGuard`, aggregate
`totalClaimedBps` cap), so the ZK derivation gate and the anonymous nullifier
primitive remain cleanly decoupled.

**Trust boundary:** the verifier is trusted — a malicious verifier that always
returns `true` reduces `ZkVerifiableDataEscrow` to the parent escrow. No witness
generator or live `UltraVerifier.sol` is wired end-to-end yet; the Noir circuit
in `research/shapley_derivation/` defines the circuit structure for the derivation
proof, and `crates/dshap-core/src/zk.rs` provides the Rust-side witness
generator. Wiring a live verifier requires Noir compilation and deployment, and
is planned for a future release.

## 5. Verification

Counts are of test functions declared in source, which anyone can recount
with `grep`. They are executed by the CI jobs named in the last column.

| Layer | Tests | What they pin down | CI job |
| :--- | :--- | :--- | :--- |
| **Layer 1: Rust core** | 68 | Efficiency ($\sum \phi = \nu_{\text{full}}$ to $10^{-16}$), thread-invariance ($10^{-19}$), RFC 6962 vectors, OZ Keccak byte-parity, ZK witness generator | `rust-core-and-invariants` |
| **Layer 1b: Stylus WASM** | 45 | BN254 Fr Montgomery arithmetic, Poseidon t=3/RF=8/RP=57 parity vs `light-poseidon`, OZ/RFC6962 Merkle, spot-check error codes, ABI word narrowing | `stylus-wasm` |
| **Layer 2: Python & PyO3** | 259 | Zero-copy C-contiguous gates, 4-stage Bittensor hook, $\alpha$-trimmed validator aggregation, Sybil dedup, manifest/Merkle parity, job locking | `python-quality`, `python-engine` |
| **Layer 3: Solidity & fuzz** | 97 | Stateful invariant fuzzing ($10{,}000$ runs), reentrancy, double-claim, fee-on-transfer deposits, bonded-challenge lifecycle, Stylus interop fallback, Poseidon gas baseline | `solidity-foundry-invariants` |

```bash
cargo test --all --release          # Rust core + stylus, 117 test functions
pytest                              # Python engine: 264 with the built extension (252 pass + 12 skip without it)
cd contracts && forge soldeer install && forge test -vvv --fuzz-runs 10000
```

## References

1. R. Jia et al., "Efficient Task-Specific Data Valuation for Nearest Neighbor
   Algorithms," *PVLDB*, vol. 12, no. 11, pp. 1610–1623, 2019.
2. B. Laurie, A. Langley, and E. Kasper, "Certificate Transparency," *RFC 6962*,
   IETF, 2013.

## License

Licensed under the **Apache License, Version 2.0** (`LICENSE`).
