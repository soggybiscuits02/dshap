# Security posture

Valuation engines sit next to proprietary datasets, so the threat model is not
only "external attacker" — it is "the service is asked to do something that
executes untrusted code or eats all the memory on the box".

## Rules

### 1. Loopback by default

`dshap serve` binds `127.0.0.1:8787`. Binding any non-loopback address without a
token is a startup failure, not a warning. A warning in a log file is not a
security control.

The token comes from `--token` or `DSHAP_AUTH_TOKEN`; comparison uses
`hmac.compare_digest`. When no token is configured the API only accepts loopback
connections.

### 2. No arbitrary code execution

The API accepts **only whitelisted model specs**: `ridge` and `centroid`. It
never accepts an import path, a dotted class name, or a pickle. Unknown job
fields are rejected rather than ignored, so a request cannot smuggle a
`python_import` key past validation.

The KNN path reads `.npy` arrays and labels; it does not execute object arrays or
unpickle. Embedding files are treated as data, not code.

### 3. Admission control before compute

Estimated peak memory is a function of row count, embedding dimension, query
batch size and estimator. Jobs whose estimate exceeds the budget are rejected
*before* any training starts.

| Variable | Meaning | Default |
|---|---|---|
| `DSHAP_MAX_MEMORY` | memory budget in bytes | 60% of physical RAM |
| `DSHAP_MAX_ROWS` | maximum input rows | 1,000,000 |

One heavy job at a time: the API holds a global execution lock. An OOM kill
halfway through a two-hour run is a worse outcome than a fast rejection.

### 4. Request body limit

POST/PUT/PATCH bodies are counted as they stream through ASGI and rejected with
`413` once they exceed `max_body_bytes` (default 1 MiB). The limit is enforced
before JSON parsing, so a request cannot make the server allocate an unbounded
body first. It is configurable per app for callers that legitimately need larger
specs.

### 5. Path containment

Every path from a request is resolved and checked for containment in the
configured data root using path semantics
(`Path.resolve().relative_to(root.resolve())`), never string prefixes — `../`
and symlinks both defeat prefix checks. The default root is `<home>/data`.
Missing files are 404; escapes are 403.

### 6. No uploads

v1 has no multipart upload endpoint. The API reads files that already exist under
the data root. That removes the entire class of "parse this attacker-controlled
body into memory" bugs, and the caller can pre-place data with normal filesystem
permissions. Row-count and memory caps still apply to those files.

### 7. Minimal core

`import dshap` pulls NumPy only. FastAPI and Uvicorn live in `[api]`;
sentence-transformers lives in `[text]`; pyarrow lives in `[tables]`. A library
user should never inherit a web server or a model download.

### 8. Verifiable outputs

Every job writes a canonical `manifest.json`. Two checks exist, and they answer
different questions:

- `verify_manifest` / `dshap manifest verify` check **internal consistency only**:
  the self-hash, Merkle root, basis-point apportionment and payee totals agree
  with each other. A producer who rewrites a `phi` and recomputes every hash
  passes this check. It proves nothing about whether the values are correct.
- `verify_manifest_from_data` / `verify_knn_files` (kNN manifests) **re-execute**
  the valuation from the raw inputs. The raw bytes must match the recorded file
  hash and the dataset Merkle root. Every `phi` must match within
  `rtol=1e-6, atol=1e-7` (bit-identical on the same runner), and every
  `payout_bps` and payee total must match within `bps_tolerance` (default 0).
  Exact-estimator manifests cannot be re-executed this way.

Reuse and proof endpoints verify the manifest's internal consistency before
serving it, so a modified artifact cannot be laundered through a stale job row.
The re-execution check is not run by the API and has no CLI flag yet.

### 9. Pruning write boundary

Pruning is the one operation that writes a derivative dataset. It is constrained
on both sides:

- **Inputs.** A prune request names a completed job, and the API re-verifies that
  job's manifest before reading `values.json`. The original data path in the
  stored spec is re-checked for containment in the data root, and pruning only
  reads from it.
- **Policy.** Exactly one of `negative`, `bottom-pct`, or `threshold` is
  accepted; unknown fields and unknown policies are rejected with 400. The drop
  count for `bottom-pct` is clamped to `[1, n − 1]`, so a request cannot erase the
  dataset.
- **Outputs.** Every file is written under `DSHAP_HOME/runs/<job_id>/pruned/`.
  No caller-supplied output path is honoured by the API. The CLI writes to
  explicit user paths because it runs with the user's own filesystem authority.
- **No new code path.** Pruning never loads a model, never imports user code, and
  never retrains. It reads a values table, computes a keep mask, and copies rows.

The `pruned/report.json` file is canonical and derived from the original values
file, so a third party can recompute the same mask. It is not covered by the
original Merkle manifest; if a payout depends on a pruned set, rebuild a manifest
over the filtered `values.json` rather than treating the report as a signature.

## 10. ZK claim circuit (Noir)

`zk/src/main.nr` is the anonymous-claim circuit. The separate
`research/shapley_derivation/` circuit is **not** a working component; see the status
below. What the anonymous-claim circuit proves, exactly:

- **Leaf commitment**: `Poseidon(secret, dataset_id, shapley_bps, recipient)` is
  inside the Merkle root. Because `recipient` is *inside* the leaf, a proof
  cannot be replayed to redirect payout to a different address — swapping the
  public `recipient` input changes the reconstructed leaf and fails the Merkle
  root assertion.
- **Nullifier**: `Poseidon(secret, dataset_id)` proves one claim per
  (secret, dataset) pair without revealing identity. It deliberately does NOT
  include `recipient`; otherwise one secret could claim once per recipient and
  drain the pool.
- **Range checks**: `shapley_bps` is constrained to `(0, 10000]` and
  `recipient` to the uint160 address space, matching the on-chain truncation.

Verification status, anonymous claim circuit (`zk/src`):

- Compiles under `@noir-lang/noir_wasm` 1.0.0 with `poseidon` v0.4.0 (checked in
  an earlier session). It does not compile under noir_wasm 0.33 or 0.39:
  `poseidon` v0.4.0 needs a compiler at or above 0.34, and 0.39 fails to parse
  parts of it.
- CI job `noir-anonymous-claim` runs `nargo compile` and `nargo test` (which runs
  `test_claim_flow_happy_path`) with the pinned Noir 1.0.0 release asset. The job
  was added with the research move and has **not yet produced a green run**. Treat
  the circuit as unverified under `nargo` until it does.
- No proof has been generated against this circuit. It has not been audited. Do
  not deploy with real value.

Verification status, derivation circuit (`research/shapley_derivation`): **does not
compile.** Under noir_wasm 1.0.0 it fails on an undefined `keccak256`, an
undefined `MAX_PROOF_DEPTH`, Field-typed comparisons, and duplicate definitions.
Its header states an RFC 6962 dataset root, but the code computes SHA-256 over
raw field values, so the header and the code disagree. Nothing in `contracts/`
references it. Treat it as an unfinished design sketch. No CI step compiles it.

What the circuit does **not** prove is considered in the next section.

Note: the nullifier scheme changed at v0.1.0 hardening (the recipient was
previously an unconstrained public input — a no-op `recipient * recipient` line
constrained nothing). Any proofs generated against the old circuit are invalid.

## 11. The oracle gap: off-chain valuation

**The honest one-liner: dshap proves *which bytes* were committed, not that the
Shapley numbers in them are correct.**

The Merkle root binds the manifest: anyone can check that a given
`shapley_bps` was in the committed set. Nothing binds that number to a correct
execution of the KNN-Shapley estimator. A dishonest coordinator can commit
inflated basis points to sybil rows (or to themselves) and the chain will
happily pay out on the committed numbers.

Mitigations, in increasing order of strength:

1. **Public reproducibility (shipped).** The manifest, the row hashes and the
   estimator are public; any auditor can recompute the phi values and compare
   against the committed bps. Misbehavior is *detectable*, not *prevented*.
2. **Challenge window (partially shipped).** `DatasetRegistry` has a
   `challengeDataset` / `resolveChallenge` path. Bonds are pull-withdrawn via
   `withdrawBonds()`, and an unresolved challenge can be expired by anyone via
   `abandonChallenge` after the deadline. Today the resolver is a governance
   hook only; there is no in-contract verifier of a recomputation. Wiring a
   challenger that submits one incorrect row's phi with an execution trace and
   gets the root slashed is the natural next step.
3. **ZK proof of the backward recurrence.** The O(N log N) KNN ordering and the
   O(N) backward recurrence can in principle be proven in-circuit, but proving
   time for real $N$ makes this impractical today. A cheaper target: commit
   the *sorted neighbor indices and distances* (a Poseidon tree), and prove
   only the O(K) recurrence over them per contributor. Open problem, tracked
   in `docs/MATH.md` §embedding space.
4. **Fraud proofs over the recurrence only.** If row i's neighbor list deviates,
   reveal it and recompute. O(log N) work per challenge. Not implemented.

Bottom line: until (2) or (3) ships, dshap is an **auditable** system, not a
trustless one. The payout math binding `sum(shapley_bps) == 10000` is enforced
by construction off-chain and checked by the `.t.sol` invariants; correctness
of the estimator itself remains coordinator-attested.

## 12. Embedding space commitment

KNN-Shapley over learned embeddings is meaningless unless everyone agrees on
the embedding space. `x' = P(x)` for a projection $P$ (e.g. seeded random
projection or a Matryoshka slice) changes neighbor sets and therefore phi.

The manifest must therefore pin, before any root is computed:

| Field | Meaning |
|---|---|
| `embedding.transform` | e.g. `raw`, `random_projection.v1`, `matryoshka-slice` |
| `embedding.seed` | seed for the random projection matrix |
| `embedding.dim_out` | 64 or 128 (fixed) |
| `embedding.source` | model id/revision the embeddings were produced with |
| `embedding.hash` | hash of $P$ (or of the model weights digest) |

Verifiers must refuse manifests missing this block. The Rust engine does not
yet enforce it — v1.1 work; until then, two coordinators embedding the same
corpus with different models will produce different roots, and nothing will
flag that as an error. This is a silent failure mode, document it as such in
any integration guide.

## 13. Validator holdout centralization & multi-validator aggregation

**The honest one-liner: a holdout set is a secret held by one party; whoever
holds it can steer payouts.**

Producing a basis-point vector requires evaluating neighbours against a set of
validation queries `(Q, q_y)`. If one validator chooses `Q`, it can favour its
own contributors; if `Q` is static and public, contributors overfit to it
(Goodhart's law). Revealing it after commitment is not enough if the revealing
party can still bias its scoring of other contributors.

Mitigations, in increasing order of strength:

1. **Commit-reveal holdout epochs.** Miners commit dataset Merkle roots at
   block `T0`; only after `T0` closes do validators reveal the holdout seed /
   slice (drawn from a locked benchmark pool or a VRF beacon). Overfitting to
   `Q_epoch` is impossible because the dataset root was locked before `Q`
   existed. This bounds adaptivity but not outright collusion in scoring.
2. **Multi-validator quorum with coordinate-wise trimmed mean** (implemented in
   `dshap.aggregate.trimmed_aggregate`). `V` independent validators score every
   contributor on their private holdout. Per contributor, the lowest and
   highest `floor(alpha * V)` scores are discarded (`alpha = 0.2` by default),
   the survivors are averaged, and the vector is re-apportioned to exactly
   10,000 bps by Hamilton's largest-remainder method. A colluding minority of
   up to `alpha` of validators cannot move a single contributor's allocation.
3. **Locked benchmark pool.** Draw `Q_epoch` from a pre-committed, versioned
   benchmark registry (weights + hash in the escrow's constructor args). This
   removes per-epoch judge shopping entirely.

What this does NOT solve: a *majority* coalition of validators can still steer
payouts; nothing here proves the *training* itself was run (only that rows
score well on holdout queries). Treat the holdout as a dispute window input:
`DatasetRegistry`'s challenge path should remain the ultimate backstop.

## 14. Sybil and paraphrase resistance (contribution-level)

Exact KNN-Shapley is sybil-fragile: `c` clones of one high-value row would
occupy `c` neighbour slots and dilute honest contributors. The engine supports
an opt-in discount (`sybil_epsilon` in `knn_shapley` / `knn_shapley_utility`,
`sybil_epsilon` keyword in `dshap.knn.knn_shapley`) implemented as **first-seen
winner-take-all**:

1. Rows are visited in index order, i.e. earliest commitment first. A row is a
   clone when an already accepted row lies within `epsilon` (euclidean); clones
   are removed from the game before any query is evaluated, so they never occupy
   a K-slot and can never crowd honest rows out of the top-K.
2. The recurrence then runs over the unique rows only. The first-seen row keeps
   the whole contribution; every clone receives exactly zero.
3. `nu_full` is reported as `nu(D_unique)` — the value of the game the Shapley
   values were actually computed on — so Efficiency holds exactly:
   `sum(phi) == nu_full`.

Duplicating a row therefore yields no extra payout at all, rather than splitting
one slice. `epsilon = 0` is a usable setting: it removes exact duplicates
(distance zero) and leaves everything else alone.

Both backends implement this identically (`_first_seen_unique_mask` in
`src/dshap/knn/exact.py`, `filter_first_seen_unique_fast` in
`crates/dshap-core/src/knn.rs`), and `tests/test_knn_backend.py` asserts row-for-
row parity plus the efficiency identity. Parity is asserted at `rtol=1e-7`, the
floor implied by the Rust kernel packing distances as `f32` into its sort key,
while efficiency and the zero clone payout are asserted at `1e-12` on each
backend independently. The two backends did *not* match before 0.1: NumPy
coalesced neighbours per query while Rust deduplicated rows, an off-by-one in the
Rust ratio index left ~11% of the value unallocated, and the kernel sorted scratch
buffers sized for the full row count, dragging stale keys from the previous query
into the deduplicated game. See the CHANGELOG.

This is a heuristic, not a proof of identity. It defeats exact duplicates and
near-duplicates (paraphrase with small edit distance in embedding space) up to
the chosen `epsilon`. It does not defeat adversaries who distribute copies
across *different* semantic points (semantic laundering); pair it with
pre-valuation deduplication (BLAKE3 exact, MinHash/cosine approximate) and
first-seen timestamps in `DatasetRegistry` for that layer.

## Out of scope for v1

Multi-tenant identity, per-user quotas, TLS termination, audit logging, running
the service as an unprivileged sandbox. A single bearer token and a loopback bind
is the honest v1 boundary; pretending otherwise would be worse than saying so. If
the API is exposed beyond loopback, terminate TLS and authenticate in front of
it.
