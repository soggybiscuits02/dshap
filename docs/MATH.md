# Mathematics

This document is the specification of record. If code and this document
disagree, one of them is a bug — and the tests decide which.

## 1. The game

A dataset is a set of players `D = {0, ..., n-1}`. A value function
`nu : 2^D -> R` maps a coalition to the validation score of a model trained on
it. `nu(())` is the empty-coalition value and **must be returned by the value
function**, never assumed to be zero.

## 2. Shapley value

$$
\phi_i = \frac{1}{n} \sum_{S \subseteq D \setminus \{i\}} \frac{\nu(S \cup \{i\}) - \nu(S)}{\binom{n-1}{|S|}}
$$

Equivalently, with coalition weights `w(s) = s!(n-1-s)!/n! = 1/(n C(n-1, s))`:

$$
\phi_i = \sum_{S \subseteq D \setminus \{i\}} w(|S|)\,\bigl(\nu(S \cup \{i\}) - \nu(S)\bigr)
$$

And equivalently again, as an average over uniformly random orderings:

$$
\phi_i = \mathbb{E}_{\pi}\!\left[\nu(\text{prefix}_{\pi}(i)) - \nu(\text{prefix}_{\pi}(i) \setminus \{i\})\right]
$$

`exact.py` implements the second form; `tests/test_axioms.py` checks it against
the third. Two formulas, one answer, or the test fails.

### Axioms

| Axiom | Statement | Where tested |
|---|---|---|
| Efficiency | `sum_i phi_i = nu(D) - nu(())` | `test_efficiency_holds` |
| Symmetry | interchangeable players get equal values | `test_symmetric_players_get_equal_values` |
| Null player | a player that never changes `nu` gets 0 | `test_null_player_gets_zero` |
| Additivity | `phi(nu1 + nu2) = phi(nu1) + phi(nu2)` | `test_additivity_of_the_exact_estimator` |

## 3. Truncated Monte Carlo (TMC-Shapley)

Algorithm 1 of Ghorbani & Zou (2019). Sample a permutation, walk it, and record
`nu(S_k) - nu(S_{k-1})` as the marginal contribution of the point added at step
`k`. Average over permutations.

**Truncation.** Stop the walk once `nu(S_k) >= nu(D) - eps` and credit the
remaining points zero. This is what makes the method affordable, and it changes
the estimand: a truncated permutation credits `nu(S_stop) - nu(())` rather than
`nu(D) - nu(())`. Because performance truncation guarantees
`nu(S_stop) >= nu(D) - eps`, the aggregate can lose at most `eps` per permutation
(and can exceed the full value if the prefix overshoots). Individual values can
move either way — a truncated player is credited zero, which may be above or
below its true marginal — so there is no per-player sign guarantee. Truncation is
therefore opt-in, and every result reports `truncation_rate`,
`mean_prefix_fraction` and the efficiency residual.

**Why the residual is ~0 even though the estimate is random.** For a single
permutation, the marginals telescope: they sum exactly to `nu(D) - nu(())`. The
mean over permutations therefore satisfies efficiency exactly, up to
floating-point error, whenever nothing is truncated. Randomness affects the
*variance* of individual values, not their sum. This is a useful invariant to
test and it is (`test_untruncated_efficiency_residual_is_zero`).

**Standard error.** From the per-permutation marginals, via Welford's online
algorithm: `se_i = sqrt(M2_i / ((T-1) T))`. No permutation matrix is stored, so
memory is `O(n)` rather than `O(T n)`.

## 4. Gradient Shapley

Algorithm 2 of Ghorbani & Zou (2019). Replace "train on the subset" with a
single gradient step per added point:

$$
\begin{aligned}
\theta_0 &\sim \text{random} \\
\theta_j &= \theta_{j-1} - \alpha \,\nabla L(\pi[j]; \theta_{j-1}) \\
\phi_{\pi[j]} &\mathrel{+}= V(\theta_j) - V(\theta_{j-1})
\end{aligned}
$$

Two biases, both worth stating plainly:

1. one gradient step is not a retrain;
2. the baseline is `V(theta_0)` for a *freshly randomised* `theta_0`, so the
   estimate is not anchored at `nu(())` and the efficiency axiom does not hold
   with respect to the empty coalition. `gshap.py` reports
   `mean_initial_score`, `mean_final_score` and the residual as diagnostics.

G-Shapley is a cheap column in a benchmark. It is not a substitute for TMC.

## 5. KNN-Shapley (Jia et al. 2019, Theorem 1, Section 3.1)

Implemented in `dshap.knn`. For a single query `x_test` with label `y_test`, the
utility is

$$
\nu(S) = \frac{1}{K} \sum_{k=1}^{\min(K, |S|)} \mathbf{1}\!\left[\, y_{\alpha_k(S)} = y_{\text{test}} \,\right]
$$

Note the denominator is **`K`, not `min(K, |S|)`**. Every subset is scored on the
same scale, which is what lets the marginal differences telescope into a closed
recurrence.

With training points ordered by distance to the query, `alpha_1` nearest:

$$
\begin{aligned}
s_{\alpha_N} &= \frac{\mathbf{1}[y_{\alpha_N} = y_{\text{test}}]}{N} \\
s_{\alpha_i} &= s_{\alpha_{i+1}} + \frac{\mathbf{1}[y_{\alpha_i} = y_{\text{test}}] - \mathbf{1}[y_{\alpha_{i+1}} = y_{\text{test}}]}{K} \cdot \frac{\min(K, i)}{i}
\end{aligned}
$$

No binomial coefficients appear, so overflow at `N = 10^6` is structurally
impossible. The cost is one sort per query: `O(N log N)`.

### Verified validity range

The recurrence was checked against brute-force enumeration over `N in [2, 7]`,
`K in {1, 2, 3, 5}`, on randomly generated separable datasets (one per `(N, K)`
cell), with absolute tolerance `1e-10`:

| Regime | Max absolute error vs brute force |
|---|---|
| `N > K` | `0.0` |
| `N = K` | `0.0` |
| `N < K` | **invalid** (0.167) |

When `N < K` no point is ever pushed out of the neighbourhood, `nu` becomes
additive, and the exact value is the closed form

$$
\phi_i = \frac{\mathbf{1}[y_i = y_{\text{test}}]}{K}
$$

Using the recurrence there violates efficiency (`N=2, K=3` gives `sum(phi) =
0.667` against `nu(D) = 0.333`). The implementation branches on `N < K` and a
test pins both branches.

### Diagnostics

`KNNShapleyResult.nu_full` is the measured full-coalition utility,

$$
\nu(D) = \operatorname{mean}_q \frac{1}{K} \sum_{k=1}^{K} \mathbf{1}\!\left[\, y_{\alpha_k(D)} = y_q \,\right]
$$

with `nu(()) = 0` stated rather than inferred. The reported efficiency residual is
`|sum(phi) - nu_full|`. It is computed, not assumed: a hardcoded `0.0` would be a
claim about correctness rather than evidence of it.

### Multi-query aggregation

Let $\phi_{i,j}$ denote the per-query KNN-Shapley value of training row $i$
for validation query $j \in \{1, \dots, M\}$, and $\nu_j$ the corresponding
per-query utility. The batch value under uniform averaging is

$$
\phi_i = \frac{1}{M} \sum_{j=1}^{M} \phi_{i,j}.
$$

Deduplication is query-independent: the first-seen unique mask depends only on
the training embeddings, so every query is evaluated over the same set
$D_{\text{unique}}$. Clones receive $0$ in every query. Efficiency then holds per
query,

$$
\sum_{i=1}^{N} \phi_{i,j} = \nu_j(D_{\text{unique}}),
$$

and therefore globally across uniform $Q$:

$$
\sum_{i=1}^{N} \phi_i = \frac{1}{M} \sum_{j=1}^{M} \nu_j(D_{\text{unique}}) = \nu(D_{\text{unique}}) = \texttt{nu\_full}.
$$

**Query weighting.** `knn_shapley(..., query_weights=w)` takes weights $w_j \ge 0$
with $\sum_j w_j = 1$ and returns $\phi_i^{w} = \sum_j w_j \phi_{i,j}$. Linearity
gives the efficiency identity

$$
\sum_{i=1}^{N} \phi_i^{w} = \sum_{j=1}^{M} w_j \nu_j(D_{\text{unique}}),
$$

which is what `nu_full` reports. `query_weights=None` is the uniform $1/M$ average
above. Weights are rejected unless they are finite, non-negative, one per query,
and sum to 1 within $10^{-9}$. They cannot be combined with `max_queries`.

`compute_inverse_density_weights(x_val, k)` sets $w_j \propto \bar d_j$, where
$\bar d_j$ is the mean distance from query $j$ to its $k$ nearest *other*
validation queries. Isolated queries get more weight. This weights queries by how
isolated they are within $Q$. It is not a density estimate of the training data.

**Ties.** Distance ties are broken by row index (stable sort). This matters when
the training set has exact duplicate feature rows, as the diamonds table does:
the top-$K$ set, and so $\nu_j$, is only well-defined under a tie rule. Any
independent check of the efficiency identity must use the same rule.

### Declared variants

Implemented: unweighted KNN classification, uniform vote, utility normalised by
`1/K`, multi-query value = mean over queries (Shapley additivity).

Not implemented: distance-weighted KNN, KNN regression, thresholded utility /
piecewise utility differences. These are documented extension points, not stubs.

### Independent cross-check

`dshap.knn.mc` builds the same `nu` as a plain `ValueFunction` and runs the
generic permutation sampler on it. This is not a speed-up — the exact recurrence
is already `O(N log N)` per query — it is an adversarial second estimator used to
cross-check the recurrence on datasets larger than brute-force enumeration can
reach.

## 6. Complexity summary

| Estimator | Cost | Memory |
|---|---|---|
| Exact | `O(n 2^n)` | `O(2^n)` |
| TMC | `O(T n) * cost(nu)` | `O(n)` |
| G-Shapley | `O(T n) * cost(step + score)` | `O(n)` |
| KNN exact | `O(M N log N)` | `O(N B)` for query batch `B` |
| KNN MC | `O(T n)` value evaluations, each `O(\|S\| M)` | `O(N M)` for the match matrix |

## 7. Acting on the values: pruning

Pruning is **not another estimator**. It is a deterministic post-processing step
over a completed values table. The Shapley vector `φ` is unchanged; pruning only
selects a subset of rows and records why.

Given a values table with `n` rows, exactly one policy is chosen:

| Policy | Keep condition | Removed count |
|---|---|---|
| `negative` | `φ_i ≥ 0` | data-dependent |
| `bottom-pct` | not among the lowest `ceil(n · p / 100)` values | exactly `ceil(n · p / 100)` |
| `threshold` | `φ_i ≥ τ` | data-dependent |

For `bottom-pct`, rows are ordered by `(φ_i, row_id)` ascending and the first
`ceil(n · p / 100)` are removed. The `row_id` tie-break is what makes the result
independent of dictionary or filesystem order. The implementation also clamps
the count to `[1, n − 1]`: a request can never silently keep every row, and it
can never produce an empty dataset.

The report records the effective threshold and two quantities:

$$
\begin{aligned}
\text{value\_removed} &= \sum_{i \in \text{removed}} \phi_i \\
\text{value\_recovered} &= \sum_{i \in \text{removed}} \max(-\phi_i, 0)
\end{aligned}
$$

`value_removed` is signed; `value_recovered` is the non-negative contribution the
removed rows were suppressing. Neither quantity is a retrained accuracy claim.
The empirical accuracy claim is a separate experiment
(`benchmarks/pruning_lift.py`), and it is reported only for the dataset and seed
it actually ran on.

Pruning operates on the **valued rows** (the training split). Validation rows
were never scored, so they are not emitted in the filtered dataset. Joining a
filtered training file back to an original dataset must therefore use `row_id`
provenance, not positional alignment.

## 8. Embedding space (commitment, not implementation)

KNN-Shapley operates on whatever metric space the embeddings live in. The
theory above says nothing about it, so two coordinators embedding the same
corpus with different models — or the same model with different projection
matrices — produce incomparable $\phi$ vectors and different Merkle roots.
That is not a rounding difference; it is a different valuation.

The commitment, therefore, must extend past the raw bytes to the space the
rows are embedded in. The manifest must record, before any root is computed:

$$
\texttt{embedding} = \{\, \texttt{source},\ \texttt{transform},\ \texttt{seed},\ \texttt{dim\_out},\ \texttt{hash} \,\}
$$

where $\texttt{hash}$ commits to the transform itself — e.g. the digest of
the seeded random-projection matrix $P \in \mathbb{R}^{d \times k}$ with
$k \in \{64, 128\}$, or of a Matryoshka slice of the encoder's output — not
merely to the embedding vectors it produces. A verifier then checks both
`embedding.hash` and the data root; two pipelines agreeing on both are
provably running the same valuation.

Status: **specified, not implemented.** The current engine hashes raw bytes
and is agnostic to what the rows mean. This is the single largest source of
silent non-reproducibility in a multi-party deployment, and it must be closed
before any untrusted third party relies on a committed root. See
`docs/SECURITY.md` §12.
