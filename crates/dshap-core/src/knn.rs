//! Exact KNN-Shapley values in O(N log N) per query batch.
//!
//! Port of `dshap.knn.exact` from the Python engine. Implements Theorem 1 of
//! Jia et al. (2019) — the marginal contributions telescope into a backward
//! recurrence, so no subset enumeration is needed.
//!
//! Two branches:
//! - `additive` when `N < K`: every row is always a neighbour, closed form.
//! - `recurrence` when `N >= K`: vectorised reverse cumulative sum per query batch.

use crate::error::{DshapCoreError, Result};
use matrixmultiply::dgemm;
use std::collections::BTreeMap;
use rayon::prelude::*;

/// Score Clamp Guardrail: reject results where any single row's Shapley value
/// exceeds ``score_clamp * median(phi)``.
///
/// A row contributing more than ``score_clamp`` times the median Shapley value
/// is almost always poisoned data or label leakage, not genuine utility.
/// Rejecting early prevents publishing a degenerate valuation.
fn apply_score_clamp(
    phi: &[f64],
    score_clamp: Option<f64>,
) -> Result<()> {
    // Checked even when the clamp is disabled: a NaN or infinite Shapley value
    // is a broken result, not a policy question.
    if let Some(bad) = phi.iter().find(|value| !value.is_finite()) {
        return Err(DshapCoreError::Knn(format!(
            "non-finite Shapley value {bad} produced; refusing to return a result"
        )));
    }
    let Some(clamp) = score_clamp else {
        return Ok(());
    };
    if !clamp.is_finite() || clamp <= 0.0 {
        return Err(DshapCoreError::Knn(format!(
            "score_clamp must be finite and > 0, got {clamp}"
        )));
    }
    if phi.is_empty() {
        return Ok(());
    }
    let mut sorted = phi.to_vec();
    // total_cmp is a total order on f64 (NaN included), so this cannot panic.
    sorted.sort_by(f64::total_cmp);
    let median_phi = sorted[sorted.len() / 2];
    let max_phi = sorted[sorted.len() - 1];
    if median_phi > 0.0 && max_phi > clamp * median_phi {
        return Err(DshapCoreError::Knn(format!(
            "score_clamp violated: max(phi)={max_phi:.6} exceeds {clamp}x median(phi)={median_phi:.6}. \
             Single-row dominance indicates poisoned data or label leakage; \
             rejecting rather than publishing a fake result."
        )));
    }
    Ok(())
}

/// Utility kernel used to score how useful a training row is to a validation
/// point. The KNN-Shapley recurrence is linear in the per-neighbour utility,
/// so any bounded utility `u(z_train, z_val)` works — not only the 0/1 label
/// match of Jia et al. (2019). This is what unlocks regression targets,
/// perplexity/reward scores, and TRAK-style gradient projections.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum UtilityKernel {
    /// Classic Jia et al. indicator: 1.0 when labels match, else 0.0.
    DiscreteMatch,
    /// Continuous similarity in [0, 1]: `max(0, 1 - |y_i - y_val| / scale)`.
    /// Useful for regression/perplexity targets. `scale` must be > 0.
    ContinuousL1 { scale: f64 },
    /// Radial basis similarity: `exp(-gamma * (y_i - y_val)^2)`.
    /// Smooth RBF utility for continuous targets. `gamma` must be > 0.
    GaussianRBF { gamma: f64 },
    /// The training "label" value IS the utility `u(z_i, z_val)`, precomputed
    /// (e.g. RLHF reward, validation-loss reduction, TRAK score). Values are
    /// used as-is; keep them non-negative for the apportionment layer.
    DirectScore,
}

impl UtilityKernel {
    /// Parse a kernel specification, e.g. `discrete`, `l1:0.5`, `rbf:2.0`,
    /// `direct`. Used by the PyO3 bindings and the CLI; `None` maps to
    /// [`UtilityKernel::DiscreteMatch`].
    #[allow(clippy::neg_cmp_op_on_partial_ord)]
    pub fn from_spec(spec: &str) -> Result<Self> {
        let (head, arg) = match spec.split_once(':') {
            Some((h, a)) => (h.trim().to_ascii_lowercase(), Some(a.trim().to_string())),
            None => (spec.trim().to_ascii_lowercase(), None),
        };
        let parse_arg = |name: &str| -> Result<f64> {
            arg.as_deref()
                .ok_or_else(|| DshapCoreError::Knn(format!("kernel '{name}' requires :<param>")))?
                .parse::<f64>()
                .map_err(|e| {
                    DshapCoreError::Knn(format!("kernel '{name}' param is not a number: {e}"))
                })
        };
        match head.as_str() {
            "discrete" | "indicator" | "match" => Ok(Self::DiscreteMatch),
            "l1" => {
                let scale = parse_arg("l1")?;
                if !(scale > 0.0) || !scale.is_finite() {
                    return Err(DshapCoreError::Knn(
                        "kernel 'l1' scale must be positive and finite".into(),
                    ));
                }
                Ok(Self::ContinuousL1 { scale })
            }
            "rbf" => {
                let gamma = parse_arg("rbf")?;
                if !(gamma > 0.0) || !gamma.is_finite() {
                    return Err(DshapCoreError::Knn(
                        "kernel 'rbf' gamma must be positive and finite".into(),
                    ));
                }
                Ok(Self::GaussianRBF { gamma })
            }
            "direct" | "directscore" | "score" => Ok(Self::DirectScore),
            other => Err(DshapCoreError::Knn(format!(
                "unknown utility kernel '{other}'"
            ))),
        }
    }

    /// Stable identifier for reporting / telemetry.
    pub fn name(&self) -> &'static str {
        match self {
            Self::DiscreteMatch => "discrete",
            Self::ContinuousL1 { .. } => "l1",
            Self::GaussianRBF { .. } => "rbf",
            Self::DirectScore => "direct",
        }
    }
}

#[inline(always)]
fn eval_utility(kernel: UtilityKernel, y_train: f64, y_val: f64) -> f64 {
    match kernel {
        UtilityKernel::DiscreteMatch => {
            if (y_train - y_val).abs() < 1e-9 {
                1.0
            } else {
                0.0
            }
        }
        UtilityKernel::ContinuousL1 { scale } => (1.0 - (y_train - y_val).abs() / scale).max(0.0),
        UtilityKernel::GaussianRBF { gamma } => (-gamma * (y_train - y_val).powi(2)).exp(),
        UtilityKernel::DirectScore => y_train,
    }
}

/// Result of an exact KNN-Shapley computation.
#[derive(Debug, Clone)]
pub struct KNNShapleyResult {
    /// Average Shapley value per training row, shape (N,).
    pub phi: Vec<f64>,
    /// Number of training rows.
    pub n: usize,
    /// Number of queries the average is taken over.
    pub n_queries: usize,
    /// Neighbourhood size.
    pub k: usize,
    /// Queries processed per batch.
    pub query_batch_size: usize,
    /// Projected peak allocation in bytes.
    pub estimated_peak_bytes: usize,
    /// `"recurrence"` or `"additive"`.
    pub branch: String,
    /// Mean utility of the full training set over the queries.
    pub nu_full: f64,
    /// Which utility kernel was used (e.g. `discrete`, `l1`, `rbf`, `direct`).
    pub kernel: String,
}

/// Return `min(K, i) / i / K` for `i = 1 .. n-1`. Index `p` corresponds to
/// sorted position `i = p + 1`.
pub fn knn_ratio_vector(n: usize, k: usize) -> Result<Vec<f64>> {
    if k < 1 {
        return Err(DshapCoreError::Knn(format!("k must be >= 1, got {k}")));
    }
    if n < 2 {
        return Ok(Vec::new());
    }
    let kf = k as f64;
    Ok((1..n).map(|i| kf.min(i as f64) / (i as f64) / kf).collect())
}

// ============================================================================
// Norm-Window Deduplication via Reverse Triangle Inequality
// ============================================================================
//
// By the reverse triangle inequality in R^D:
//
//       | ||x_i||_2 - ||x_j||_2 | <= ||x_i - x_j||_2
//
//   Two rows can satisfy ||x_i - x_j||_2 <= eps ONLY IF their scalar Euclidean
//   norms lie within [norm_j - eps, norm_j + eps]. We therefore maintain
//   accepted unique points sorted by norm and use binary search to inspect only
//   the narrow norm window. This is mathematically identical to brute-force
//   O(N^2 * D) checking (zero false positives, zero false negatives) but drops
//   complexity from O(N^2 * D) to O(N log N + N * w_eps * D).
//
// Bit-Packed Register Sort:
//   For any non-negative IEEE-754 float d >= 0.0, the raw 32-bit integer
//   representation d.to_bits() is strictly order-isomorphic to d itself. By
//   packing (f32_bits << 32) | index into a single u64, sorting becomes a
//   branchless u64 comparison with zero indirect q_dists[a] lookups.
//
// Abel Tail Factorization — MEASURED AND REJECTED:
//   Idea: Abel summation-by-parts collapses Jia et al.'s O(N log N) sequential
//   recurrence into a closed form over the sorted head [1..L] plus an analytic
//   tail closure over the unsorted tail [L+1..N], reusing a precomputed global
//   utility sum.
//   Measured outcome on this hardware (see scripts/bench_frontier_accuracy.py):
//     * Quality: assigning the tail a uniform share of the residual is NOT a
//       small perturbation. Against the bit-exact path we measured 143-291%
//       relative L2 error and top-1% overlap of only 0.57 (~random ranking).
//     * Speed: sorting was never the bottleneck. At 25k x 500 x 64d the
//       quickselect path measured 0.259s versus 0.232s for the exact packed
//       sort — i.e. no speedup, slightly slower.
//   Conclusion: the approximation buys nothing and costs accuracy, so it is not
//   used anywhere in the documented API surface. The code is retained (behind
//   an explicitly-named parameter) only so the negative result stays
//   reproducible. Note the distinction: the residual redistribution DOES keep
//   Efficiency exact (measured drift ~1e-16), but the per-element values are
//   still wrong by 140-333% in relative L2 — conserving the total is not the
//   same as getting the distribution right.

/// Pack a non-negative squared distance and row index into a single u64 key.
/// Upper 32 bits: IEEE-754 f32 bits (order-preserving for d >= 0).
/// Lower 32 bits: row index (automatic tie-break, and the reason `n` must fit
/// in 32 bits -- see the guard in [`knn_shapley_with_utility`]).
///
/// The upper field is **f32**, not f64: distances are quantised before sorting.
/// Two neighbours whose squared distances differ by less than one f32 ulp at
/// their magnitude therefore compare equal and are ordered by row index instead
/// of by the exact float64 distance. That is a deliberate speed trade (a u64
/// sort is branchless and needs 8 bytes per cell), and it is why the equivalence
/// with `dshap.knn.exact` is stated as "same order for distinct distances, index
/// tie-break for quantised ties" rather than bit-exact in every case.
#[inline(always)]
pub fn pack_dist_index_key(dist_sq: f64, idx: usize) -> u64 {
    let d_f32 = (dist_sq.max(0.0) as f32).to_bits() as u64;
    (d_f32 << 32) | (idx as u32 as u64)
}

/// Unpack the row index from a packed u64 key.
#[inline(always)]
pub fn unpack_index(key: u64) -> usize {
    (key & 0xFFFF_FFFF) as usize
}

/// Below this many keys, 256-bucket histograms cost more than a comparison sort
/// saves, so small games keep `sort_unstable`.
const RADIX_MIN_LEN: usize = 256;

/// Sort packed keys in place, producing exactly the order `keys.sort_unstable()`
/// would produce, in linear time per pass.
///
/// Precondition: `keys[i]` was packed from row index `i`, in ascending order, so
/// the low 32 bits strictly increase along the slice. Under that precondition a
/// *stable* sort on the high 32 bits (the f32 distance bits, which are monotone
/// for non-negative floats) yields the same permutation as sorting the full
/// 64-bit key: ties on distance are already in ascending index order, and the
/// keys are unique because the indices are.
///
/// `scratch` must be at least `keys.len()` long; its contents are overwritten.
/// The four 8-bit histograms are built in one read pass (4 KiB on the stack). A
/// pass whose digit is identical for every key is an identity permutation and is
/// skipped.
pub fn radix_sort_packed_keys(keys: &mut [u64], scratch: &mut [u64]) {
    let n = keys.len();
    if n < RADIX_MIN_LEN {
        keys.sort_unstable();
        return;
    }
    debug_assert!(scratch.len() >= n, "scratch shorter than keys");
    debug_assert!(
        keys.windows(2).all(|w| unpack_index(w[0]) < unpack_index(w[1])),
        "radix precondition violated: indices must be strictly ascending"
    );
    let scratch = &mut scratch[..n];

    let mut counts = [[0u32; 256]; 4];
    for &key in keys.iter() {
        let hi = key >> 32;
        counts[0][(hi & 0xFF) as usize] += 1;
        counts[1][((hi >> 8) & 0xFF) as usize] += 1;
        counts[2][((hi >> 16) & 0xFF) as usize] += 1;
        counts[3][((hi >> 24) & 0xFF) as usize] += 1;
    }

    // `data_in_keys` tracks which buffer holds the current order (ping-pong).
    let mut data_in_keys = true;
    for (pass, hist) in counts.iter_mut().enumerate() {
        if hist.iter().any(|&c| c as usize == n) {
            continue; // every key shares this digit: nothing to move
        }
        let shift = 32 + 8 * pass as u32;
        let mut offset = 0u32;
        for slot in hist.iter_mut() {
            let count = *slot;
            *slot = offset;
            offset += count;
        }
        if data_in_keys {
            for &key in keys.iter() {
                let bucket = ((key >> shift) & 0xFF) as usize;
                scratch[hist[bucket] as usize] = key;
                hist[bucket] += 1;
            }
        } else {
            for &key in scratch.iter() {
                let bucket = ((key >> shift) & 0xFF) as usize;
                keys[hist[bucket] as usize] = key;
                hist[bucket] += 1;
            }
        }
        data_in_keys = !data_in_keys;
    }
    if !data_in_keys {
        keys.copy_from_slice(scratch);
    }
}

/// Exact first-seen deduplication in O(N log N) via norm-window pruning.
///
/// Mathematically identical to brute-force O(N^2 * D) pairwise checking:
//   ||x_i - x_j||_2 <= eps  ==>  | ||x_i||_2 - ||x_j||_2 | <= eps
///   (reverse triangle inequality).
///
/// Returns the original row indices of the unique (first-seen) rows, in
/// ascending original-index order.
pub fn filter_first_seen_unique_fast(
    x_train: &[f64],
    n_train: usize,
    dim: usize,
    sybil_epsilon: f64,
) -> Vec<usize> {
    // `eps == 0.0` is meaningful: it removes exact duplicates only (two rows are
    // clones iff their distance is 0). Only a negative epsilon means "off", and
    // the caller rejects negative values before we get here.
    if n_train == 0 {
        return (0..n_train).collect();
    }
    let eps_sq = sybil_epsilon * sybil_epsilon;

    // Precompute L2 norms ||x_j||_2 in parallel.
    let norms: Vec<f64> = (0..n_train)
        .into_par_iter()
        .map(|j| {
            let row = &x_train[j * dim..(j + 1) * dim];
            row.iter().map(|&v| v * v).sum::<f64>().sqrt()
        })
        .collect();

    let mut unique_indices: Vec<usize> = Vec::with_capacity(n_train);
    // Accepted unique points, keyed by the bit pattern of their norm. For a
    // non-negative finite f64 the bit pattern is order-isomorphic to the value,
    // so [low, high] maps to a BTreeMap key range: O(log N + window) per row.
    //
    // This used to be a Vec kept sorted by binary search + insert, which is O(N)
    // per accepted row (a memmove of the tail) and therefore O(N^2) overall --
    // not the O(N log N) the signature and docs promised. Insertion order within
    // a bucket is ascending row index, so the outcome is unchanged.
    let mut accepted: BTreeMap<u64, Vec<usize>> = BTreeMap::new();

    'outer: for j in 0..n_train {
        let norm_j = norms[j];
        let cand = &x_train[j * dim..(j + 1) * dim];

        // Reverse triangle inequality: a point within `eps` of row j has a norm
        // in [norm_j - eps, norm_j + eps]. Norms are non-negative, so clamping
        // the lower bound at 0 keeps the key range monotonic (a negative f64 has
        // the sign bit set, which would sort above every positive value).
        let low_key = (norm_j - sybil_epsilon).max(0.0).to_bits();
        let high_key = (norm_j + sybil_epsilon).to_bits();

        for bucket in accepted.range(low_key..=high_key).map(|(_, rows)| rows) {
            for &i in bucket {
                let orig = &x_train[i * dim..(i + 1) * dim];
                let mut dist_sq = 0.0f64;
                for (&a, &b) in cand.iter().zip(orig.iter()) {
                    let diff = a - b;
                    dist_sq += diff * diff;
                }
                if dist_sq <= eps_sq {
                    // Row `j` is within eps of earlier unique row `i`; drop `j`.
                    continue 'outer;
                }
            }
        }

        unique_indices.push(j);
        accepted.entry(norm_j.to_bits()).or_default().push(j);
    }

    unique_indices
}

/// Bit-Packed KNN-Shapley kernel.
///
/// When `frontier_l == None` (or >= n_u): **100% bit-exact** KNN-Shapley using
/// a register-packed u64 sort (zero indirect `q_dists[a]` lookups). This is the
/// only mode the public API documents or benchmarks.
///
/// When `frontier_l == Some(L)` with `K <= L < n_u`: an experimental
/// Quickselect-Abel mode that sorts only the top-L and splits the residual
/// uniformly across the tail. **Measured and rejected** — it showed 143-291%
/// relative L2 error against the exact path and no speedup (0.259s vs 0.232s at
/// 25k x 500 x 64d). Kept solely to reproduce the negative result in
/// `scripts/bench_frontier_accuracy.py`; do not use it for payouts.
// `ratio` is `knn_ratio_vector(..)`, indexed by *sorted position*: `ratio[p]`
// multiplies the difference between positions `p` and `p + 1`. A caller passing
// a game of `n_u` players therefore needs at least `n_u - 1` entries; passing a
// vector sized for the full row count is fine (it is longer, never shorter).
//
// The three trailing buffers are caller-owned scratch to avoid per-query
// allocation; bundling them into a struct would only move the argument list.
#[allow(clippy::too_many_arguments)]
pub fn knn_shapley_abel_fast(
    q_dists: &[f64],
    train_u_utilities: &[f64],
    total_utility_sum: f64,
    ratio: &[f64],
    k: usize,
    frontier_l: Option<usize>,
    keys_buf: &mut [u64],    // reusable per-thread buffer, at least n_u long
    scratch_buf: &mut [u64], // reusable radix ping-pong buffer, at least n_u long
    s_buf: &mut [f64],       // reusable per-thread buffer, at least n_u long
    local_phi: &mut [f64], // per-thread Shapley accumulator of length n_u
) {
    let n_u = q_dists.len();
    if n_u == 0 {
        return;
    }

    // The caller keeps these buffers alive across queries and sizes them for
    // the *full* row count, while the Sybil path shrinks each game to the
    // unique rows and can end up with `n_u < keys_buf.len()`. Every read and
    // every sort below must therefore be confined to `keys[..n_u]`: sorting
    // the whole buffer drags stale keys from the previous query into this
    // game, duplicating row indices, collapsing the payout onto a single row
    // and breaking efficiency (sum(phi) = 1.0 against nu_full = 0.5).
    let keys = &mut keys_buf[..n_u];

    // 1. Pack (dist_f32_bits, index) into single u64 integers.
    for (i, key) in keys.iter_mut().enumerate() {
        *key = pack_dist_index_key(q_dists[i], i);
    }

    let l_cutoff = frontier_l.unwrap_or(n_u).clamp(1, n_u);

    if l_cutoff >= n_u {
        // 100% EXACT MODE: keys are packed in ascending index order, so the
        // stable radix sort reproduces `sort_unstable` bit for bit.
        radix_sort_packed_keys(keys, &mut scratch_buf[..n_u]);

        let last_idx = unpack_index(keys[n_u - 1]);
        s_buf[n_u - 1] = train_u_utilities[last_idx] / (n_u as f64);

        for pos in (0..n_u - 1).rev() {
            let curr_idx = unpack_index(keys[pos]);
            let next_idx = unpack_index(keys[pos + 1]);
            let diff = train_u_utilities[curr_idx] - train_u_utilities[next_idx];
            // `ratio[p]` belongs to the difference between sorted positions
            // `p` and `p+1` (see `knn_ratio_vector`). Indexing `pos + 1` shifted
            // the whole recurrence by one position: efficiency broke (sum phi
            // came out short of nu(D)) and, when the caller passed a ratio
            // vector sized for the full row count and nothing was deduplicated,
            // the last iteration read one element past the end.
            s_buf[pos] = s_buf[pos + 1] + diff * ratio[pos];
        }

        for pos in 0..n_u {
            local_phi[unpack_index(keys[pos])] += s_buf[pos];
        }
    } else {
        // EXPERIMENTAL QUICKSELECT MODE — measured and rejected (no speedup,
        // large error). See the module NOTE above / bench_frontier_accuracy.py.
        // Partition top `l_cutoff` nearest neighbors in O(N) linear time.
        keys.select_nth_unstable(l_cutoff);
        let top_l = &mut keys[..l_cutoff];
        top_l.sort_unstable();

        // Exact utility sum of the unsorted tail in O(N - L) without sorting it.
        let mut top_l_util_sum = 0.0f64;
        for &key in top_l.iter() {
            top_l_util_sum += train_u_utilities[unpack_index(key)];
        }
        let tail_count = (n_u - l_cutoff) as f64;
        let tail_util_sum = (total_utility_sum - top_l_util_sum).max(0.0);
        let u_tail_mean = tail_util_sum / tail_count;

        // Abel boundary condition at rank L: expected s at position L given
        // tail mean utility u_tail_mean.
        let idx_l = unpack_index(keys[l_cutoff - 1]);
        let u_l = train_u_utilities[idx_l];
        let inv_l = 1.0 / (l_cutoff as f64);
        let inv_n = 1.0 / (n_u as f64);
        let s_boundary = u_l * inv_l - u_tail_mean * (inv_l - inv_n);
        s_buf[l_cutoff - 1] = s_boundary;

        // Exact backward recurrence over the sorted top-L elements only.
        let mut top_l_shapley_sum = s_boundary;
        for pos in (0..l_cutoff - 1).rev() {
            let curr_idx = unpack_index(keys[pos]);
            let next_idx = unpack_index(keys[pos + 1]);
            let diff = train_u_utilities[curr_idx] - train_u_utilities[next_idx];
            let val = s_buf[pos + 1] + diff * ratio[pos];
            s_buf[pos] = val;
            top_l_shapley_sum += val;
        }

        for pos in 0..l_cutoff {
            local_phi[unpack_index(keys[pos])] += s_buf[pos];
        }

        // Distribute exact residual so Efficiency holds: sum phi_i == v(D).
        let k_eff = k.min(n_u);
        let mut v_d = 0.0f64;
        for pos in 0..k_eff {
            v_d += train_u_utilities[unpack_index(keys[pos])];
        }
        v_d /= k as f64;

        let residual_tail_shapley = (v_d - top_l_shapley_sum) / tail_count;
        for &key in &keys[l_cutoff..] {
            local_phi[unpack_index(key)] += residual_tail_shapley;
        }
    }
}

/// Closed form for `N < K`: every row is always a neighbour. Linearity of
/// expectation makes this a plain sum of per-query utilities.
fn additive_shapley(
    train_targets: &[f64],
    query_targets: &[f64],
    k: usize,
    kernel: UtilityKernel,
    query_weights: Option<&[f64]>,
) -> Vec<f64> {
    let n = train_targets.len();
    let n_queries = query_targets.len();
    let mut phi = vec![0.0f64; n];
    let kf = k as f64;
    let nqf = n_queries as f64;
    for (qi, &yq) in query_targets.iter().enumerate() {
        for (i, &yt) in train_targets.iter().enumerate() {
            let utility = eval_utility(kernel, yt, yq);
            phi[i] += match query_weights {
                Some(w) => w[qi] * utility / kf,
                None => utility / (nqf * kf),
            };
        }
    }
    phi
}

/// Compute exact KNN-Shapley values on integer-labelled data.
///
/// Thin wrapper over [`knn_shapley_with_utility`] with
/// [`UtilityKernel::DiscreteMatch`] and no Sybil discounting; kept for
/// backward compatibility.
///
/// # Arguments
/// * `train` — training embeddings, shape (N, D), row-major.
/// * `train_labels` — training labels, shape (N,).
/// * `queries` — query embeddings, shape (M, D), row-major.
/// * `query_labels` — query labels, shape (M,).
/// * `k` — neighbourhood size.
/// * `query_batch_size` — queries per batch. `None` derives a batch of `m`.
/// * `max_queries` — subsample at most this many queries (deterministic).
/// * `seed` — seed for query subsampling.
#[allow(clippy::too_many_arguments)]
/// Subtract the per-column mean of the training rows from every training and
/// query row. Both inputs are row-major with `dim` columns (`dim == query_dim`
/// is checked by the caller). Translation leaves distances unchanged, so this
/// only affects rounding, but it removes the large common offset that the
/// f64 norm expansion in `knn_shapley_with_utility` cancels against.
fn centre_by_train_mean(train: &[f64], dim: usize, queries: &[f64]) -> (Vec<f64>, Vec<f64>) {
    if dim == 0 || train.is_empty() {
        return (train.to_vec(), queries.to_vec());
    }
    let n = train.len() / dim;
    let mut mu = vec![0.0f64; dim];
    for row in train.chunks(dim) {
        for (m, &v) in mu.iter_mut().zip(row) {
            *m += v;
        }
    }
    for m in mu.iter_mut() {
        *m /= n as f64;
    }
    let centre = |rows: &[f64]| -> Vec<f64> {
        rows.chunks(dim)
            .flat_map(|row| row.iter().zip(&mu).map(|(&v, &m)| v - m))
            .collect()
    };
    (centre(train), centre(queries))
}

pub fn knn_shapley(
    train: &[f64],
    train_labels: &[i64],
    n: usize,
    dim: usize,
    queries: &[f64],
    query_labels: &[i64],
    m: usize,
    query_dim: usize,
    k: usize,
    query_batch_size: Option<usize>,
    max_queries: Option<usize>,
    seed: u64,
    score_clamp: Option<f64>,
) -> Result<KNNShapleyResult> {
    let train_f: Vec<f64> = train_labels.iter().map(|&v| v as f64).collect();
    let query_f: Vec<f64> = query_labels.iter().map(|&v| v as f64).collect();
    knn_shapley_with_utility(
        train,
        &train_f,
        n,
        dim,
        queries,
        &query_f,
        m,
        query_dim,
        k,
        query_batch_size,
        max_queries,
        seed,
        UtilityKernel::DiscreteMatch,
        None,
        None,
        score_clamp,
    )
}

/// One query's exact KNN-Shapley contribution, accumulated into `out`.
///
/// `q_dists` holds the query's distances to all N rows. `keys`, `scratch`
/// and `s` are caller-owned buffers of length N, reused across queries.
/// Adds `scale * phi_q` into `out`, so `scale` is the query weight (1.0 for
/// the uniform average).
#[allow(clippy::too_many_arguments)]
fn exact_query_contribution(
    q_dists: &[f64],
    q_y: f64,
    train_targets: &[f64],
    kernel: UtilityKernel,
    ratios: &[f64],
    keys: &mut [u64],
    scratch: &mut [u64],
    s: &mut [f64],
    out: &mut [f64],
    scale: f64,
) {
    let n = q_dists.len();
    for (i, key) in keys.iter_mut().enumerate().take(n) {
        *key = pack_dist_index_key(q_dists[i], i);
    }
    // Keys were packed in ascending index order, so this is identical to a
    // full u64 sort (see `radix_sort_packed_keys`).
    radix_sort_packed_keys(keys, scratch);

    let last_idx = unpack_index(keys[n - 1]);
    s[n - 1] = eval_utility(kernel, train_targets[last_idx], q_y) / (n as f64);
    for pos in (0..n - 1).rev() {
        let curr = unpack_index(keys[pos]);
        let nxt = unpack_index(keys[pos + 1]);
        let diff = eval_utility(kernel, train_targets[curr], q_y)
            - eval_utility(kernel, train_targets[nxt], q_y);
        s[pos] = s[pos + 1] + diff * ratios[pos];
    }
    for (&key, &sv) in keys.iter().zip(s.iter()) {
        out[unpack_index(key)] += scale * sv;
    }
}

/// Fixed query-block size for the deterministic exact reduction.
///
/// Queries are grouped into blocks of this many consecutive global indices.
/// The block layout depends only on the query index, so the summation order is
/// the same for any thread count or schedule.
pub const QUERY_BLOCK: usize = 32;

/// Compute exact KNN-Shapley values with a configurable utility kernel and
/// optional Sybil-cluster discounting.
///
/// # Arguments
/// * `train_targets` — per-row utility targets, shape (N,) as `f64`
///   (class labels for [`UtilityKernel::DiscreteMatch`], regression targets,
///   or precomputed utilities for [`UtilityKernel::DirectScore`]).
/// * `query_targets` — per-query targets, shape (M,).
/// * `kernel` — utility kernel; see [`UtilityKernel`].
/// * `sybil_epsilon` — if `Some(eps)`, neighbours within euclidean distance
///   `eps` of a cluster's nearest member form a Sybil cluster whose members'
///   contributions are scaled by `1 / cluster_size`. `None` disables the
///   discount. Ignored in the `additive` (N < K) branch.
/// * `frontier_l` — experimental quickselect cutoff. Leave as `None`: the
///   approximation was measured to be both slower and 143-291% off the exact
///   values (see `scripts/bench_frontier_accuracy.py`). Only `None` (or a value
///   `>= N`) yields bit-exact KNN-Shapley.
#[allow(clippy::too_many_arguments, clippy::neg_cmp_op_on_partial_ord)]
pub fn knn_shapley_weighted(
    train: &[f64],
    train_targets: &[f64],
    n: usize,
    dim: usize,
    queries: &[f64],
    query_targets: &[f64],
    m: usize,
    query_dim: usize,
    k: usize,
    query_batch_size: Option<usize>,
    max_queries: Option<usize>,
    seed: u64,
    kernel: UtilityKernel,
    sybil_epsilon: Option<f64>,
    frontier_l: Option<usize>,
    score_clamp: Option<f64>,
    query_weights: Option<&[f64]>,
) -> Result<KNNShapleyResult> {
    if let Some(eps) = sybil_epsilon
        && (!eps.is_finite() || eps < 0.0)
    {
        return Err(DshapCoreError::Knn(format!(
            "sybil_epsilon must be finite and >= 0, got {eps}"
        )));
    }
    if let Some(clamp) = score_clamp
        && (!clamp.is_finite() || clamp <= 0.0)
    {
        return Err(DshapCoreError::Knn(format!(
            "score_clamp must be finite and > 0, got {clamp}"
        )));
    }
    if dim != query_dim {
        return Err(DshapCoreError::Knn(format!(
            "feature dimensions differ: train {dim}, queries {query_dim}"
        )));
    }
    if train_targets.len() != n {
        return Err(DshapCoreError::Knn(format!(
            "train has {n} rows but {} targets",
            train_targets.len()
        )));
    }
    if query_targets.len() != m {
        return Err(DshapCoreError::Knn(format!(
            "queries has {m} rows but {} targets",
            query_targets.len()
        )));
    }
    if n < 1 || m < 1 {
        return Err(DshapCoreError::Knn(
            "train and query sets must be non-empty".to_string(),
        ));
    }
    if k < 1 {
        return Err(DshapCoreError::Knn(format!("k must be >= 1, got {k}")));
    }
    if n > u32::MAX as usize {
        return Err(DshapCoreError::Knn(format!(
            "n must fit in 32 bits because row indices are packed into the sort key; got {n}"
        )));
    }

    if queries.len() != m * query_dim {
        return Err(DshapCoreError::Knn(format!(
            "queries has {} elements but expected {}",
            queries.len(),
            m * query_dim
        )));
    }
    if let Some(w) = query_weights {
        validate_query_weights(w, m)?;
        if max_queries.is_some_and(|q| q < m) {
            return Err(DshapCoreError::Knn(
                "query_weights cannot be combined with max_queries subsampling".to_string(),
            ));
        }
        if frontier_l.is_some_and(|l| l < n) {
            return Err(DshapCoreError::Knn(
                "query_weights is not supported by the experimental frontier_l mode".to_string(),
            ));
        }
    }

    let (q_features, q_targets, m) = if let Some(max_q) = max_queries {
        if max_q < 1 {
            return Err(DshapCoreError::Knn(format!(
                "max_queries must be positive, got {max_q}"
            )));
        }
        if max_q < m {
            // Deterministic subsampling via PCG64-style shuffle.
            let mut rng = small_rng(seed);
            let mut chosen: Vec<usize> = (0..m).collect();
            // Fisher-Yates shuffle then take first max_q, then sort.
            for i in (0..m).rev() {
                let j = (rng.next() % (i as u64 + 1)) as usize;
                chosen.swap(i, j);
            }
            chosen.truncate(max_q);
            chosen.sort_unstable();
            let qf: Vec<f64> = chosen
                .iter()
                .flat_map(|&i| queries[i * query_dim..(i + 1) * query_dim].to_vec())
                .collect();
            let qt: Vec<f64> = chosen.iter().map(|&i| query_targets[i]).collect();
            (qf, qt, max_q)
        } else {
            (queries.to_vec(), query_targets.to_vec(), m)
        }
    } else {
        (queries.to_vec(), query_targets.to_vec(), m)
    };

    if n < k {
        // Additive branch.
        let phi = additive_shapley(train_targets, &q_targets, k, kernel, query_weights);
        apply_score_clamp(&phi, score_clamp)?;
        let nu_full: f64 = phi.iter().sum();
        return Ok(KNNShapleyResult {
            phi,
            n,
            n_queries: m,
            k,
            query_batch_size: m,
            estimated_peak_bytes: n * 8,
            branch: "additive".to_string(),
            nu_full,
            kernel: kernel.name().to_string(),
        });
    }

    // Round large batches to whole query blocks so a block never straddles two
    // batches. Small batches (< QUERY_BLOCK) keep their size.
    let requested_batch = query_batch_size.unwrap_or(m).min(m);
    let batch = if requested_batch >= QUERY_BLOCK {
        requested_batch - requested_batch % QUERY_BLOCK
    } else {
        requested_batch
    };
    let ratios = knn_ratio_vector(n, k)?;

    // Centre both sides by the training mean before the norm expansion below.
    // Without this, coordinates with a large common offset (lat/lon) cancel in
    // f64: on synthetic data with offset 1e3 and spread 1e-3, an emulation of
    // this pipeline matched the exact top-5 sets on only 95% of queries, and
    // centring restored 100%. Dedup below keeps the raw rows.
    let (train_c, q_c) = centre_by_train_mean(train, dim, &q_features);

    // Precompute squared norms as raw Vecs (zero-copy, no ndarray overhead).
    let x_norm: Vec<f64> = train_c
        .chunks(dim)
        .map(|row| row.iter().map(|&v| v * v).sum())
        .collect();
    let q_norm: Vec<f64> = q_c
        .chunks(query_dim)
        .map(|row| row.iter().map(|&v| v * v).sum())
        .collect();

    let mut phi_sum = vec![0.0f64; n];
    let mut full_total = 0.0f64;

    // First-seen deduplication: O(N log N) reverse-triangle norm windowing.
    // Mathematically identical to brute-force O(N^2 * D) pairwise checking:
    // ||x_i - x_j||_2 <= eps  ==>  | ||x_i||_2 - ||x_j||_2 | <= eps.
    let is_unique = if let Some(eps) = sybil_epsilon {
        let unique_idx = filter_first_seen_unique_fast(train, n, dim, eps);
        let mut mask = vec![false; n];
        for &i in &unique_idx {
            mask[i] = true;
        }
        mask
    } else {
        vec![true; n]
    };

    // Per-thread reusable buffers for the packed-key Abel kernel.
    let mut keys_buf = vec![0u64; n];
    let mut scratch_buf = vec![0u64; n];
    let mut s_buf = vec![0.0f64; n];

    for start in (0..m).step_by(batch) {
        let stop = (start + batch).min(m);
        let b_len = stop - start;

        // ---- 1. Blocked DGEMM distance matrix ----
        // dists = -2.0 * (Q_batch @ X^T) where Q_batch is (b_len x dim),
        // X is (n x dim) row-major so X^T accessed with rsb=1, csb=dim.
        let mut dists = vec![0.0f64; b_len * n];
        unsafe {
            dgemm(
                b_len,
                dim,
                n,
                -2.0,
                q_c.as_ptr().add(start * query_dim),
                query_dim as isize,
                1,
                train_c.as_ptr(),
                1,
                dim as isize,
                0.0,
                dists.as_mut_ptr(),
                n as isize,
                1,
            );
        }

        // Add ||q_j||^2 + ||x_i||^2 and clamp tiny negative rounding to 0.0.
        dists
            .par_chunks_mut(n)
            .enumerate()
            .for_each(|(qi, row_dists)| {
                let qn = q_norm[start + qi];
                for (dist_cell, &tn) in row_dists.iter_mut().zip(x_norm.iter()) {
                    *dist_cell = (*dist_cell + qn + tn).max(0.0);
                }
            });

        if sybil_epsilon.is_none() {
            // ---- 2a. Exact bit-packed register sort mode ---
            // frontier_l is the experimental (rejected) quickselect mode; when
            // unset we do the full exact sort, which is the documented path.
            let frontier_l = frontier_l.unwrap_or(n);
            if frontier_l < n {
                // Experimental quickselect mode — not recommended.
                let batch_phi: Vec<f64> = dists
                    .par_chunks(n)
                    .enumerate()
                    .map_init(
                        || (vec![0u64; n], vec![0.0f64; n], vec![0.0f64; n]),
                        |state, (q_local, q_dists)| {
                            let (keys, s, local_phi) = state;
                            // Per-thread state is reused across queries.
                            local_phi.fill(0.0);
                            let q_global = start + q_local;
                            let q_y = q_targets[q_global];

                            // Pack keys into single u64 registers
                            for i in 0..n {
                                keys[i] = pack_dist_index_key(q_dists[i], i);
                            }

                            // Partition top `frontier_l` nearest neighbors in O(N)
                            keys.select_nth_unstable(frontier_l);

                            let top_l = &mut keys[..frontier_l];
                            top_l.sort_unstable();

                            // Exact utility sum of the unsorted tail in O(N - L)
                            let mut top_l_util_sum = 0.0f64;
                            for &key in top_l.iter() {
                                top_l_util_sum +=
                                    eval_utility(kernel, train_targets[unpack_index(key)], q_y);
                            }
                            let tail_count = (n - frontier_l) as f64;
                            let tail_util_sum =
                                (train_targets.iter().sum::<f64>() - top_l_util_sum).max(0.0);
                            let u_tail_mean = tail_util_sum / tail_count;

                            // Build per-query utility vector for top_l
                            let mut top_l_utils = vec![0.0f64; frontier_l];
                            for (pos, &key) in top_l.iter().enumerate() {
                                top_l_utils[pos] =
                                    eval_utility(kernel, train_targets[unpack_index(key)], q_y);
                            }

                            // Boundary condition at rank L
                            let idx_l = unpack_index(keys[frontier_l - 1]);
                            let u_l = eval_utility(kernel, train_targets[idx_l], q_y);
                            let inv_l = 1.0 / (frontier_l as f64);
                            let inv_n = 1.0 / (n as f64);
                            let s_boundary = u_l * inv_l - u_tail_mean * (inv_l - inv_n);
                            s[frontier_l - 1] = s_boundary;

                            // Backward recurrence over top_l only
                            let mut top_l_shapley_sum = s_boundary;
                            for pos in (0..frontier_l - 1).rev() {
                                let curr_idx = unpack_index(keys[pos]);
                                let next_idx = unpack_index(keys[pos + 1]);
                                let diff = eval_utility(kernel, train_targets[curr_idx], q_y)
                                    - eval_utility(kernel, train_targets[next_idx], q_y);
                                s[pos] = s[pos + 1] + diff * ratios[pos];
                                top_l_shapley_sum += s[pos];
                            }

                            // Scatter φ back to original row indices for top_l
                            for pos in 0..frontier_l {
                                local_phi[unpack_index(keys[pos])] += s[pos];
                            }

                            // Distribute exact residual so Efficiency holds:
                            // sum φ_i == v(D) exactly to machine precision
                            let kk = k.min(n);
                            let mut v_d = 0.0f64;
                            for &key in keys.iter().take(kk) {
                                let idx = unpack_index(key);
                                v_d += eval_utility(kernel, train_targets[idx], q_y);
                            }
                            v_d /= k as f64;
                            let residual_tail_shapley = (v_d - top_l_shapley_sum) / tail_count;
                            for &key in &keys[frontier_l..] {
                                local_phi[unpack_index(key)] += residual_tail_shapley;
                            }

                            local_phi.clone()
                        },
                    )
                    .reduce(
                        || vec![0.0f64; n],
                        |mut acc, part| {
                            for (a, b) in acc.iter_mut().zip(part.iter()) {
                                *a += *b;
                            }
                            acc
                        },
                    );

                for (i, v) in batch_phi.iter().enumerate() {
                    phi_sum[i] += v;
                }

                // Full coalition value: mean of top-K utilities.
                let kk = k.min(n);
                for qi in 0..b_len {
                    let yq = q_targets[start + qi];
                    if kk >= n {
                        // All rows in top-K
                        let mut cnt: f64 = 0.0;
                        for &target in train_targets.iter().take(n) {
                            cnt += eval_utility(kernel, target, yq);
                        }
                        full_total += cnt / kk as f64;
                    } else {
                        let mut top_keys: Vec<u64> = (0..n)
                            .map(|i| pack_dist_index_key(dists[qi * n + i], i))
                            .collect();
                        top_keys.select_nth_unstable(kk);
                        let mut cnt: f64 = 0.0;
                        for &key in top_keys.iter().take(kk) {
                            let idx = unpack_index(key);
                            cnt += eval_utility(kernel, train_targets[idx], yq);
                        }
                        full_total += cnt / kk as f64;
                    }
                }
            } else {
                // ---- 2b. Exact register sort mode (full exact, L = N) ----
                // Deterministic block reduction. Blocks are fixed runs of
                // QUERY_BLOCK global query indices. Each block is summed
                // sequentially in query order, blocks run in parallel, and the
                // block sums are folded into phi_sum in block-index order.
                // Rayon's `reduce` combined partial sums in a
                // schedule-dependent order, which made results differ at the
                // last bit between runs. Here the summation tree depends only on
                // the query indices, not on thread count or scheduling.
                let first_block = start / QUERY_BLOCK;
                let last_block = (stop - 1) / QUERY_BLOCK;
                let block_sums: Vec<Vec<f64>> = (first_block..=last_block)
                    .into_par_iter()
                    .map(|block| {
                        let lo = (block * QUERY_BLOCK).max(start);
                        let hi = ((block + 1) * QUERY_BLOCK).min(stop);
                        let mut acc = vec![0.0f64; n];
                        let mut keys = vec![0u64; n];
                        let mut scratch = vec![0u64; n];
                        let mut s = vec![0.0f64; n];
                        for q_global in lo..hi {
                            let qi = q_global - start;
                            exact_query_contribution(
                                &dists[qi * n..(qi + 1) * n],
                                q_targets[q_global],
                                train_targets,
                                kernel,
                                &ratios,
                                &mut keys,
                                &mut scratch,
                                &mut s,
                                &mut acc,
                                query_weights.map_or(1.0, |w| w[q_global]),
                            );
                        }
                        acc
                    })
                    .collect();
                for block_sum in &block_sums {
                    for (total, v) in phi_sum.iter_mut().zip(block_sum.iter()) {
                        *total += *v;
                    }
                }

                // Full coalition value: mean of top-K utilities.
                let kk = k.min(n);
                for qi in 0..b_len {
                    let yq = q_targets[start + qi];
                    let scale = query_weights.map_or(1.0, |w| w[start + qi]);
                    let value = if kk >= n {
                        // All rows in top-K: sum all utilities directly.
                        let mut cnt: f64 = 0.0;
                        for &target in train_targets.iter().take(n) {
                            cnt += eval_utility(kernel, target, yq);
                        }
                        cnt / kk as f64
                    } else {
                        let mut top_keys: Vec<u64> = (0..n)
                            .map(|i| pack_dist_index_key(dists[qi * n + i], i))
                            .collect();
                        top_keys.select_nth_unstable(kk);
                        let mut cnt: f64 = 0.0;
                        for &key in top_keys.iter().take(kk) {
                            let idx = unpack_index(key);
                            cnt += eval_utility(kernel, train_targets[idx], yq);
                        }
                        cnt / kk as f64
                    };
                    full_total += scale * value;
                }
            }
        } else if sybil_epsilon.is_some() {
            // `Some(eps)` -- including eps == 0.0, which removes exact
            // duplicates. This used to require `eps > 0.0`, so `Some(0.0)` fell
            // through *both* branches and returned an all-zero result while
            // still reporting a non-zero nu_full.
            // ---- 2b. Sybil mode: first-seen dedup + Abel quickselect ----
            for qi in 0..b_len {
                let yq = q_targets[start + qi];
                let scale = query_weights.map_or(1.0, |w| w[start + qi]);
                let q_dists = &dists[qi * n..(qi + 1) * n];

                // Build filtered unique rows in distance order.
                let mut tmp_order: Vec<usize> = (0..n).collect();
                tmp_order.sort_unstable_by(|&a, &b| {
                    q_dists[a].total_cmp(&q_dists[b]).then_with(|| a.cmp(&b))
                });

                let mut unique_order: Vec<usize> = Vec::with_capacity(n);
                let mut unique_utils: Vec<f64> = Vec::with_capacity(n);
                for &row_idx in tmp_order.iter() {
                    if is_unique[row_idx] {
                        unique_order.push(row_idx);
                        unique_utils.push(eval_utility(kernel, train_targets[row_idx], yq));
                    }
                }

                // Exact recurrence over unique rows using Abel pivot mode.
                // Build distance sub-slice for unique rows.
                let unique_dists: Vec<f64> = unique_order.iter().map(|&r| q_dists[r]).collect();

                // Temporary phi buffer for unique rows, then scatter to
                // original indices.
                let mut unique_phi = vec![0.0f64; unique_order.len()];

                knn_shapley_abel_fast(
                    &unique_dists,
                    &unique_utils,
                    unique_utils.iter().sum::<f64>(),
                    &ratios,
                    k,
                    None, // full exact mode for unique rows
                    &mut keys_buf,
                    &mut scratch_buf,
                    &mut s_buf,
                    &mut unique_phi,
                );

                // Scatter unique-row phi to original indices.
                for (pos, &row_idx) in unique_order.iter().enumerate() {
                    phi_sum[row_idx] += scale * unique_phi[pos];
                }

                // Full coalition value over unique rows.
                let kk = k.min(unique_order.len());
                let cnt: f64 = unique_utils.iter().take(kk).sum();
                full_total += scale * (cnt / kk as f64);
            }
        }
    }

    // Uniform averaging divides by M. With weights the weights already sum to 1,
    // so no division is needed (dividing by 1.0 is exact).
    let norm = if query_weights.is_some() { 1.0 } else { m as f64 };
    let phi: Vec<f64> = phi_sum.iter().map(|v| v / norm).collect();
    apply_score_clamp(&phi, score_clamp)?;
    let nu_full = full_total / norm;

    Ok(KNNShapleyResult {
        phi,
        n,
        n_queries: m,
        k,
        query_batch_size: batch,
        estimated_peak_bytes: n * batch * (8 + 37),
        branch: "recurrence".to_string(),
        nu_full,
        kernel: kernel.name().to_string(),
    })
}

/// Exact KNN-Shapley with a configurable utility kernel and uniform query
/// averaging, `phi = (1/M) sum_q phi_q`. See [`knn_shapley_weighted`] for the
/// argument meanings and for per-query weights.
#[allow(clippy::too_many_arguments)]
pub fn knn_shapley_with_utility(
    train: &[f64],
    train_targets: &[f64],
    n: usize,
    dim: usize,
    queries: &[f64],
    query_targets: &[f64],
    m: usize,
    query_dim: usize,
    k: usize,
    query_batch_size: Option<usize>,
    max_queries: Option<usize>,
    seed: u64,
    kernel: UtilityKernel,
    sybil_epsilon: Option<f64>,
    frontier_l: Option<usize>,
    score_clamp: Option<f64>,
) -> Result<KNNShapleyResult> {
    knn_shapley_weighted(
        train,
        train_targets,
        n,
        dim,
        queries,
        query_targets,
        m,
        query_dim,
        k,
        query_batch_size,
        max_queries,
        seed,
        kernel,
        sybil_epsilon,
        frontier_l,
        score_clamp,
        None,
    )
}

/// Simple PRNG for deterministic subsampling (PCG64-lite, xorshift-based).
struct SmallRng {
    state: u64,
    inc: u64,
}

impl SmallRng {
    fn new(seed: u64) -> Self {
        Self {
            state: 0,
            inc: (seed.wrapping_shl(1) | 1),
        }
    }

    fn next(&mut self) -> u64 {
        let old = self.state;
        self.state = old.wrapping_mul(6364136223846793005).wrapping_add(self.inc);
        let xorshifted = ((old >> 18) ^ old) >> 27;
        let rot = old >> 59;
        xorshifted.rotate_right(rot as u32)
    }
}

fn small_rng(seed: u64) -> SmallRng {
    SmallRng::new(seed)
}

/// Validate a query-weight vector: one finite, non-negative weight per query,
/// summing to 1 within `1e-9`.
pub fn validate_query_weights(weights: &[f64], m: usize) -> Result<()> {
    if weights.len() != m {
        return Err(DshapCoreError::Knn(format!(
            "query_weights has {} entries but there are {m} queries",
            weights.len()
        )));
    }
    if let Some(bad) = weights.iter().find(|w| !w.is_finite() || **w < 0.0) {
        return Err(DshapCoreError::Knn(format!(
            "query_weights must be finite and >= 0, got {bad}"
        )));
    }
    let total: f64 = weights.iter().sum();
    if (total - 1.0).abs() > 1e-9 {
        return Err(DshapCoreError::Knn(format!(
            "query_weights must sum to 1, got {total}"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distances_are_translation_invariant_on_offset_data() {
        // Coordinates with a large common offset and a small spread. Without
        // centring, the f64 norm expansion lost the ranking at these
        // magnitudes, so the shifted run disagreed with the unshifted one.
        let mut rng = small_rng(0x0FF5E7);
        let mut draw = || (rng.next() >> 11) as f64 / (1u64 << 53) as f64;
        let (n, m, spread) = (300usize, 40usize, 1e-3f64);
        let x: Vec<f64> = (0..n * 2).map(|_| spread * draw()).collect();
        let q: Vec<f64> = (0..m * 2).map(|_| spread * draw()).collect();
        let shift = [1000.0f64, -250.0];
        let shifted = |v: &[f64]| -> Vec<f64> {
            v.iter().enumerate().map(|(i, &x)| x + shift[i % 2]).collect()
        };
        let y: Vec<i64> = (0..n).map(|i| (x[2 * i] > 0.5 * spread) as i64).collect();
        let yq: Vec<i64> = (0..m).map(|i| (q[2 * i] > 0.5 * spread) as i64).collect();
        let run = |xs: &[f64], qs: &[f64]| {
            knn_shapley(xs, &y, n, 2, qs, &yq, m, 2, 3, None, None, 0, None)
                .unwrap()
                .phi
        };
        let base = run(&x, &q);
        let moved = run(&shifted(&x), &shifted(&q));
        for (i, (a, b)) in base.iter().zip(moved.iter()).enumerate() {
            assert!((a - b).abs() < 1e-9, "phi[{i}]: {a} vs {b}");
        }
    }

    #[test]
    fn ratio_vector_matches_python() {
        // k=2, n=5 -> min(2, i)/i/2 for i = 1..4
        let expected = [0.5, 0.5, 1.0 / 3.0, 0.25];
        let got = knn_ratio_vector(5, 2).unwrap();
        assert_eq!(got.len(), 4);
        for (e, g) in expected.iter().zip(got.iter()) {
            assert!((e - g).abs() < 1e-15);
        }
    }

    #[test]
    fn kernel_from_spec_parses() {
        assert_eq!(
            UtilityKernel::from_spec("discrete").unwrap(),
            UtilityKernel::DiscreteMatch
        );
        assert_eq!(
            UtilityKernel::from_spec("l1:0.5").unwrap(),
            UtilityKernel::ContinuousL1 { scale: 0.5 }
        );
        assert_eq!(
            UtilityKernel::from_spec("rbf:2.0").unwrap(),
            UtilityKernel::GaussianRBF { gamma: 2.0 }
        );
        assert_eq!(
            UtilityKernel::from_spec("direct").unwrap(),
            UtilityKernel::DirectScore
        );
        assert!(UtilityKernel::from_spec("l1:0").is_err());
        assert!(UtilityKernel::from_spec("l1:-1").is_err());
        assert!(UtilityKernel::from_spec("rbf:0").is_err());
        assert!(UtilityKernel::from_spec("l1:nan").is_err());
        assert!(UtilityKernel::from_spec("bogus").is_err());
        assert!(UtilityKernel::from_spec("l1").is_err());
    }

    fn run_kernel(kernel: UtilityKernel) -> KNNShapleyResult {
        // 6 rows, 1 query, 1 feature; deterministic.
        let train = vec![0.0f64, 0.1, 2.0, 5.0, 5.1, 9.0];
        let train_f = vec![1.0f64, 1.0, 0.0, 1.0, 1.0, 0.0];
        let queries = vec![0.05f64];
        let query_f = vec![1.0f64];
        knn_shapley_with_utility(
            &train, &train_f, 6, 1, &queries, &query_f, 1, 1, 3, None, None, 0, kernel, None, None, None,
        )
        .unwrap()
    }

    #[test]
    fn discrete_kernel_matches_legacy_path() {
        let via_wrapper = {
            let train = vec![0.0f64, 0.1, 2.0, 5.0, 5.1, 9.0];
            let train_labels = vec![1i64, 1, 0, 1, 1, 0];
            let queries = vec![0.05f64];
            let query_labels = vec![1i64];
            knn_shapley(
                &train,
                &train_labels,
                6,
                1,
                &queries,
                &query_labels,
                1,
                1,
                3,
                None,
                None,
                0,
                None,
            )
            .unwrap()
        };
        let via_kernel = run_kernel(UtilityKernel::DiscreteMatch);
        assert_eq!(via_wrapper.branch, via_kernel.branch);
        for (a, b) in via_wrapper.phi.iter().zip(via_kernel.phi.iter()) {
            assert!((a - b).abs() < 1e-12);
        }
        assert_eq!(via_kernel.kernel, "discrete");
    }

    #[test]
    fn efficiency_holds_for_continuous_kernels() {
        for kernel in [
            UtilityKernel::ContinuousL1 { scale: 2.0 },
            UtilityKernel::GaussianRBF { gamma: 1.5 },
            UtilityKernel::DirectScore,
        ] {
            let result = run_kernel(kernel);
            let sum: f64 = result.phi.iter().sum();
            assert!(
                (sum - result.nu_full).abs() < 1e-9,
                "efficiency axiom violated for {kernel:?}: sum={sum} nu_full={}",
                result.nu_full
            );
        }
    }

    #[test]
    fn direct_score_is_identity_utility() {
        // With one query and k = n, every row's marginal contribution to
        // ν(full) is its own utility / N (telescoping from the leaves),
        // so with DirectScore the ranking must reflect utility magnitudes.
        let train = vec![0.0f64; 4];
        let scores = vec![0.9f64, 0.5, 0.1, 0.0];
        let queries = vec![0.0f64];
        let query_score = vec![1.0f64];
        let result = knn_shapley_with_utility(
            &train,
            &scores,
            4,
            1,
            &queries,
            &query_score,
            1,
            1,
            4,
            None,
            None,
            0,
            UtilityKernel::DirectScore,
            None,
            None,
            None,
        )
        .unwrap();
        assert!(result.phi[0] > result.phi[1]);
        assert!(result.phi[1] > result.phi[2]);
        assert!(result.phi[2] >= result.phi[3]);
    }

    #[test]
    fn multi_query_results_do_not_depend_on_batch_size() {
        // Regression: `map_init`'s per-thread scratch is reused across queries,
        // so the per-query phi accumulator must be cleared for every query.
        // With batch = m several queries share a thread; with batch = 1 each
        // batch holds a single query. Both must produce identical phi.
        //
        // A 2-thread pool is forced so that one thread is guaranteed to handle
        // more than one query — otherwise this test cannot observe the bug.
        let n = 24usize;
        let dim = 2usize;
        let m = 64usize;
        let k = 3usize;
        let mut train = Vec::with_capacity(n * dim);
        for i in 0..n {
            train.push(i as f64 * 0.37);
            train.push((i as f64 * 0.11).sin());
        }
        let train_l: Vec<i64> = (0..n).map(|i| (i % 3) as i64).collect();
        let mut queries = Vec::with_capacity(m * dim);
        for j in 0..m {
            queries.push(j as f64 * 0.53);
            queries.push((j as f64 * 0.29).cos());
        }
        let query_l: Vec<i64> = (0..m).map(|j| (j % 3) as i64).collect();
        let train_t: Vec<f64> = train_l.iter().map(|&v| v as f64).collect();
        let query_t: Vec<f64> = query_l.iter().map(|&v| v as f64).collect();

        let run = |batch_size: Option<usize>| {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(2)
                .build()
                .expect("build 2-thread pool");
            pool.install(|| {
                knn_shapley_with_utility(
                    &train,
                    &train_t,
                    n,
                    dim,
                    &queries,
                    &query_t,
                    m,
                    dim,
                    k,
                    batch_size,
                    None,
                    0,
                    UtilityKernel::DiscreteMatch,
                    None,
                    None,
                    None,
                )
                .unwrap()
            })
        };

        let batched = run(None); // one batch containing all m queries
        let one_at_a_time = run(Some(1)); // a batch per query

        for (i, (a, b)) in batched
            .phi
            .iter()
            .zip(one_at_a_time.phi.iter())
            .enumerate()
        {
            assert!(
                (a - b).abs() < 1e-12,
                "phi[{i}] depends on batching: {a} vs {b}"
            );
        }

        // Efficiency sanity check: sum(phi) is the mean coalition value and must
        // stay bounded by the largest possible single-query utility (1.0).
        let total: f64 = batched.phi.iter().sum();
        assert!(
            (0.0..=1.0 + 1e-12).contains(&total),
            "sum(phi) = {total} violates Efficiency bounds"
        );
    }

    #[test]
    fn sybil_cluster_discount_first_seen_winner_take_all() {
        // Three near-identical rows at distance ~0 from the query plus one
        // far row. The first-seen row (index 0) keeps 100% of the cluster's
        // Shapley value; clones (indices 1, 2) get 0.0. This prevents the
        // clone-farming attack where copycats split a cluster's payout and
        // collectively take most of the reward.
        let train = vec![0.0f64, 1e-9, -1e-9, 100.0];
        let train_l = vec![1i64, 1, 1, 1];
        let queries = vec![0.0f64];
        let query_l = vec![1i64];

        let base = knn_shapley(
            &train, &train_l, 4, 1, &queries, &query_l, 1, 1, 3, None, None, 0, None,
        )
        .unwrap();
        let discounted = knn_shapley_with_utility(
            &train,
            &[1.0, 1.0, 1.0, 1.0],
            4,
            1,
            &queries,
            &[1.0],
            1,
            1,
            3,
            None,
            None,
            0,
            UtilityKernel::DiscreteMatch,
            Some(1e-6),
            None, // frontier_l
            None, // score_clamp
        )
        .unwrap();

        // First-seen row (index 0) keeps the cluster value; clones get 0.0.
        assert!(
            (discounted.phi[1] - 0.0).abs() < 1e-12,
            "clone 1 must receive 0.0, got {}",
            discounted.phi[1]
        );
        assert!(
            (discounted.phi[2] - 0.0).abs() < 1e-12,
            "clone 2 must receive 0.0, got {}",
            discounted.phi[2]
        );
        assert!(
            discounted.phi[0] > 0.0,
            "first-seen row must receive positive value, got {}",
            discounted.phi[0]
        );

        // Efficiency is preserved exactly: Σ φ_i ≡ ν(D_dedup) − ν(∅).
        assert!(
            (discounted.phi.iter().sum::<f64>() - discounted.nu_full).abs() < 1e-9,
            "efficiency violated: sum={} nu_full={}",
            discounted.phi.iter().sum::<f64>(),
            discounted.nu_full
        );

        // Clone total is zero — cloning yields zero net payout gain.
        let clone_total = discounted.phi[1] + discounted.phi[2];
        assert!(
            clone_total.abs() < 1e-12,
            "clones collectively received {clone_total}, expected 0.0"
        );

        // Without dedup the cluster's 1.0 of value was split four ways: the
        // author got 0.25 and the two clones collected 0.5 between them, which
        // is the farming payoff. With first-seen winner-take-all the author
        // takes the cluster's whole contribution (0.5) and the clones take
        // nothing, so the farm no longer pays -- and, importantly, the author
        // is not made worse off than their own undedup share.
        let dedup_total = discounted.phi[0]; // clones are 0
        assert!(
            dedup_total >= base.phi[0] - 1e-9,
            "first-seen row underpaid: dedup={} base={}",
            dedup_total,
            base.phi[0]
        );
        // ...and cloning must not conjure value: the author cannot end up with
        // more than the cluster was paid before cloning was discounted.
        let base_cluster = base.phi[0] + base.phi[1] + base.phi[2];
        assert!(
            dedup_total <= base_cluster + 1e-9,
            "dedup inflated the cluster payout: dedup={} base={}",
            dedup_total,
            base_cluster
        );
        assert!(
            base.phi[1] > 0.0 && base.phi[2] > 0.0,
            "fixture no longer exercises farming: clones got {:?} and {:?}",
            base.phi[1],
            base.phi[2]
        );
    }

    #[test]
    fn sybil_dedup_conserves_efficiency_beyond_ratio_collision() {
        // Regression for an off-by-one in the Abel kernel's ratio index.
        //
        // `ratio[p]` belongs to sorted position `p`, but the exact mode used
        // `ratio[p + 1]`. With k == 3 the two happen to be equal for the first
        // few positions (min(3,1)/1/3 == min(3,2)/2/3), which is why the
        // existing three-row fixture above never noticed. With k == 2 and
        // enough players the shift is visible and Efficiency breaks.
        //
        // Five distinct rows at distance 0..4 from the query, k = 2. Nothing is
        // deduplicated (so the game still has n_u = 5 == n players, which is
        // what puts the shifted index one past the end of `ratio`), and the
        // two ratio conventions diverge from sorted position 2 onwards.
        let train = vec![0.0f64, 1.0, 2.0, 3.0, 4.0];
        let train_t = vec![1.0f64, 0.0, 1.0, 0.0, 1.0];
        let queries = vec![0.0f64];
        let query_t = vec![1.0f64];
        let result = knn_shapley_with_utility(
            &train,
            &train_t,
            5,
            1,
            &queries,
            &query_t,
            1,
            1,
            2,
            None,
            None,
            0,
            UtilityKernel::DiscreteMatch,
            Some(1e-9), // dedup enabled, nothing dropped
            None,
            None,
        )
        .unwrap();

        let total: f64 = result.phi.iter().sum();
        assert!(
            (total - result.nu_full).abs() < 1e-9,
            "efficiency violated: sum={total} nu_full={}",
            result.nu_full
        );
    }

    #[test]
    fn sybil_with_no_duplicates_does_not_panic_and_conserves() {
        // `sybil_epsilon = Some(_)` used to index `ratio[n - 1]` on a vector of
        // length `n - 1` whenever nothing was dropped: an out-of-bounds panic
        // reachable from Python by passing a positive epsilon on distinct rows.
        let train = vec![0.0f64, 10.0, 20.0, 30.0];
        let train_t = vec![1.0f64, 0.0, 1.0, 0.0];
        let queries = vec![0.0f64];
        let query_t = vec![1.0f64];
        let result = knn_shapley_with_utility(
            &train,
            &train_t,
            4,
            1,
            &queries,
            &query_t,
            1,
            1,
            2,
            None,
            None,
            0,
            UtilityKernel::DiscreteMatch,
            Some(1e-6),
            None,
            None,
        )
        .unwrap();

        assert_eq!(result.phi.len(), 4);
        let total: f64 = result.phi.iter().sum();
        assert!(
            (total - result.nu_full).abs() < 1e-9,
            "efficiency violated: sum={total} nu_full={}",
            result.nu_full
        );
    }

    #[test]
    fn sybil_epsilon_zero_removes_exact_duplicates_only() {
        // `Some(0.0)` used to fall through both branches and return all zeros
        // with a non-zero nu_full: a silent payout wipe. Rows 0 and 1 are exact
        // duplicates, so the clone must get nothing and row 0 must keep playing.
        let train = vec![0.0f64, 0.0, 5.0, 9.0];
        let train_t = vec![1.0f64, 1.0, 0.0, 1.0];
        let queries = vec![0.0f64];
        let query_t = vec![1.0f64];

        let result = knn_shapley_with_utility(
            &train,
            &train_t,
            4,
            1,
            &queries,
            &query_t,
            1,
            1,
            2,
            None,
            None,
            0,
            UtilityKernel::DiscreteMatch,
            Some(0.0),
            None,
            None,
        )
        .unwrap();

        // The game is played over rows {0, 2, 3} in distance order with
        // utilities [1, 0, 1], k = 2 and ratios [0.5, 0.5, 1/3]:
        //   s[2] = 1/3, s[1] = 1/3 - 1/2 = -1/6, s[0] = -1/6 + 1/2 = 1/3.
        // nu(D_unique) is the mean of the top-2 utilities, (1 + 0) / 2 = 0.5.
        assert!((result.phi[0] - 1.0 / 3.0).abs() < 1e-12, "{:?}", result.phi);
        assert!(result.phi[1].abs() < 1e-12, "clone must receive 0.0");
        // Negative Shapley values are legitimate in a top-K game: row 2 crowds
        // a neighbour out of the neighbourhood.
        assert!((result.phi[2] + 1.0 / 6.0).abs() < 1e-12, "{:?}", result.phi);
        assert!((result.phi[3] - 1.0 / 3.0).abs() < 1e-12, "{:?}", result.phi);

        assert!((result.nu_full - 0.5).abs() < 1e-12, "{}", result.nu_full);
        let total: f64 = result.phi.iter().sum();
        assert!(
            (total - result.nu_full).abs() < 1e-12,
            "efficiency violated: sum={total} nu_full={}",
            result.nu_full
        );
        assert!(total > 0.0, "an all-zero payout is the bug");
    }

    #[test]
    fn radix_sort_matches_sort_unstable() {
        // The radix path must reproduce `sort_unstable` exactly: heavy distance
        // ties, all-equal distances (every pass skipped), wide spreads, and
        // lengths on both sides of RADIX_MIN_LEN. The scratch buffer is dirtied
        // first to prove its prior contents never leak into the result.
        let mut rng = small_rng(0xD15_7A7CE);
        for &n in &[0usize, 1, 2, 255, 256, 257, 1000, 5000] {
            for &levels in &[1u64, 4, 64, 1 << 20, u64::MAX] {
                let source: Vec<u64> = (0..n)
                    .map(|i| {
                        let d = (rng.next() % levels) as f64 * 0.37;
                        pack_dist_index_key(d, i)
                    })
                    .collect();
                let mut expected = source.clone();
                expected.sort_unstable();

                let mut actual = source.clone();
                let mut scratch = vec![0xDEAD_BEEF_DEAD_BEEFu64; n + 3];
                radix_sort_packed_keys(&mut actual, &mut scratch);
                assert_eq!(actual, expected, "n={n} levels={levels}");
            }
        }
    }

    #[test]
    fn abel_kernel_efficiency_holds_on_radix_path() {
        // n_u >= RADIX_MIN_LEN routes the exact kernel through the radix sort.
        // Efficiency must still hold: sum(phi) equals the top-K mean utility.
        let n = 600;
        let k = 5;
        let mut rng = small_rng(42);
        let dists: Vec<f64> = (0..n).map(|_| (rng.next() % 10_000) as f64).collect();
        let utils: Vec<f64> = (0..n).map(|_| (rng.next() % 2) as f64).collect();
        let ratios = knn_ratio_vector(n, k).unwrap();

        let mut keys = vec![0u64; n];
        let mut scratch = vec![0u64; n];
        let mut s = vec![0.0f64; n];
        let mut phi = vec![0.0f64; n];
        knn_shapley_abel_fast(
            &dists,
            &utils,
            utils.iter().sum(),
            &ratios,
            k,
            None,
            &mut keys,
            &mut scratch,
            &mut s,
            &mut phi,
        );

        let mut ranked: Vec<u64> = dists
            .iter()
            .enumerate()
            .map(|(i, &d)| pack_dist_index_key(d, i))
            .collect();
        ranked.sort_unstable();
        let nu: f64 = ranked[..k]
            .iter()
            .map(|&key| utils[unpack_index(key)])
            .sum::<f64>()
            / k as f64;
        let total: f64 = phi.iter().sum();
        assert!((total - nu).abs() < 1e-9, "sum={total} nu={nu}");
    }

    #[test]
    fn abel_kernel_ignores_reused_buffer_tail() {
        // The Sybil path hands `knn_shapley_abel_fast` buffers sized for the
        // full row count while the game is only `n_u` rows, and it reuses them
        // across queries. Sorting the whole buffer pulled stale keys from the
        // previous query into the game: index 0 appeared twice, the whole
        // payout collapsed onto row 0 and efficiency broke. Reused oversized
        // buffers must give exactly the same answer as snug ones.
        let dists = [0.0f64, 25.0, 81.0];
        let utils = [1.0f64, 0.0, 1.0];
        let ratios = knn_ratio_vector(4, 2).unwrap();

        let mut snug_keys = vec![0u64; 3];
        let mut snug_scratch = vec![0u64; 3];
        let mut snug_s = vec![0.0f64; 3];
        let mut snug_phi = vec![0.0f64; 3];
        knn_shapley_abel_fast(
            &dists,
            &utils,
            2.0,
            &ratios,
            2,
            None,
            &mut snug_keys,
            &mut snug_scratch,
            &mut snug_s,
            &mut snug_phi,
        );

        // Same game through oversized buffers dirtied by an earlier query.
        let mut keys = vec![0x41C8_0000_0000_0003u64; 64];
        let mut scratch = vec![0x41C8_0000_0000_0003u64; 64];
        let mut s = vec![7.0f64; 64];
        let mut phi = vec![0.0f64; 3];
        knn_shapley_abel_fast(
            &dists,
            &utils,
            2.0,
            &ratios,
            2,
            None,
            &mut keys,
            &mut scratch,
            &mut s,
            &mut phi,
        );

        assert_eq!(phi, snug_phi);
        assert!((phi[0] - 1.0 / 3.0).abs() < 1e-12, "{phi:?}");
        assert!((phi[1] + 1.0 / 6.0).abs() < 1e-12, "{phi:?}");
        assert!((phi[2] - 1.0 / 3.0).abs() < 1e-12, "{phi:?}");
        // nu(D) for k = 2 over utilities [1, 0, 1] is the top-2 mean, 0.5.
        let total: f64 = phi.iter().sum();
        assert!((total - 0.5).abs() < 1e-12, "sum={total}");
    }

    #[test]
    fn additive_branch_uses_kernel() {
        // N < K with continuous utilities still obeys additive closed form.
        let train = vec![0.0f64, 1.0];
        let train_t = vec![0.0f64, 1.0];
        let queries = vec![0.0f64];
        let query_t = vec![1.0f64];
        let result = knn_shapley_with_utility(
            &train,
            &train_t,
            2,
            1,
            &queries,
            &query_t,
            1,
            1,
            10, // k > n -> additive
            None,
            None,
            0,
            UtilityKernel::ContinuousL1 { scale: 1.0 },
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(result.branch, "additive");
        // u(0, 1) = 0, u(1, 1) = 1; phi_i = u_i / (m * k) = u_i / 10.
        assert!((result.phi[0] - 0.0).abs() < 1e-12);
        assert!((result.phi[1] - 0.1).abs() < 1e-12);
        assert_eq!(result.kernel, "l1");
    }

    #[test]
    fn additive_branch_when_n_less_than_k() {
        let train = vec![0.0f64; 6]; // 3 rows, dim=2
        let train_labels = vec![0, 1, 0];
        let queries = vec![0.0f64; 4]; // 2 queries, dim=2
        let query_labels = vec![0, 1];
        let result = knn_shapley(
            &train,
            &train_labels,
            3,
            2,
            &queries,
            &query_labels,
            2,
            2,
            9, // k > n
            None,
            None,
            0,
            None,
        )
        .unwrap();
        assert_eq!(result.branch, "additive");
        // additive: weight = count(query_label) / (n_queries * k)
        // label 0: count=1 → 1/(2*9) = 1/18; rows 0, 2 match
        // label 1: count=1 → 1/18; row 1 matches
        assert!((result.phi[0] - 1.0 / 18.0).abs() < 1e-12);
        assert!((result.phi[1] - 1.0 / 18.0).abs() < 1e-12);
        assert!((result.phi[2] - 1.0 / 18.0).abs() < 1e-12);
    }

    #[test]
    fn filter_first_seen_unique_matches_brute_force() {
        // The norm-window (BTreeMap) implementation must be exactly equivalent
        // to the O(N^2) definition it replaces, including first-seen order.
        let n = 40usize;
        let dim = 3usize;
        let mut train = vec![0.0f64; n * dim];
        for j in 0..n {
            for d in 0..dim {
                train[j * dim + d] = ((j * 7 + d * 13) % 11) as f64 * 0.5;
            }
        }
        // Rows 5, 6 and 7 are exact copies of row 2 (the first-seen row).
        for j in [5usize, 6, 7] {
            for d in 0..dim {
                train[j * dim + d] = train[2 * dim + d];
            }
        }
        let eps = 1e-9;
        let got = filter_first_seen_unique_fast(&train, n, dim, eps);

        let mut expected: Vec<usize> = Vec::new();
        for j in 0..n {
            let mut duplicate_of_earlier = false;
            for &i in expected.iter() {
                let mut dist_sq = 0.0f64;
                for d in 0..dim {
                    let diff = train[j * dim + d] - train[i * dim + d];
                    dist_sq += diff * diff;
                }
                if dist_sq <= eps * eps {
                    duplicate_of_earlier = true;
                    break;
                }
            }
            if !duplicate_of_earlier {
                expected.push(j);
            }
        }

        assert_eq!(got, expected);
        assert!(got.contains(&2));
        assert!(!got.contains(&5) && !got.contains(&6) && !got.contains(&7));
    }

    #[test]
    fn score_clamp_rejects_non_finite_values_instead_of_panicking() {
        let phi = vec![1.0, f64::NAN, 2.0];
        let err = apply_score_clamp(&phi, None).expect_err("NaN must be rejected");
        assert!(format!("{err}").contains("non-finite"));
    }
}


#[cfg(test)]
mod query_weight_tests {
    use super::*;

    fn fixture() -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
        // 12 rows, 2 features, 4 queries, 3 classes.
        let train: Vec<f64> = (0..12)
            .flat_map(|i| {
                let t = i as f64;
                [(t * 0.37).sin() * 3.0, (t * 0.91).cos() * 2.0]
            })
            .collect();
        let train_y: Vec<f64> = (0..12).map(|i| (i % 3) as f64).collect();
        let queries = vec![0.1, 0.2, -1.0, 0.5, 2.0, -0.3, 0.7, 1.4];
        let query_y = vec![0.0, 1.0, 2.0, 0.0];
        (train, train_y, queries, query_y)
    }

    #[test]
    fn uniform_weights_match_unweighted() {
        let (train, train_y, queries, query_y) = fixture();
        let base = knn_shapley_with_utility(
            &train, &train_y, 12, 2, &queries, &query_y, 4, 2, 3, None, None, 0,
            UtilityKernel::DiscreteMatch, None, None, None,
        )
        .unwrap();
        let w = vec![0.25f64; 4];
        let weighted = knn_shapley_weighted(
            &train, &train_y, 12, 2, &queries, &query_y, 4, 2, 3, None, None, 0,
            UtilityKernel::DiscreteMatch, None, None, None, Some(&w[..]),
        )
        .unwrap();
        for (a, b) in base.phi.iter().zip(weighted.phi.iter()) {
            assert!((a - b).abs() < 1e-12);
        }
        assert!((base.nu_full - weighted.nu_full).abs() < 1e-12);
    }

    #[test]
    fn weighted_efficiency_holds() {
        let (train, train_y, queries, query_y) = fixture();
        let w = vec![0.1f64, 0.6, 0.0, 0.3];
        let r = knn_shapley_weighted(
            &train, &train_y, 12, 2, &queries, &query_y, 4, 2, 3, None, None, 0,
            UtilityKernel::DiscreteMatch, None, None, None, Some(&w[..]),
        )
        .unwrap();
        let sum: f64 = r.phi.iter().sum();
        assert!((sum - r.nu_full).abs() < 1e-12);
    }

    #[test]
    fn rejects_bad_weights() {
        let (train, train_y, queries, query_y) = fixture();
        let call = |w: &[f64]| {
            knn_shapley_weighted(
                &train, &train_y, 12, 2, &queries, &query_y, 4, 2, 3, None, None, 0,
                UtilityKernel::DiscreteMatch, None, None, None, Some(w),
            )
        };
        assert!(call(&[0.5f64, 0.5, 0.5, 0.5][..]).is_err()); // sums to 2
        assert!(call(&[1.5f64, -0.5, 0.0, 0.0][..]).is_err()); // negative
        assert!(call(&[0.5f64, 0.5, 0.0][..]).is_err()); // wrong length
        assert!(call(&[f64::NAN, 0.0, 0.0, 1.0][..]).is_err());
    }

    #[test]
    fn exact_path_is_bit_identical_across_thread_counts_and_runs() {
        let n = 300usize;
        let dim = 3usize;
        let m = 100usize;
        let train: Vec<f64> = (0..n * dim).map(|i| ((i as f64) * 0.618).sin() * 2.0).collect();
        let train_y: Vec<f64> = (0..n).map(|i| (i % 4) as f64).collect();
        let queries: Vec<f64> = (0..m * dim).map(|i| ((i as f64) * 0.371).cos() * 2.0).collect();
        let query_y: Vec<f64> = (0..m).map(|j| (j % 4) as f64).collect();
        let raw: Vec<f64> = (0..m).map(|j| 1.0 + (j % 7) as f64).collect();
        let total: f64 = raw.iter().sum();
        let weights: Vec<f64> = raw.iter().map(|v| v / total).collect();

        let run = |threads: usize, w: Option<&[f64]>| -> Vec<u64> {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("build pool");
            let result = pool
                .install(|| {
                    knn_shapley_weighted(
                        &train,
                        &train_y,
                        n,
                        dim,
                        &queries,
                        &query_y,
                        m,
                        dim,
                        5,
                        Some(40),
                        None,
                        0,
                        UtilityKernel::DiscreteMatch,
                        None,
                        None,
                        None,
                        w,
                    )
                })
                .expect("kernel");
            result.phi.iter().map(|v| v.to_bits()).collect()
        };

        let uniform = run(1, None);
        assert_eq!(uniform, run(4, None));
        assert_eq!(uniform, run(4, None));
        let weighted = run(1, Some(&weights[..]));
        assert_eq!(weighted, run(3, Some(&weights[..])));
        assert_eq!(weighted, run(4, Some(&weights[..])));
    }
}
