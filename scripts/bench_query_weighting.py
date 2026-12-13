#!/usr/bin/env python3
"""Query weighting under a 95/5 validation imbalance, on the real diamonds table.

Rare manifold: the largest 5% of diamonds by carat (training-pool rows with
carat at or above the 95th percentile). Validation set: 950 queries drawn from
the common manifold and 50 from the rare one, so 5% of queries are rare.

Compares three query-weight schemes on the same split:
  * uniform 1/M (the standard average);
  * validation-density weights (`compute_inverse_density_weights`): weight by mean
    distance to the other validation queries;
  * training-scarcity weights (`compute_training_scarcity_weights`, k=10, power=2):
    weight by mean distance to the training pool, raised to a power.

Reports, per seed:
  * the share of total payout held by rare-manifold training rows;
  * the efficiency residual |sum(phi) - nu_w(D)|, where nu_w is recomputed by
    brute force from the definition, independent of the kernel.

Data: the ggplot2 `diamonds` table via `scripts/bench/prepare_diamonds.py`
(encoded, standardised; label = cut). Nothing is synthetic.

Usage:
    python scripts/bench_query_weighting.py [--wheel PATH] [--seeds 5] [--json OUT]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

sys.path.insert(0, str(Path(__file__).resolve().parent / "bench"))
from prepare_diamonds import encode, fetch_wheel, load_source, standardise

from dshap.knn import knn_shapley
from dshap.knn.exact import compute_inverse_density_weights, compute_training_scarcity_weights

N_QUERIES = 1000
RARE_QUERIES = 50  # 5% of the validation set
RARE_QUANTILE = 0.95
K = 5


def load_dataset(wheel: Path | None) -> tuple[NDArray[np.float64], NDArray[np.int64], str]:
    if wheel is None:
        with tempfile.TemporaryDirectory() as tmp:
            raw, rows = load_source(fetch_wheel(Path(tmp)))
    else:
        raw, rows = load_source(wheel)
    matrix = encode(rows)
    standardise(matrix, len(matrix[0]) - 1)
    arr = np.asarray(matrix, dtype=np.float64)
    return arr[:, :-1], arr[:, -1].astype(np.int64), hashlib.sha256(raw).hexdigest()


def split(x: NDArray[np.float64], y: NDArray[np.int64], seed: int) -> dict[str, NDArray[Any]]:
    """Carve a 95/5 validation set and a training pool from the real rows."""
    rng = np.random.default_rng(seed)
    carat = x[:, 0]  # standardised carat; monotone in raw carat
    threshold = np.quantile(carat, RARE_QUANTILE)
    rare_idx = np.flatnonzero(carat >= threshold)
    common_idx = np.flatnonzero(carat < threshold)
    q_rare = rng.choice(rare_idx, size=RARE_QUERIES, replace=False)
    q_common = rng.choice(common_idx, size=N_QUERIES - RARE_QUERIES, replace=False)
    q_idx = np.concatenate([q_common, q_rare])
    held = np.zeros(x.shape[0], dtype=bool)
    held[q_idx] = True
    train_idx = np.flatnonzero(~held)
    return {
        "x_train": x[train_idx],
        "y_train": y[train_idx],
        "rare_train_mask": carat[train_idx] >= threshold,
        "x_val": x[q_idx],
        "y_val": y[q_idx],
        "rare_val_mask": np.r_[
            np.zeros(N_QUERIES - RARE_QUERIES, bool), np.ones(RARE_QUERIES, bool)
        ],
    }


def brute_nu_w(
    x: NDArray[np.float64],
    y: NDArray[np.int64],
    q: NDArray[np.float64],
    yq: NDArray[np.int64],
    w: NDArray[np.float64],
    k: int,
) -> float:
    """nu_w(D) = sum_q w_q * (1/K) * #{top-K neighbours with matching label}.

    Distance ties are broken by row index (stable sort), the same convention as
    the kernel. The diamonds table has exact duplicate feature rows, so the
    top-K set is not unique without a tie rule.
    """
    total = 0.0
    chunk = 100
    x_sq = np.einsum("ij,ij->i", x, x)
    for start in range(0, q.shape[0], chunk):
        qc = q[start : start + chunk]
        d2 = x_sq[None, :] - 2.0 * (qc @ x.T) + np.einsum("ij,ij->i", qc, qc)[:, None]
        top = np.argsort(d2, axis=1, kind="stable")[:, :k]
        hits = (y[top] == yq[start : start + chunk, None]).mean(axis=1)
        total += float(np.dot(w[start : start + chunk], hits))
    return total


def run_seed(seed: int, x: NDArray[np.float64], y: NDArray[np.int64]) -> dict[str, Any]:
    s = split(x, y, seed)
    m = N_QUERIES
    uniform = np.full(m, 1.0 / m)
    density = compute_inverse_density_weights(s["x_val"], K)
    scarcity = compute_training_scarcity_weights(s["x_val"], s["x_train"], k=10, power=2.0)

    out: dict[str, Any] = {"seed": seed, "n_train": int(s["x_train"].shape[0])}
    for name, w in (
        ("uniform", uniform),
        ("inverse_density", density),
        ("training_scarcity", scarcity),
    ):
        t0 = time.perf_counter()
        res = knn_shapley(
            s["x_train"],
            s["y_train"],
            s["x_val"],
            s["y_val"],
            k=K,
            precision="float64",
            query_weights=w,
        )
        elapsed = time.perf_counter() - t0
        total = float(res.phi.sum())
        rare_share = float(res.phi[s["rare_train_mask"]].sum() / total)
        expected = brute_nu_w(s["x_train"], s["y_train"], s["x_val"], s["y_val"], w, K)
        out[name] = {
            "rare_payout_share": rare_share,
            "rare_query_weight_share": float(w[s["rare_val_mask"]].sum()),
            "efficiency_residual": abs(total - expected),
            "nu_w": expected,
            "seconds": elapsed,
        }
    base = out["uniform"]["rare_payout_share"]
    out["rare_payout_ratio"] = out["inverse_density"]["rare_payout_share"] / base
    out["scarcity_payout_ratio"] = out["training_scarcity"]["rare_payout_share"] / base
    return out


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--wheel", type=Path, default=None)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()

    x, y, sha = load_dataset(args.wheel)
    runs = [run_seed(seed, x, y) for seed in range(args.seeds)]

    def stat(path: list[str]) -> tuple[float, float]:
        vals = []
        for r in runs:
            v: Any = r
            for p in path:
                v = v[p]
            vals.append(float(v))
        arr = np.asarray(vals)
        return float(arr.mean()), float(arr.std())

    schemes = ("uniform", "inverse_density", "training_scarcity")
    summary = {
        "uniform_rare_share": stat(["uniform", "rare_payout_share"]),
        "inverse_rare_share": stat(["inverse_density", "rare_payout_share"]),
        "scarcity_rare_share": stat(["training_scarcity", "rare_payout_share"]),
        "rare_ratio": stat(["rare_payout_ratio"]),
        "scarcity_ratio": stat(["scarcity_payout_ratio"]),
        "max_efficiency_residual": max(
            r[name]["efficiency_residual"] for r in runs for name in schemes
        ),
    }
    doc = {
        "dataset": "ggplot2 diamonds (plotnine wheel)",
        "source_sha256": sha,
        "k": K,
        "n_queries": N_QUERIES,
        "rare_queries": RARE_QUERIES,
        "rare_definition": f"carat >= {RARE_QUANTILE} quantile of the training pool",
        "runs": runs,
        "summary": summary,
    }
    print(json.dumps(summary, indent=2))
    if args.json:
        args.json.write_text(json.dumps(doc, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
