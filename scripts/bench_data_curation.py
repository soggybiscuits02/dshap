#!/usr/bin/env python3
"""Downstream data-curation benchmark: does paying for high-phi data help a model?

Base data are the real ggplot2 `diamonds` rows (via the pinned plotnine wheel,
see `scripts/bench/prepare_diamonds.py`). The only injected perturbations are the
experimental manipulations this benchmark exists to test:

* label flips: a fraction of training rows get a different, random cut label;
* Sybil clones: exact copies (features and label) of random training rows,
  appended after the originals, so the clone share of the final set is 20%.

Valuation uses a clean validation set. Downstream evaluation trains a logistic
regression on the curated training set and scores it on a clean held-out test
set. Nothing in the evaluation is synthetic.

Per seed, the script reports:
  * detection of label flips among the original rows: AUROC of -phi, precision of
    the lowest-phi K rows (K = number of flips), and precision of phi < 0;
  * clone handling: the share of clone rows with phi exactly 0.0;
  * downstream test accuracy after keeping the top fraction of rows under each
    ranking (dshap, random, centroid distance), plus "drop phi < 0" and a clean
    reference trained on the unpoisoned rows.

Usage:
    python scripts/bench_data_curation.py [--wheel PATH] [--seeds 5] [--json OUT]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import KNeighborsClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent / "bench"))
from prepare_diamonds import encode, fetch_wheel, load_source, standardise

from dshap.knn import knn_shapley

N_CLASSES = 5
FRACTIONS = (0.2, 0.4, 0.6, 0.8, 1.0)


@dataclass(frozen=True)
class Config:
    """Benchmark sizes and corruption levels; defaults are the reported run."""

    n_train: int = 4000
    n_val: int = 1000
    n_test: int = 5000
    flip_frac: float = 0.2
    clone_share: float = 0.2  # clones / final training-set size
    k: int = 5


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


MODELS = ("logistic", "hist_gbm", "knn")
MODEL = "logistic"


def make_model(name: str) -> Any:
    if name == "logistic":
        return LogisticRegression(max_iter=2000)
    if name == "hist_gbm":
        return HistGradientBoostingClassifier(random_state=0)
    if name == "knn":
        return KNeighborsClassifier(n_neighbors=15)
    raise ValueError(f"unknown model {name!r}")


def fit_accuracy(
    x_train: NDArray[np.float64],
    y_train: NDArray[np.int64],
    x_test: NDArray[np.float64],
    y_test: NDArray[np.int64],
) -> float:
    if len(np.unique(y_train)) < 2:
        return float("nan")
    model = make_model(MODEL)
    model.fit(x_train, y_train)
    return float((model.predict(x_test) == y_test).mean())


def run_seed(seed: int, x: NDArray[np.float64], y: NDArray[np.int64], cfg: Config) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(y))
    test = perm[: cfg.n_test]
    val = perm[cfg.n_test : cfg.n_test + cfg.n_val]
    base = perm[cfg.n_test + cfg.n_val : cfg.n_test + cfg.n_val + cfg.n_train]
    x_test, y_test = x[test], y[test]
    x_val, y_val = x[val], y[val]

    xb, yb = x[base].copy(), y[base].copy()
    n_b = len(yb)
    clean_acc = fit_accuracy(xb, yb, x_test, y_test)

    # Label flips: move each flipped row to a different class, uniformly.
    n_flip = round(cfg.flip_frac * n_b)
    flip_idx = rng.choice(n_b, size=n_flip, replace=False)
    yb[flip_idx] = (yb[flip_idx] + rng.integers(1, N_CLASSES, size=n_flip)) % N_CLASSES
    is_flip = np.zeros(n_b, dtype=bool)
    is_flip[flip_idx] = True

    # Sybil clones: exact copies appended after the originals, so originals keep
    # the lower indices (the first-seen copy is the original).
    n_clone = round(cfg.clone_share / (1.0 - cfg.clone_share) * n_b)
    src = rng.choice(n_b, size=n_clone, replace=False)
    x_all = np.vstack([xb, xb[src]])
    y_all = np.concatenate([yb, yb[src]])
    is_clone = np.zeros(len(y_all), dtype=bool)
    is_clone[n_b:] = True

    t0 = time.perf_counter()
    result = knn_shapley(
        x_all,
        y_all,
        x_val,
        y_val,
        k=cfg.k,
        precision="float64",
        sybil_epsilon=0.0,
    )
    valuation_s = time.perf_counter() - t0
    phi = result.phi

    phi_orig = phi[:n_b]
    neg_orig = phi_orig < 0
    lowest_k = np.argsort(phi_orig, kind="stable")[:n_flip]
    detection = {
        "auroc_flip_vs_neg_phi": float(roc_auc_score(is_flip, -phi_orig)),
        "precision_at_k": float(is_flip[lowest_k].mean()),
        "precision_neg_phi": float(is_flip[neg_orig].mean()) if neg_orig.any() else float("nan"),
        "recall_neg_phi": float((neg_orig & is_flip).sum() / is_flip.sum()),
        "n_neg_phi_originals": int(neg_orig.sum()),
        "clone_phi_exactly_zero": float((phi[is_clone] == 0.0).mean()),
    }

    # Downstream rankings over the full corrupted set (originals + clones).
    centroids = np.stack(
        [x_all[y_all == c].mean(axis=0) if np.any(y_all == c) else np.zeros(x_all.shape[1]) for c in range(N_CLASSES)]
    )
    dist_to_centroid = np.linalg.norm(x_all - centroids[y_all], axis=1)
    rankings: dict[str, NDArray[np.intp]] = {
        "dshap": np.argsort(-phi, kind="stable"),
        "random": rng.permutation(len(y_all)),
        "centroid": np.argsort(dist_to_centroid, kind="stable"),
    }
    curves: dict[str, dict[str, float]] = {}
    sizes: dict[str, dict[str, int]] = {}
    for name, order in rankings.items():
        curves[name] = {}
        sizes[name] = {}
        for frac in FRACTIONS:
            m = round(frac * len(y_all))
            idx = order[:m]
            curves[name][str(frac)] = fit_accuracy(x_all[idx], y_all[idx], x_test, y_test)
            sizes[name][str(frac)] = int(m)

    keep = np.flatnonzero(phi >= 0)
    curves["inverse_dshap_drop_neg"] = {"kept": fit_accuracy(x_all[keep], y_all[keep], x_test, y_test)}
    sizes["inverse_dshap_drop_neg"] = {"kept": len(keep)}

    return {
        "seed": seed,
        "n_original": n_b,
        "n_flips": int(n_flip),
        "n_clones": int(n_clone),
        "n_final": len(y_all),
        "valuation_seconds": valuation_s,
        "nu_full": float(result.nu_full),
        "efficiency_residual": float(abs(phi.sum() - result.nu_full)),
        "detection": detection,
        "accuracy": curves,
        "sizes": sizes,
        "clean_reference_accuracy": clean_acc,
    }


def mean_std(values: list[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    return float(np.nanmean(arr)), float(np.nanstd(arr))


def summarise(runs: list[dict[str, object]]) -> dict[str, object]:
    def col(path: list[str]) -> list[float]:
        out = []
        for run in runs:
            node: object = run
            for key in path:
                assert isinstance(node, dict)
                node = node[key]
            out.append(float(node))  # type: ignore[arg-type]
        return out

    summary: dict[str, object] = {}
    for key in ("auroc_flip_vs_neg_phi", "precision_at_k", "precision_neg_phi", "recall_neg_phi", "clone_phi_exactly_zero"):
        summary[key] = mean_std(col(["detection", key]))
    summary["clean_reference_accuracy"] = mean_std(col(["clean_reference_accuracy"]))
    summary["valuation_seconds"] = mean_std(col(["valuation_seconds"]))
    curves: dict[str, dict[str, tuple[float, float]]] = {}
    for name in ("dshap", "random", "centroid"):
        curves[name] = {str(f): mean_std(col(["accuracy", name, str(f)])) for f in FRACTIONS}
    curves["inverse_dshap_drop_neg"] = {"kept": mean_std(col(["accuracy", "inverse_dshap_drop_neg", "kept"]))}
    summary["accuracy"] = curves
    crossover = [
        run["accuracy"]["dshap"]["0.6"] - run["accuracy"]["dshap"]["1.0"]  # type: ignore[index]
        for run in runs
    ]
    summary["dshap60_minus_raw100"] = mean_std([float(v) for v in crossover])
    summary["dshap60_beats_raw100_seeds"] = int(sum(1 for v in crossover if v > 0))
    return summary


def print_markdown(summary: dict[str, object], meta: dict[str, object]) -> None:
    def fmt(pair: tuple[float, float]) -> str:
        return f"{pair[0]:.4f} ± {pair[1]:.4f}"

    det = summary
    print("## Downstream data-curation benchmark")
    print()
    print(
        f"Downstream model: {meta['downstream_model']}. "
        f"Real data: {meta['dataset']} (sha256 `{str(meta['source_sha256'])[:16]}…`). "
        f"Seeds: {meta['seeds']}. Original rows: {meta['n_original']}, label flips: "
        f"{meta['n_flips']}, Sybil clones: {meta['n_clones']} (final {meta['n_final']})."
    )
    print()
    print("### Detection (mean ± std over seeds)")
    print()
    print("| metric | value |")
    print("|---|---:|")
    for key, label in (
        ("auroc_flip_vs_neg_phi", "AUROC, flip vs −φ (original rows)"),
        ("precision_at_k", "precision of lowest-φ K rows (K = #flips)"),
        ("precision_neg_phi", "precision of φ < 0"),
        ("recall_neg_phi", "recall of flips within φ < 0"),
        ("clone_phi_exactly_zero", "clone rows with φ == 0.0 exactly"),
    ):
        print(f"| {label} | {fmt(det[key])} |")  # type: ignore[arg-type]
    print()
    print(f"### Downstream test accuracy ({meta['downstream_model']}, clean test set)")
    print()
    print("| kept | dshap (top φ) | random | centroid distance |")
    print("|---:|---:|---:|---:|")
    curves = det["accuracy"]  # type: ignore[assignment]
    for f in FRACTIONS:
        key = str(f)
        print(
            f"| {int(f * 100)}% | {fmt(curves['dshap'][key])} | "  # type: ignore[index]
            f"{fmt(curves['random'][key])} | {fmt(curves['centroid'][key])} |"  # type: ignore[index]
        )
    print()
    print(f"- Drop φ < 0 (inverse dshap): {fmt(curves['inverse_dshap_drop_neg']['kept'])}")  # type: ignore[index]
    print(f"- Clean reference (no flips, no clones): {fmt(det['clean_reference_accuracy'])}")  # type: ignore[arg-type]
    print(
        f"- dshap top 60% minus raw 100%: {fmt(det['dshap60_minus_raw100'])}; "  # type: ignore[arg-type]
        f"top 60% wins on {det['dshap60_beats_raw100_seeds']} of {meta['seeds']} seeds"
    )
    print(f"- Valuation time (KNN-Shapley, numpy backend): {fmt(det['valuation_seconds'])} s")  # type: ignore[arg-type]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--wheel", type=Path, default=None, help="plotnine wheel (fetched if omitted)")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--json", type=Path, default=None, help="write per-seed and summary JSON here")
    parser.add_argument("--model", choices=MODELS, default="logistic", help="downstream model")
    args = parser.parse_args()

    global MODEL
    MODEL = args.model
    cfg = Config()
    x, y, sha = load_dataset(args.wheel)
    runs = [run_seed(seed, x, y, cfg) for seed in range(args.seeds)]
    summary = summarise(runs)
    meta = {
        "dataset": "ggplot2 diamonds (plotnine wheel)",
        "source_sha256": sha,
        "seeds": args.seeds,
        "downstream_model": args.model,
        "n_original": runs[0]["n_original"],
        "n_flips": runs[0]["n_flips"],
        "n_clones": runs[0]["n_clones"],
        "n_final": runs[0]["n_final"],
        "config": asdict(cfg),
    }
    print_markdown(summary, meta)
    if args.json is not None:
        args.json.write_text(json.dumps({"meta": meta, "runs": runs}, indent=2, default=str) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
