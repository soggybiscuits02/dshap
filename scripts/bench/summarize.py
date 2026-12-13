#!/usr/bin/env python3
"""Summarise the real-data benchmark: timings, run-to-run noise, numerical diff.

Reads from the run directory written by run_real_data_bench.sh:
  head_r1.jsonl, head_r2.jsonl, base_r1.jsonl, base_r2.jsonl
  phi/<label>/phi_n<N>.f64   (little-endian f64 payouts, one per size)

Failure (non-zero exit) only for conditions that indicate a real problem:
  * efficiency residual above EFFICIENCY_TOL in any run, or
  * head and baseline payouts differing by more than PHI_ABS_TOL.

Bit-level differences between repeated runs of the same tree are reported but
do not fail the job: they measure reduction-order noise, not correctness.
"""

from __future__ import annotations

import json
import sys
from array import array
from pathlib import Path

EFFICIENCY_TOL = 1e-9
PHI_ABS_TOL = 1e-12


def load_jsonl(path: Path) -> dict[int, dict]:
    rows = {}
    for line in path.read_text().splitlines():
        if line.strip():
            rec = json.loads(line)
            rows[rec["n"]] = rec
    return rows


def load_phi(run_dir: Path, label: str, n: int) -> array[float]:
    data: array[float] = array("d")
    data.frombytes((run_dir / "phi" / label / f"phi_n{n}.f64").read_bytes())
    if sys.byteorder == "big":
        data.byteswap()
    return data


def max_abs_diff(a: array[float], b: array[float]) -> float:
    return max((abs(x - y) for x, y in zip(a, b, strict=True)), default=0.0)


def main() -> int:
    run_dir = Path(sys.argv[1])
    manifest = json.loads(Path(sys.argv[2]).read_text())
    runs = {lbl: load_jsonl(run_dir / f"{lbl}.jsonl") for lbl in ("head_r1", "head_r2", "base_r1", "base_r2")}
    sizes = sorted(runs["head_r1"])
    failures: list[str] = []

    print("## Real-data KNN-Shapley benchmark")
    print()
    print(
        f"Data: {manifest['dataset']}, {manifest['source_rows']} rows, "
        f"sha256 `{manifest['source_sha256'][:16]}…`. Queries: {manifest['query_rows']} held out. "
        f"Utility: discrete match over {len(manifest['label_classes'])} classes, K=5, exact path "
        "(no Sybil dedup)."
    )
    print()
    print(
        "| N | baseline median (s), run 1 / 2 | head median (s), run 1 / 2 | speedup (mean of medians) "
        "| head run-to-run identical | baseline run-to-run identical | head vs baseline: max abs Δφ | efficiency residual (max) |"
    )
    print("|---:|:---:|:---:|---:|:---:|:---:|---:|---:|")

    for n in sizes:
        rec = {lbl: runs[lbl][n] for lbl in runs}
        phi = {lbl: load_phi(run_dir, lbl, n) for lbl in runs}

        base_med = [rec["base_r1"]["median_s"], rec["base_r2"]["median_s"]]
        head_med = [rec["head_r1"]["median_s"], rec["head_r2"]["median_s"]]
        speedup = (sum(base_med) / 2) / (sum(head_med) / 2)

        head_repro = phi["head_r1"].tobytes() == phi["head_r2"].tobytes()
        base_repro = phi["base_r1"].tobytes() == phi["base_r2"].tobytes()
        cross = max_abs_diff(phi["head_r1"], phi["base_r1"])

        residual = max(rec[lbl]["efficiency_residual"] for lbl in runs)
        if residual > EFFICIENCY_TOL:
            failures.append(f"n={n}: efficiency residual {residual:.3e} > {EFFICIENCY_TOL:g}")
        if cross > PHI_ABS_TOL:
            failures.append(f"n={n}: head and baseline payouts differ by {cross:.3e} > {PHI_ABS_TOL:g}")

        print(
            f"| {n} | {base_med[0]:.4f} / {base_med[1]:.4f} | {head_med[0]:.4f} / {head_med[1]:.4f} "
            f"| {speedup:.2f}× | {'yes' if head_repro else 'no'} | {'yes' if base_repro else 'no'} "
            f"| {cross:.1e} | {residual:.1e} |"
        )

    print()
    print(
        f"Repetitions per timing: {rec['head_r1']['reps']} (one warm-up excluded), two interleaved "
        "runs per tree. Shared-runner noise is typically several percent: treat speedups within "
        "that band as no change."
    )
    if failures:
        print()
        print("**Failures:**")
        for f in failures:
            print(f"- {f}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
