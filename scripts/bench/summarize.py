#!/usr/bin/env python3
"""Compare head and baseline benchmark runs and print a Markdown summary.

Exits non-zero if any training size produces different `phi` bits in the two
trees, or if the efficiency residual exceeds the tolerance. A speedup is only
reported when the outputs are bit-identical; otherwise the timing is meaningless.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

EFFICIENCY_TOL = 1e-9


def load(path: Path) -> dict[int, dict]:
    rows = {}
    for line in path.read_text().splitlines():
        if line.strip():
            rec = json.loads(line)
            rows[rec["n"]] = rec
    return rows


def main() -> int:
    head_path, base_path, manifest_path = (Path(p) for p in sys.argv[1:4])
    head, base = load(head_path), load(base_path)
    manifest = json.loads(manifest_path.read_text())
    failures: list[str] = []

    print("## Real-data KNN-Shapley benchmark")
    print()
    print(
        f"Data: {manifest['dataset']}, {manifest['source_rows']} rows, "
        f"sha256 `{manifest['source_sha256'][:16]}…`. "
        f"Queries: {manifest['query_rows']} held out. Utility: discrete match over "
        f"{len(manifest['label_classes'])} classes, K=5, exact path (no Sybil dedup)."
    )
    print()
    print("| N | baseline median (s) | head median (s) | speedup (median) | head min (s) | bit-identical `phi` | efficiency residual |")
    print("|---:|---:|---:|---:|---:|:---:|---:|")
    for n in sorted(head):
        h = head[n]
        b = base.get(n)
        if b is None:
            failures.append(f"n={n} missing from baseline run")
            continue
        identical = h["phi_fnv1a"] == b["phi_fnv1a"]
        if not identical:
            failures.append(f"n={n}: phi differs (head {h['phi_fnv1a']} vs base {b['phi_fnv1a']})")
        if h["efficiency_residual"] > EFFICIENCY_TOL:
            failures.append(f"n={n}: efficiency residual {h['efficiency_residual']:.3e}")
        speedup = b["median_s"] / h["median_s"] if identical else float("nan")
        speed_txt = f"{speedup:.2f}×" if identical else "n/a (outputs differ)"
        print(
            f"| {n} | {b['median_s']:.4f} | {h['median_s']:.4f} | {speed_txt} | "
            f"{h['min_s']:.4f} | {'yes' if identical else '**no**'} | {h['efficiency_residual']:.1e} |"
        )
    print()
    print(f"Repetitions per size: {next(iter(head.values()))['reps']} (one warm-up excluded). "
          "Runner timing is shared-hardware noise: treat differences under ~5% as no change.")
    if failures:
        print()
        print("**Failures:**")
        for f in failures:
            print(f"- {f}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
