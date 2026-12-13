#!/usr/bin/env python3
"""Prepare the real-data benchmark inputs from the ggplot2 `diamonds` dataset.

Source: `plotnine/data/diamonds.csv` inside the pinned plotnine wheel. That file
is the ggplot2 `diamonds` table (53,940 real diamond listings). Rows are never
generated or altered; the only transformations are:

* categorical grades (cut, color, clarity) mapped to ordinal integers,
* the six numeric measurements and the two grade codes standardised with
  unsupervised mean/std over the full table,
* a seeded shuffle, then a split into a training pool and a held-out query set.

The label is the cut grade (5 ordered classes), used with the discrete-match
utility. `price` is excluded from the features.

Outputs in `--out`:
  train.csv      header-less numeric rows: features..., label
  queries.csv    same layout, held-out queries
  manifest.json  source hash, split sizes, encodings

Pass `--wheel` to reuse an already-downloaded plotnine wheel; otherwise the
pinned version is fetched with `pip download`.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import random
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

PLOTNINE_SPEC = "plotnine==0.15.9"
SOURCE_MEMBER = "plotnine/data/diamonds.csv"
SPLIT_SEED = 20261211
N_QUERIES = 1000
NUMERIC = ["carat", "depth", "table", "x", "y", "z"]
CUT_ORDER = ["Fair", "Good", "Very Good", "Premium", "Ideal"]
COLOR_ORDER = ["J", "I", "H", "G", "F", "E", "D"]  # worst -> best
CLARITY_ORDER = ["I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"]


def fetch_wheel(workdir: Path) -> Path:
    # Fixed argv (no shell, pinned spec): nothing here is attacker-controlled.
    subprocess.run(  # noqa: S603
        [sys.executable, "-m", "pip", "download", "--no-deps", "-q", PLOTNINE_SPEC, "-d", str(workdir)],
        check=True,
    )
    wheels = sorted(workdir.glob("plotnine-*.whl"))
    if len(wheels) != 1:
        raise SystemExit(f"expected one plotnine wheel in {workdir}, found {len(wheels)}")
    return wheels[0]


def load_source(wheel: Path) -> tuple[bytes, list[dict[str, str]]]:
    with zipfile.ZipFile(wheel) as zf:
        raw = zf.read(SOURCE_MEMBER)
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8"))))
    return raw, rows


def encode(rows: list[dict[str, str]]) -> list[list[float]]:
    features = []
    for r in rows:
        features.append(
            [float(r[c]) for c in NUMERIC]
            + [float(COLOR_ORDER.index(r["color"])), float(CLARITY_ORDER.index(r["clarity"]))]
            + [float(CUT_ORDER.index(r["cut"]))]  # label, appended last
        )
    return features


def standardise(matrix: list[list[float]], cols: int) -> None:
    n = len(matrix)
    for c in range(cols):
        mean = sum(row[c] for row in matrix) / n
        var = sum((row[c] - mean) ** 2 for row in matrix) / n
        std = var**0.5 or 1.0
        for row in matrix:
            row[c] = (row[c] - mean) / std


def write_csv(path: Path, rows: list[list[float]]) -> None:
    with path.open("w", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        for row in rows:
            writer.writerow([repr(v) for v in row])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--wheel", type=Path, default=None)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    if args.wheel is None:
        with tempfile.TemporaryDirectory() as tmp:
            wheel = fetch_wheel(Path(tmp))
            raw, rows = load_source(wheel)
            wheel_name = wheel.name
    else:
        raw, rows = load_source(args.wheel)
        wheel_name = args.wheel.name

    matrix = encode(rows)
    n_cols = len(matrix[0])
    standardise(matrix, n_cols - 1)  # standardise features, not the label

    # Reproducible split for a benchmark, not a security control.
    random.Random(SPLIT_SEED).shuffle(matrix)  # noqa: S311
    queries = matrix[-N_QUERIES:]
    train = matrix[:-N_QUERIES]

    write_csv(args.out / "train.csv", train)
    write_csv(args.out / "queries.csv", queries)

    manifest = {
        "dataset": "ggplot2 diamonds (via plotnine data bundle)",
        "source_wheel": wheel_name,
        "source_member": SOURCE_MEMBER,
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "source_rows": len(rows),
        "train_pool_rows": len(train),
        "query_rows": len(queries),
        "split_seed": SPLIT_SEED,
        "features": [*NUMERIC, "color_ordinal", "clarity_ordinal"],
        "label": "cut_ordinal",
        "label_classes": CUT_ORDER,
        "standardisation": "unsupervised mean/std over the full table, features only",
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: manifest[k] for k in ("source_sha256", "source_rows", "train_pool_rows", "query_rows")}))


if __name__ == "__main__":
    main()
