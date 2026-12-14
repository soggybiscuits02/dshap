#!/usr/bin/env bash
# Run the real-data KNN-Shapley benchmark on a head tree and a baseline tree.
#
# Usage: run_real_data_bench.sh <head_tree> <baseline_tree> <out_dir>
#
# The same harness (crates/dshap-core/examples/bench_real.rs) is built once per
# tree and run on identical data. Runs are interleaved (head, base, head, base)
# so slow drift on the runner affects both trees alike. Each tree is run twice,
# so run-to-run variation is measured rather than assumed.
#
# Environment overrides: SIZES (comma list), REPS, K.
set -euo pipefail

HEAD_TREE=$(cd "$1" && pwd)
BASE_TREE=$(cd "$2" && pwd)
OUT=$3
SIZES=${SIZES:-10000,25000,52940}
REPS=${REPS:-7}
K=${K:-5}
EXAMPLE=crates/dshap-core/examples/bench_real.rs
BIN=target/release/examples/bench_real

mkdir -p "$OUT/data"
python3 "$HEAD_TREE/scripts/bench/prepare_diamonds.py" --out "$OUT/data"

# The baseline predates the harness, so give it the same example file. The
# example only uses the public `knn_shapley_with_utility` signature, which is
# unchanged between the two trees.
mkdir -p "$BASE_TREE/crates/dshap-core/examples"
cp "$HEAD_TREE/$EXAMPLE" "$BASE_TREE/$EXAMPLE"

for tree in "$HEAD_TREE" "$BASE_TREE"; do
  (cd "$tree" && cargo build --release -q -p dshap-core --example bench_real)
done

run_once() {
  local tree_label=$1 tree=$2 run=$3
  local label="${tree_label}_r${run}"
  "$tree/$BIN" \
    --train "$OUT/data/train.csv" --queries "$OUT/data/queries.csv" \
    --sizes "$SIZES" --k "$K" --reps "$REPS" \
    --dump-dir "$OUT/phi/$label" > "$OUT/$label.jsonl"
  echo "== $label"
  cat "$OUT/$label.jsonl"
}

for run in 1 2; do
  run_once head "$HEAD_TREE" "$run"
  run_once base "$BASE_TREE" "$run"
done

python3 "$HEAD_TREE/scripts/bench/summarize.py" "$OUT" "$OUT/data/manifest.json" | tee "$OUT/summary.md"
