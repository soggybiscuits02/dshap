#!/usr/bin/env bash
# Run the real-data KNN-Shapley benchmark on a head tree and a baseline tree.
#
# Usage: run_real_data_bench.sh <head_tree> <baseline_tree> <out_dir>
#
# The same harness (crates/dshap-core/examples/bench_real.rs) is built and run
# in both trees on identical data. Runs are sequential, head first, to keep
# the comparison on the same machine state.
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

mkdir -p "$OUT/data"
python3 "$HEAD_TREE/scripts/bench/prepare_diamonds.py" --out "$OUT/data"

# The baseline predates the harness, so give it the same example file. The
# example only uses the public `knn_shapley_with_utility` signature, which is
# unchanged between the two trees.
mkdir -p "$BASE_TREE/crates/dshap-core/examples"
cp "$HEAD_TREE/$EXAMPLE" "$BASE_TREE/$EXAMPLE"

run_tree() {
  local label=$1 tree=$2
  (cd "$tree" && cargo run --release -q -p dshap-core --example bench_real -- \
     --train "$OUT/data/train.csv" --queries "$OUT/data/queries.csv" \
     --sizes "$SIZES" --k "$K" --reps "$REPS") > "$OUT/$label.jsonl"
  echo "wrote $OUT/$label.jsonl"
  cat "$OUT/$label.jsonl"
}

run_tree head "$HEAD_TREE"
run_tree base "$BASE_TREE"

python3 "$HEAD_TREE/scripts/bench/summarize.py" \
  "$OUT/head.jsonl" "$OUT/base.jsonl" "$OUT/data/manifest.json" | tee "$OUT/summary.md"
