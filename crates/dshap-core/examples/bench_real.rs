//! Real-data timing harness for the exact KNN-Shapley kernel.
//!
//! Reads header-less numeric CSVs written by `scripts/bench/prepare_diamonds.py`
//! (feature columns, then the label as the last column) and times
//! `knn_shapley_with_utility` on the exact path, with no Sybil dedup. That is
//! the path whose per-query sort the radix change replaces.
//!
//! With `--dump-dir <dir>` the final `phi` vector of every size is also written
//! as little-endian f64 to `<dir>/phi_n<N>.f64`, so two builds can be compared
//! numerically (max absolute difference), not only by checksum.
//!
//! For each training size it prints one JSON line with:
//!   * median and minimum wall time over `--reps` runs (one warm-up run first),
//!   * an FNV-1a checksum over the raw `f64` bits of `phi`, so two builds can be
//!     compared for bit-identical output without shipping the vectors,
//!   * the efficiency residual `|sum(phi) - nu_full|`.
//!
//! Usage:
//!   cargo run --release -p dshap-core --example bench_real -- \
//!       --train train.csv --queries queries.csv --sizes 10000,25000,52940 \
//!       --k 5 --reps 7

use std::env;
use std::fs;
use std::time::Instant;

use dshap_core::{UtilityKernel, knn_shapley_with_utility};

fn arg(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1).cloned())
}

/// Parse a header-less numeric CSV into a row-major flat buffer.
fn load_csv(path: &str) -> (Vec<f64>, usize, usize) {
    let text = fs::read_to_string(path).unwrap_or_else(|e| panic!("reading {path}: {e}"));
    let mut values = Vec::new();
    let mut cols = 0usize;
    let mut rows = 0usize;
    for (lineno, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let fields: Vec<&str> = line.split(',').collect();
        if cols == 0 {
            cols = fields.len();
        }
        assert_eq!(
            fields.len(),
            cols,
            "{path}:{} has {} fields, expected {cols}",
            lineno + 1,
            fields.len()
        );
        for field in fields {
            let v: f64 = field
                .trim()
                .parse()
                .unwrap_or_else(|e| panic!("{path}:{}: {e}", lineno + 1));
            values.push(v);
        }
        rows += 1;
    }
    (values, rows, cols)
}

/// Split a flat `rows x cols` buffer into features (`cols - 1`) and the label.
fn split_labels(values: &[f64], cols: usize) -> (Vec<f64>, Vec<f64>) {
    let dim = cols - 1;
    let rows = values.len() / cols;
    let mut x = Vec::with_capacity(rows * dim);
    let mut y = Vec::with_capacity(rows);
    for row in values.chunks(cols) {
        x.extend_from_slice(&row[..dim]);
        y.push(row[dim]);
    }
    (x, y)
}

/// FNV-1a over the little-endian bit pattern of every value.
fn fnv1a(values: &[f64]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for v in values {
        for b in v.to_bits().to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let train_path = arg(&args, "--train").expect("--train <csv> is required");
    let query_path = arg(&args, "--queries").expect("--queries <csv> is required");
    let sizes: Vec<usize> = arg(&args, "--sizes")
        .unwrap_or_else(|| "10000,25000,52940".to_string())
        .split(',')
        .map(|s| s.trim().parse().expect("--sizes must be comma-separated integers"))
        .collect();
    let k: usize = arg(&args, "--k")
        .unwrap_or_else(|| "5".to_string())
        .parse()
        .expect("--k must be an integer");
    let reps: usize = arg(&args, "--reps")
        .unwrap_or_else(|| "7".to_string())
        .parse()
        .expect("--reps must be an integer");
    assert!(reps >= 1, "--reps must be at least 1");
    let dump_dir = arg(&args, "--dump-dir");
    if let Some(dir) = &dump_dir {
        fs::create_dir_all(dir).unwrap_or_else(|e| panic!("creating {dir}: {e}"));
    }

    let (train_flat, n_all, cols) = load_csv(&train_path);
    let (query_flat, m, query_cols) = load_csv(&query_path);
    assert_eq!(cols, query_cols, "train and query column counts differ");
    assert!(cols >= 2, "need at least one feature column and a label");
    let dim = cols - 1;
    let (train_x_all, train_y_all) = split_labels(&train_flat, cols);
    let (q_x, q_y) = split_labels(&query_flat, cols);

    for &n in &sizes {
        assert!(n <= n_all, "requested n={n} exceeds the training pool ({n_all})");
        let train_x = &train_x_all[..n * dim];
        let train_y = &train_y_all[..n];

        let run = || {
            knn_shapley_with_utility(
                train_x,
                train_y,
                n,
                dim,
                &q_x,
                &q_y,
                m,
                dim,
                k,
                None,
                None,
                0,
                UtilityKernel::DiscreteMatch,
                None,
                None,
                None,
            )
            .expect("knn_shapley_with_utility failed")
        };

        // Warm-up: first call pays page faults and allocator growth.
        let _ = run();

        let mut times = Vec::with_capacity(reps);
        let mut last = None;
        for _ in 0..reps {
            let start = Instant::now();
            let result = run();
            times.push(start.elapsed().as_secs_f64());
            last = Some(result);
        }
        let result = last.expect("reps >= 1");

        times.sort_by(|a, b| a.partial_cmp(b).expect("timings are finite"));
        let median = times[times.len() / 2];
        let min = times[0];
        if let Some(dir) = &dump_dir {
            let bytes: Vec<u8> = result.phi.iter().flat_map(|v| v.to_le_bytes()).collect();
            let path = format!("{dir}/phi_n{n}.f64");
            fs::write(&path, bytes).unwrap_or_else(|e| panic!("writing {path}: {e}"));
        }
        let efficiency_sum: f64 = result.phi.iter().sum();
        let residual = (efficiency_sum - result.nu_full).abs();

        println!(
            "{{\"n\":{n},\"m\":{m},\"dim\":{dim},\"k\":{k},\"reps\":{reps},\
             \"median_s\":{median:.6},\"min_s\":{min:.6},\
             \"phi_fnv1a\":\"{:016x}\",\"efficiency_residual\":{residual:e},\
             \"nu_full\":{:.12}}}",
            fnv1a(&result.phi),
            result.nu_full,
        );
    }
}
