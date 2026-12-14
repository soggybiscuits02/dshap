//! PyO3 bindings for dshap-core.
//!
//! Exposes the Rust engine to Python so ML engineers can `pip install dshap`
//! and drop Merkle verification + KNN-Shapley into PyTorch DataLoaders and
//! HuggingFace pipelines with two lines of code.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyList, PyTuple};

use dshap_core::{DshapCoreError, MerkleTree, Rfc6962Sha256Root, UtilityKernel, hash, ingest, knn, merkle, provenance};
use numpy::{PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};

/// Helper: convert any DshapCoreError into a PyValueError.
fn core_err_to_py(err: DshapCoreError) -> PyErr {
    PyValueError::new_err(err.to_string())
}

/// Borrow a NumPy array as a flat `&[T]` without copying, rejecting layouts the
/// Rust kernel cannot index directly (non C-contiguous / Fortran-ordered).
fn checked_slice<'a, T, D>(
    arr: &'a numpy::PyReadonlyArray<'_, T, D>,
    name: &str,
) -> PyResult<&'a [T]>
where
    T: numpy::Element,
    D: numpy::ndarray::Dimension,
{
    if !arr.is_c_contiguous() {
        return Err(PyValueError::new_err(format!(
            "{name} must be C-contiguous (row-major); got a strided or Fortran-ordered array. \
             Call numpy.ascontiguousarray({name}) first."
        )));
    }
    // Safe because we just proved C-contiguity above and `as_slice` is the
    // borrow-checked alternative to the unsafe raw-slice accessor.
    arr.as_slice()
        .map_err(|_| PyValueError::new_err(format!("{name} is not C-contiguous")))
}

/// Zero-copy borrow of a NumPy `f64` array that tolerates both shapes users
/// actually pass: 1-D flat (`x.ravel()`) and 2-D `(N, D)`.
///
/// Holds an owned (refcounted) borrow of the array object itself, so it can be
/// stored in a local and outlive the `allow_threads` call that uses its slice.
enum F64Data<'py> {
    Flat(PyReadonlyArray1<'py, f64>),
    Matrix(PyReadonlyArray2<'py, f64>),
}

impl<'py> F64Data<'py> {
    fn extract(obj: &Bound<'py, PyAny>, name: &str) -> PyResult<Self> {
        if let Ok(two) = obj.extract::<PyReadonlyArray2<'py, f64>>() {
            return Ok(Self::Matrix(two));
        }
        if let Ok(one) = obj.extract::<PyReadonlyArray1<'py, f64>>() {
            return Ok(Self::Flat(one));
        }
        Err(PyValueError::new_err(format!(
            "{name} must be a float64 NumPy array, either 1-D flat or 2-D (N, D). \
             Build one with numpy.ascontiguousarray({name}, dtype=numpy.float64)."
        )))
    }

    fn slice(&self, name: &str) -> PyResult<&[f64]> {
        match self {
            Self::Flat(arr) => checked_slice(arr, name),
            Self::Matrix(arr) => checked_slice(arr, name),
        }
    }
}

/// Zero-copy borrow of an `int64` label array, with a pointed error message
/// instead of pyo3's generic "argument extraction failed".
fn extract_i64_labels<'py>(
    obj: &Bound<'py, PyAny>,
    name: &str,
) -> PyResult<PyReadonlyArray1<'py, i64>> {
    obj.extract::<PyReadonlyArray1<'py, i64>>().map_err(|_| {
        PyValueError::new_err(format!(
            "{name} must be an int64 NumPy array of shape (n,) — got a different dtype or \
             rank. Cast it with numpy.asarray({name}, dtype=numpy.int64)."
        ))
    })
}

/// Python-facing Merkle proof step.
#[pyclass]
#[derive(Clone)]
struct PyMerkleProofStep {
    side: String,
    hash: String,
}

#[pymethods]
impl PyMerkleProofStep {
    #[getter]
    fn side(&self) -> String {
        self.side.clone()
    }
    #[getter]
    fn hash(&self) -> String {
        self.hash.clone()
    }
    fn __repr__(&self) -> String {
        format!("MerkleProofStep(side={}, hash={})", self.side, self.hash)
    }
}

/// Python-facing Merkle proof.
#[pyclass]
#[derive(Clone)]
struct PyMerkleProof {
    row_sha256: String,
    steps: Vec<PyMerkleProofStep>,
    root: String,
}

#[pymethods]
impl PyMerkleProof {
    #[getter]
    fn row_sha256(&self) -> String {
        self.row_sha256.clone()
    }
    #[getter]
    fn steps(&self, py: Python) -> PyResult<PyObject> {
        let list = PyList::empty(py);
        for step in &self.steps {
            list.append(PyMerkleProofStep {
                side: step.side.clone(),
                hash: step.hash.clone(),
            })?;
        }
        Ok(list.into())
    }
    #[getter]
    fn root(&self) -> String {
        self.root.clone()
    }
    fn __repr__(&self) -> String {
        format!(
            "MerkleProof(row_sha256={}, steps={}, root={})",
            self.row_sha256,
            self.steps.len(),
            self.root
        )
    }
}

/// Python-facing KNN-Shapley result.
#[pyclass]
#[derive(Clone)]
struct PyKNNShapleyResult {
    phi: Vec<f64>,
    n: usize,
    n_queries: usize,
    k: usize,
    query_batch_size: usize,
    estimated_peak_bytes: usize,
    branch: String,
    nu_full: f64,
    kernel: String,
}

#[pymethods]
impl PyKNNShapleyResult {
    #[getter]
    fn phi(&self, py: Python) -> PyResult<PyObject> {
        let list = PyList::empty(py);
        for v in &self.phi {
            list.append(*v)?;
        }
        Ok(list.into())
    }
    #[getter]
    fn n(&self) -> usize {
        self.n
    }
    #[getter]
    fn n_queries(&self) -> usize {
        self.n_queries
    }
    #[getter]
    fn k(&self) -> usize {
        self.k
    }
    #[getter]
    fn query_batch_size(&self) -> usize {
        self.query_batch_size
    }
    #[getter]
    fn estimated_peak_bytes(&self) -> usize {
        self.estimated_peak_bytes
    }
    #[getter]
    fn branch(&self) -> String {
        self.branch.clone()
    }
    #[getter]
    fn nu_full(&self) -> f64 {
        self.nu_full
    }
    #[getter]
    fn kernel(&self) -> String {
        self.kernel.clone()
    }
    fn __repr__(&self) -> String {
        format!(
            "KNNShapleyResult(n={}, n_queries={}, k={}, branch={}, nu_full={})",
            self.n, self.n_queries, self.k, self.branch, self.nu_full
        )
    }
}

/// Compute the RFC 6962 Merkle root over row SHA-256 hex digests.
#[pyfunction]
fn compute_merkle_root(row_hashes: Bound<'_, PyList>) -> PyResult<String> {
    let hashes: Vec<String> = row_hashes
        .iter()
        .map(|item| {
            item.extract::<String>()
                .map_err(|e| PyValueError::new_err(format!("row hash must be a string: {e}")))
        })
        .collect::<PyResult<Vec<_>>>()?;
    let root: Rfc6962Sha256Root = merkle::merkle_root(&hashes).map_err(core_err_to_py)?;
    Ok(root.to_hex())
}

/// Generate a Merkle inclusion proof for the row at `index`.
#[pyfunction]
fn generate_merkle_proof(row_hashes: Bound<'_, PyList>, index: usize) -> PyResult<PyMerkleProof> {
    let hashes: Vec<String> = row_hashes
        .iter()
        .map(|item| {
            item.extract::<String>()
                .map_err(|e| PyValueError::new_err(format!("row hash must be a string: {e}")))
        })
        .collect::<PyResult<Vec<_>>>()?;
    let proof = merkle::merkle_proof(&hashes, index).map_err(core_err_to_py)?;
    Ok(PyMerkleProof {
        row_sha256: proof.row_sha256,
        steps: proof
            .steps
            .into_iter()
            .map(|s| PyMerkleProofStep {
                side: s.side,
                hash: s.hash,
            })
            .collect(),
        root: proof.root,
    })
}

/// Verify a Merkle inclusion proof against a root.
#[pyfunction]
fn verify_merkle_proof(row_sha256: &str, proof: &PyMerkleProof, root: &str) -> PyResult<bool> {
    let core_proof = merkle::MerkleProof {
        row_sha256: proof.row_sha256.clone(),
        steps: proof
            .steps
            .iter()
            .map(|s| merkle::MerkleProofStep {
                side: s.side.clone(),
                hash: s.hash.clone(),
            })
            .collect(),
        root: proof.root.clone(),
    };
    let root = Rfc6962Sha256Root::from_hex(root).map_err(core_err_to_py)?;
    merkle::verify_inclusion(row_sha256, &core_proof, &root).map_err(core_err_to_py)
}

/// Build a MerkleTree from pairs of (row_id, row_sha256) and return root.
#[pyfunction]
fn build_merkle_tree(pairs: Bound<'_, PyList>) -> PyResult<(String, Vec<String>)> {
    let mut vec: Vec<(String, String)> = Vec::new();
    for item in pairs.iter() {
        let tuple = item.downcast::<PyTuple>()?;
        let row_id: String = tuple.get_item(0)?.extract()?;
        let row_hash: String = tuple.get_item(1)?.extract()?;
        vec.push((row_id, row_hash));
    }
    let tree = MerkleTree::build(vec).map_err(core_err_to_py)?;
    let ids: Vec<String> = tree.row_ids.clone();
    Ok((tree.root.to_hex(), ids))
}

/// Hash every line of a file using BLAKE3. Returns list of (index, hex_hash).
#[pyfunction]
fn hash_file_lines(path: &str) -> PyResult<Vec<(usize, String)>> {
    let std_path = std::path::Path::new(path);
    let hashes = ingest::hash_file_lines(std_path).map_err(core_err_to_py)?;
    Ok(hashes
        .into_iter()
        .map(|(i, h)| (i, hex::encode(h)))
        .collect())
}

/// Stream lines from a file. Returns list of line strings.
#[pyfunction]
fn stream_file_lines(path: &str) -> PyResult<Vec<String>> {
    let std_path = std::path::Path::new(path);
    let chunks = ingest::stream_lines(std_path).map_err(core_err_to_py)?;
    Ok(chunks
        .into_iter()
        .map(|c| String::from_utf8_lossy(&c.bytes).to_string())
        .collect())
}

/// Compute SHA-256 of raw bytes, return hex.
#[pyfunction]
fn sha256_hex(data: &[u8]) -> String {
    hash::sha256_hex(data)
}

/// Compute BLAKE3 of raw bytes, return hex.
#[pyfunction]
fn blake3_hex(data: &[u8]) -> String {
    hash::blake3_hex(data)
}

fn build_py_result(result: knn::KNNShapleyResult) -> PyKNNShapleyResult {
    PyKNNShapleyResult {
        phi: result.phi,
        n: result.n,
        n_queries: result.n_queries,
        k: result.k,
        query_batch_size: result.query_batch_size,
        estimated_peak_bytes: result.estimated_peak_bytes,
        branch: result.branch,
        nu_full: result.nu_full,
        kernel: result.kernel,
    }
}

/// Compute exact KNN-Shapley values.
///
/// `sybil_epsilon` (optional) discounts the payout of near-duplicate
/// neighbours within euclidean distance `eps` (Sybil-cluster resistance).
///
/// Borrows the NumPy buffers directly through the NumPy C-API (no copy, no
/// per-element Python objects) and releases the GIL for the heavy Rust phase.
/// Both 1-D flat and 2-D `(N, D)` inputs are accepted; C-contiguity is required.
#[pyfunction]
#[pyo3(signature = (train, train_labels, n, dim, queries, query_labels, m, query_dim, k, query_batch_size=None, max_queries=None, seed=0, sybil_epsilon=None, frontier_l=None, score_clamp=None, query_weights=None))]
fn knn_shapley_py<'py>(
    py: Python<'py>,
    train: &Bound<'py, PyAny>,
    train_labels: &Bound<'py, PyAny>,
    n: usize,
    dim: usize,
    queries: &Bound<'py, PyAny>,
    query_labels: &Bound<'py, PyAny>,
    m: usize,
    query_dim: usize,
    k: usize,
    query_batch_size: Option<usize>,
    max_queries: Option<usize>,
    seed: u64,
    sybil_epsilon: Option<f64>,
    frontier_l: Option<usize>,
    score_clamp: Option<f64>,
    query_weights: Option<Vec<f64>>,
) -> PyResult<PyKNNShapleyResult> {
    // Zero-copy: borrow &[f64] straight out of the NumPy buffers. These slices
    // are Send + Sync, so they can safely cross `allow_threads`.
    let train_arr = F64Data::extract(train, "train")?;
    let train_slice: &[f64] = train_arr.slice("train")?;
    let queries_arr = F64Data::extract(queries, "queries")?;
    let queries_slice: &[f64] = queries_arr.slice("queries")?;
    // Labels are small (O(N)): one cheap cast to f64 beats indexing pointer math
    // on the hot path.
    let train_labels_arr = extract_i64_labels(train_labels, "train_labels")?;
    let query_labels_arr = extract_i64_labels(query_labels, "query_labels")?;
    let train_labels_vec: Vec<f64> = checked_slice(&train_labels_arr, "train_labels")?
        .iter()
        .map(|&v| v as f64)
        .collect();
    let query_labels_vec: Vec<f64> = checked_slice(&query_labels_arr, "query_labels")?
        .iter()
        .map(|&v| v as f64)
        .collect();

    // Validate dimensions
    if train_slice.len() != n * dim {
        return Err(PyValueError::new_err(format!(
            "train has {} elements but expected {} ({}x{})",
            train_slice.len(),
            n * dim,
            n,
            dim
        )));
    }
    if queries_slice.len() != m * query_dim {
        return Err(PyValueError::new_err(format!(
            "queries has {} elements but expected {} ({}x{})",
            queries_slice.len(),
            m * query_dim,
            m,
            query_dim
        )));
    }
    if train_labels_vec.len() != n {
        return Err(PyValueError::new_err(format!(
            "train_labels has {} elements but expected {}",
            train_labels_vec.len(),
            n
        )));
    }
    if query_labels_vec.len() != m {
        return Err(PyValueError::new_err(format!(
            "query_labels has {} elements but expected {}",
            query_labels_vec.len(),
            m
        )));
    }

    let weights_ref = query_weights.as_deref();
    let result = py.allow_threads(|| {
        knn::knn_shapley_weighted(
            train_slice,
            &train_labels_vec,
            n,
            dim,
            queries_slice,
            &query_labels_vec,
            m,
            query_dim,
            k,
            query_batch_size,
            max_queries,
            seed,
            UtilityKernel::DiscreteMatch,
            sybil_epsilon,
            frontier_l,
            score_clamp,
            weights_ref,
        )
    })
    .map_err(core_err_to_py)?;
    Ok(build_py_result(result))
}


/// Compute exact KNN-Shapley values with continuous (float) targets and a
/// selectable utility kernel.
///
/// `kernel` selects the utility kernel:
///   * `"discrete"` (default) — 1 if the target matches, else 0 (classification)
///   * `"l1:<scale>"` — max(0, 1 - |y_i - y_val| / scale) for regression targets
///   * `"rbf:<gamma>"` — exp(-gamma * (y_i - y_val)^2)
///   * `"direct"` — `train_targets` ARE the per-row utilities u(z_i, z_val)
///     (e.g. RLHF rewards, validation-loss deltas, TRAK scores)
///
/// `sybil_epsilon` (optional) discounts near-duplicate neighbours within
/// euclidean distance `eps`.
/// `score_clamp` (optional) rejects results where any single row's Shapley
/// value exceeds ``score_clamp * median(phi)`` — a row contributing more than
/// 3x the median is almost always poisoned data or label leakage.
///
/// Uses zero-copy PEP 3118 buffer protocol when NumPy arrays are passed
/// (zero bytes copied, zero PyFloat objects boxed), and releases the GIL
/// during the heavy Rust computation.
#[pyfunction]
#[pyo3(signature = (train, train_targets, n, dim, queries, query_targets, m, query_dim, k, query_batch_size=None, max_queries=None, seed=0, kernel=None, sybil_epsilon=None, frontier_l=None, score_clamp=None))]
#[allow(clippy::too_many_arguments)]
fn knn_shapley_utility_py<'py>(
    py: Python<'py>,
    train: &Bound<'py, PyAny>,
    train_targets: &Bound<'py, PyAny>,
    n: usize,
    dim: usize,
    queries: &Bound<'py, PyAny>,
    query_targets: &Bound<'py, PyAny>,
    m: usize,
    query_dim: usize,
    k: usize,
    query_batch_size: Option<usize>,
    max_queries: Option<usize>,
    seed: u64,
    kernel: Option<String>,
    sybil_epsilon: Option<f64>,
    frontier_l: Option<usize>,
    score_clamp: Option<f64>,
) -> PyResult<PyKNNShapleyResult> {
    let kernel = match kernel.as_deref() {
        None => UtilityKernel::DiscreteMatch,
        Some(spec) => UtilityKernel::from_spec(spec).map_err(core_err_to_py)?,
    };
    let train_arr = F64Data::extract(train, "train")?;
    let train_slice: &[f64] = train_arr.slice("train")?;
    let queries_arr = F64Data::extract(queries, "queries")?;
    let queries_slice: &[f64] = queries_arr.slice("queries")?;
    let train_targets_arr = F64Data::extract(train_targets, "train_targets")?;
    let train_targets_slice: &[f64] = train_targets_arr.slice("train_targets")?;
    let query_targets_arr = F64Data::extract(query_targets, "query_targets")?;
    let query_targets_slice: &[f64] = query_targets_arr.slice("query_targets")?;

    let train_dims = train_slice.len();
    if train_dims != n * dim {
        return Err(PyValueError::new_err(format!(
            "train has {train_dims} elements but expected {} ({n}x{dim})",
            n * dim
        )));
    }
    if queries_slice.len() != m * query_dim {
        return Err(PyValueError::new_err(format!(
            "queries has {} elements but expected {} ({m}x{query_dim})",
            queries_slice.len(),
            m * query_dim
        )));
    }
    if train_targets_slice.len() != n {
        return Err(PyValueError::new_err(format!(
            "train_targets has {} elements but expected {n}",
            train_targets_slice.len()
        )));
    }
    if query_targets_slice.len() != m {
        return Err(PyValueError::new_err(format!(
            "query_targets has {} elements but expected {m}",
            query_targets_slice.len()
        )));
    }

    let result = py.allow_threads(|| {
        knn::knn_shapley_with_utility(
            train_slice,
            train_targets_slice,
            n,
            dim,
            queries_slice,
            query_targets_slice,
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
        )
    })
    .map_err(core_err_to_py)?;
    Ok(build_py_result(result))
}

/// Return `min(K, i) / i / K` for `i = 1 .. n-1`.
#[pyfunction]
fn knn_ratio_vector_py(n: usize, k: usize) -> PyResult<Vec<f64>> {
    knn::knn_ratio_vector(n, k).map_err(core_err_to_py)
}

/// Stream a file with checkpointed Merkle roots.
/// Returns (final_root_hex, total_record_count).
#[pyfunction]
fn streaming_ingest(
    path: &str,
    records_per_chunk: usize,
    solidity_compatible: bool,
) -> PyResult<(String, u64)> {
    let std_path = std::path::Path::new(path);
    let ck_path_str = format!("{path}.ckpt");
    let ck_path = std::path::Path::new(&ck_path_str);
    let config = provenance::IngestConfig {
        records_per_chunk,
        solidity_compatible,
        ..Default::default()
    };
    let mut ingestor =
        provenance::StreamIngestor::new(std_path, ck_path, config).map_err(core_err_to_py)?;
    let (root, count) = ingestor.ingest_all(std_path).map_err(core_err_to_py)?;
    Ok((root, count))
}

/// Stream a file in byte-bounded windows (O(1) memory, no OOM on gigabyte files).
/// Returns total record count. Calls callback per window via the Python side.
#[pyfunction]
fn streaming_ingest_windowed(
    path: &str,
    window_mb: usize,
    solidity_compatible: bool,
) -> PyResult<u64> {
    let std_path = std::path::Path::new(path);
    let window_bytes = window_mb * 1024 * 1024;
    let use_keccak = solidity_compatible;

    let mut total = 0u64;
    if use_keccak {
        let result =
            provenance::stream_file_byte_bounded(std_path, Some(window_bytes), |_idx, _hashes| {
                total += _hashes.len() as u64;
                Ok(())
            });
        result.map_err(core_err_to_py)?;
    } else {
        let result = provenance::stream_file_byte_bounded_sha256(
            std_path,
            Some(window_bytes),
            |_idx, _hashes| {
                total += _hashes.len() as u64;
                Ok(())
            },
        );
        result.map_err(core_err_to_py)?;
    }
    Ok(total)
}

/// Stream a file end-to-end into an RFC 6962 Merkle root in O(log N) memory.
///
/// Returns `(root_hex, record_count)`. The root is bit-compatible with
/// `dshap.manifest.merkle_root` over the same line hashes.
#[pyfunction]
#[pyo3(signature = (path, window_mb=None))]
fn stream_merkle_root_py(path: &str, window_mb: Option<usize>) -> PyResult<(String, usize)> {
    let std_path = std::path::Path::new(path);
    let window_bytes = window_mb.map(|mb| mb * 1024 * 1024);
    let (root, count) = provenance::stream_merkle_root(std_path, window_bytes).map_err(core_err_to_py)?;
    Ok((root.to_hex(), count))
}

/// Build an escrow plan from values.json and manifest.json.
/// Returns a JSON string with the escrow plan.
#[pyfunction]
fn build_escrow_plan_py(
    values_path: &str,
    manifest_path: &str,
    dataset_id: &str,
    token: &str,
    total_pool: u128,
    registry: &str,
    expiry_timestamp: u128,
    grace_period: u128,
    depositor: &str,
) -> PyResult<String> {
    let vpath = std::path::Path::new(values_path);
    let mpath = std::path::Path::new(manifest_path);
    let plan = provenance::build_escrow_plan(
        vpath,
        mpath,
        dataset_id,
        token,
        total_pool,
        registry,
        expiry_timestamp,
        grace_period,
        depositor,
    )
    .map_err(core_err_to_py)?;
    serde_json::to_string(&plan).map_err(|e| core_err_to_py(DshapCoreError::Serialization(e)))
}

/// Python module definition.
#[pymodule]
fn dshap_python(_py: Python, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyMerkleProofStep>()?;
    m.add_class::<PyMerkleProof>()?;
    m.add_class::<PyKNNShapleyResult>()?;
    m.add_function(pyo3::wrap_pyfunction!(compute_merkle_root, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(generate_merkle_proof, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(verify_merkle_proof, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(build_merkle_tree, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(hash_file_lines, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(stream_file_lines, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(sha256_hex, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(blake3_hex, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(knn_shapley_py, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(knn_shapley_utility_py, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(knn_ratio_vector_py, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(streaming_ingest, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(streaming_ingest_windowed, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(stream_merkle_root_py, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(build_escrow_plan_py, m)?)?;
    Ok(())
}
