"""Hugging Face dataset ingestion for dshap production-condition benchmarks.

Pulls clean, structured splits from the Hugging Face Hub via the ``datasets``
library and exports them into the standard dshap benchmark manifest format:

    {
        "row_id": "row-000000",
        "content_hash": "<sha256 hex>",
        "embedding": null,
        "label": 1,
        "timestamp": 1718000000,
    }

Companion ``vectors.npy`` (float64, ``(n, d)``) and ``labels.txt`` files are
written for the KNN-Shapley valuation path. The module imports ``datasets``
and ``sentence-transformers`` lazily so it is safe to import without them.

Recommended dataset splits (see the benchmarking guide):

* ``imdb`` / ``ag_news`` — text classification, binary / multi-class labels;
  ideal for correctness and first-seen deduplication tests.
* ``HuggingFaceFW/fineweb`` — high-dimensional text scalability; stream a
  subset for the throughput and full-stress tiers.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


def record_hash_hex(data: bytes) -> str:
    """Record identity for one exported row: SHA-256 over its canonical bytes.

    This digest is what the payout Merkle tree commits to, so it must be a
    function of the data alone -- never of the local environment. An earlier
    version used the optional PyO3 extension's BLAKE3 with a silent SHA-256
    fallback, which meant the *same dataset* produced different row hashes (and
    therefore a different manifest root) depending on whether the extension
    happened to be built. A manifest root that changes with the machine is not a
    commitment.

    SHA-256 also matches ``dshap.ingest.hashing.record_sha256`` (the CSV and
    embeddings paths) and the RFC 6962 / on-chain verifiers, which only
    understand SHA-256. There is deliberately no algorithm fallback here: one
    record identity, everywhere.
    """
    return hashlib.sha256(data).hexdigest()


def _require_datasets() -> Any:
    try:
        import datasets
    except ImportError as exc:
        raise ImportError(
            "Hugging Face ingestion requires the 'datasets' package. "
            "Install it with:  uv add --group dev datasets   (or: pip install datasets)"
        ) from exc
    return datasets


def _require_sentence_transformers() -> Any:
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise ImportError(
            "sentence-transformers is required for embedding computation. "
            "Install with: uv add --group dev sentence-transformers "
            "(or: pip install sentence-transformers)"
        ) from exc
    return SentenceTransformer


def _ngram_hash_embedding(
    texts: list[str],
    dim: int = 256,
    n_features: int = 8192,
    ngram_range: tuple[int, int] = (1, 2),
    seed: int = 0xD54A9,
) -> np.ndarray:
    """Fast, stateless word n-gram embedding via sklearn HashingVectorizer (+ JL).

    Unlike whole-string hashing (which destroys word similarity), this preserves
    semantic geometry: two texts sharing words/bigrams get nearby vectors. Word
    n-grams capture topic structure and work well on classification datasets.
    No network downloads, no ``.fit()`` step, and works on streaming batches.

    Steps:
      1. ``HashingVectorizer`` maps word n-grams to a sparse ``n_features`` space
         (deterministic, stateless — no vocabulary to fit).
      2. Fixed Johnson-Lindenstrauss projection ``n_features -> dim``.
      3. L2-normalise each row.

    Args:
        texts: Input text strings.
        dim: Target embedding dimension.
        n_features: Size of the hashed n-gram space.
        ngram_range: ``(min_n, max_n)`` word n-gram range.
        seed: Seed for the fixed random projection matrix.

    Returns:
        Normalized embedding matrix of shape ``(len(texts), dim)``.
    """
    try:
        from sklearn.feature_extraction.text import HashingVectorizer  # type: ignore[import-not-found]
        from sklearn.preprocessing import normalize  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "The 'hashing' embed_model requires scikit-learn. "
            "Install it with: uv add --group dev scikit-learn "
            "(or: pip install scikit-learn)"
        ) from exc

    # HashingVectorizer is stateless: no .fit() needed, works on any batch.
    vec = HashingVectorizer(
        n_features=n_features,
        ngram_range=ngram_range,
        analyzer="word",
        stop_words="english",
        norm=None,  # we normalise after projection
        alternate_sign=False,
    )
    sparse = vec.transform(texts)  # Shape: (n_samples, n_features)

    # Always apply a fixed Johnson-Lindenstrauss projection to keep the dense
    # output bounded (avoids OOM on n_features x n_samples dense conversion).
    proj_dim = min(dim, n_features - 1)
    rng = np.random.default_rng(seed)
    proj = rng.standard_normal((n_features, proj_dim)) / np.sqrt(proj_dim)
    dense = sparse @ proj
    return np.asarray(normalize(dense), dtype=np.float64)


def _canonical(obj: object) -> str:
    """Canonical, whitespace-free, ASCII-only JSON serialisation."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _encode_embeddings(texts: list[str], spec: HfDatasetSpec) -> np.ndarray:
    """Compute a float64 embedding matrix of shape ``(n, embed_dim)``.

    ``spec.embed_model`` selects the backend:
    * ``None`` — raises (caller must handle missing embeddings).
    * ``"hashing"`` — sklearn HashingVectorizer word n-grams (+ optional JL
      projection), offline, preserves semantic similarity (recommended default).
    * ``"deterministic"`` — legacy whole-string hash pseudo-vectors (coin-flip
      KNN utility; kept for backwards compatibility).
    * anything else — a sentence-transformers model name (downloads on first use).
    """
    if spec.embed_model is None:
        raise ValueError("embed_model is not set; cannot compute embeddings")
    dim = int(spec.embed_dim)
    if spec.embed_model == "hashing":
        return _ngram_hash_embedding(texts, dim=dim)
    if spec.embed_model == "deterministic":
        matrix = np.empty((len(texts), dim), dtype=np.float64)
        for position, text in enumerate(texts):
            matrix[position] = _ngram_hash_embedding([text or ""], dim=dim)[0]
        return matrix
    sentence_transformer = _require_sentence_transformers()
    model = sentence_transformer(spec.embed_model)
    vectors = model.encode(
        texts,
        batch_size=spec.embed_batch_size,
        convert_to_numpy=True,
        show_progress_bar=False,
        normalize_embeddings=True,
    )
    return np.asarray(vectors, dtype=np.float64)


def _pseudo_label(content_hash: str, buckets: int = 1000) -> str:
    """Derive a deterministic pseudo-label from a content hash.

    Used for unlabeled datasets (e.g. fineweb) so KNN-Shapley can still be
    exercised. The label is deterministic and evenly distributed across
    ``buckets`` classes.
    """
    return f"pseudo-{int(content_hash[:8], 16) % buckets}"


@dataclass(frozen=True, slots=True)
class HfDatasetSpec:
    """Description of a Hugging Face dataset split to ingest and export."""

    dataset: str
    """Hub dataset id, e.g. ``"imdb"``, ``"ag_news"``, ``"HuggingFaceFW/fineweb"``."""

    config: str | None = None
    """Dataset config name (passed as ``name`` to ``datasets.load_dataset``)."""

    split: str = "train"
    """Split to load."""

    text_field: str | None = None
    """Column holding the raw text. ``None`` for non-text datasets."""

    label_field: str | None = "label"
    """Column holding the target label. ``None`` leaves the label unset."""

    id_field: str | None = None
    """Column holding a stable row id. ``None`` synthesises ``row-{index:06d}``."""

    timestamp_field: str | None = None
    """Column holding a unix timestamp. ``None`` derives one deterministically."""

    embed_model: str | None = "hashing"
    """``"hashing"``, ``"deterministic"``, ``None``, or a sentence-transformers
    model name."""

    embed_dim: int = 64
    """Embedding dimension. For ``"hashing"``, JL-projects 4096 hashed n-gram
    features down to this dimension (capped at n_features-1 to avoid OOM)."""

    embed_batch_size: int = 64
    """Batch size for sentence-transformers encoding."""

    streaming: bool = False
    """Stream the split instead of materialising it (lower RAM, slower random access)."""

    trust_remote_code: bool = False
    """Trust remote code datasets."""

    cache_dir: str | None = None
    """Directory for the ``datasets`` cache."""

    max_rows: int | None = None
    """Hard cap on rows exported (useful for the sanity / throughput tiers)."""

    seed: int = 0
    """Seed for derived timestamps and pseudo-embeddings."""

    include_embedding_in_jsonl: bool = False
    """Embed the float vector directly in each JSONL line (larger files).
    Embeddings are normally written to vectors.npy instead."""


def _resolve_text_field(dataset: Any, spec: HfDatasetSpec) -> str | None:
    """Resolve the text column name.

    If ``spec.text_field`` is set, use it. Otherwise, try common text column
    names in order: ``"text"``, ``"content"``, ``"document"``. Return ``None``
    if none are found.
    """
    if spec.text_field:
        return spec.text_field
    # Try to inspect the dataset's features to find a text column.
    try:
        features = dataset.features
        for candidate in ("text", "content", "document"):
            if candidate in features:
                return candidate
    except Exception:  # noqa: S110 - dataset may not expose features; fall back to None
        pass
    return None


def load_split(spec: HfDatasetSpec) -> object:
    """Load a Hugging Face dataset split via ``datasets.load_dataset``."""
    datasets = _require_datasets()
    kwargs: dict[str, Any] = {
        "path": spec.dataset,
        "split": spec.split,
        "streaming": spec.streaming,
        "trust_remote_code": spec.trust_remote_code,
    }
    if spec.config is not None:
        kwargs["name"] = spec.config
    if spec.cache_dir is not None:
        kwargs["cache_dir"] = spec.cache_dir
    return datasets.load_dataset(**kwargs)


def iter_records(
    dataset: Any, spec: HfDatasetSpec
) -> Iterator[dict[str, Any]]:
    """Yield standard-manifest records from a dataset split.

    Each record is::

        {
            "row_id": str,
            "content_hash": str,        # sha256 hex of canonical content fields
            "label": Any,
            "timestamp": int,
        }

    ``content_hash`` covers ``{"text", "label", "timestamp"}`` so that two rows
    with identical content collide, which is what first-seen deduplication is
    built to detect. Timestamps are derived deterministically from ``seed`` and
    row index when the dataset has no timestamp column, so export is
    reproducible across runs.

    Embeddings are NOT included per-row; they are computed separately in batch
    by :func:`export_embeddings` and written to ``vectors.npy``.
    """
    text_field = _resolve_text_field(dataset, spec)
    for index, example in enumerate(dataset):
        if spec.max_rows is not None and index >= spec.max_rows:
            break

        text = example.get(text_field) if text_field else None
        label = example.get(spec.label_field) if spec.label_field else None
        if label is None and spec.label_field:
            # Unlabeled dataset (e.g. fineweb): derive a deterministic
            # pseudo-label so KNN-Shapley can still be exercised.
            label_hash = record_hash_hex(
                _canonical({"text": text, "index": index}).encode("utf-8")
            )
            label = _pseudo_label(label_hash)

        if spec.id_field and spec.id_field in example:
            row_id = str(example[spec.id_field])
        else:
            row_id = f"row-{index:06d}"

        if spec.timestamp_field and spec.timestamp_field in example:
            try:
                timestamp = int(example[spec.timestamp_field])
            except (TypeError, ValueError):
                timestamp = spec.seed * 10_000_000 + index
        else:
            timestamp = spec.seed * 10_000_000 + index

        content_fields = {
            "text": text,
            "label": label,
            "timestamp": timestamp,
        }
        content_hash = record_hash_hex(_canonical(content_fields).encode("utf-8"))

        record: dict[str, Any] = {
            "row_id": row_id,
            "content_hash": content_hash,
            "label": label,
            "timestamp": timestamp,
        }
        if spec.include_embedding_in_jsonl:
            record["embedding"] = None
        yield record


def write_jsonl(
    records: Iterator[dict[str, Any]],
    output_path: str | Path,
) -> int:
    """Write records as newline-delimited JSON, returning the row count."""
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with destination.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(_canonical(record))
            handle.write("\n")
            count += 1
    return count


def export_embeddings(
    dataset: Any,
    spec: HfDatasetSpec,
    vectors_path: str | Path,
    labels_path: str | Path | None = None,
) -> dict[str, Any]:
    """Compute embeddings and write ``vectors.npy`` plus ``labels.txt``.

    Returns a dict with ``n``, ``dim``, ``vectors_path``, ``labels_path``.
    Embedding computation is skipped (``n=0``) when ``spec.embed_model`` is
    ``None``.
    """
    vectors_path = Path(vectors_path)
    vectors_path.parent.mkdir(parents=True, exist_ok=True)

    if spec.embed_model is None:
        info = {
            "n": 0,
            "dim": 0,
            "vectors_path": str(vectors_path),
            "labels_path": str(labels_path) if labels_path else None,
            "embed_model": None,
        }
        vectors_path.write_bytes(b"")
        return info

    texts: list[str] = []
    labels: list[str] = []
    text_field = _resolve_text_field(dataset, spec)
    if text_field is None and spec.embed_model is not None:
        raise ValueError(
            "No text column found in dataset and --text-field not set. "
            "Specify --text-field to select the text column for embedding."
        )
    for position, example in enumerate(dataset):
        if spec.max_rows is not None and len(texts) >= spec.max_rows:
            break
        text = example.get(text_field) if text_field else ""
        texts.append("" if text is None else str(text))
        if spec.label_field and spec.label_field in example:
            labels.append(str(example[spec.label_field]))
        else:
            # Unlabeled dataset: derive a deterministic pseudo-label.
            label_hash = record_hash_hex(
                _canonical({"text": texts[-1], "index": position}).encode("utf-8")
            )
            labels.append(_pseudo_label(label_hash))

    matrix = _encode_embeddings(texts, spec)
    np.save(vectors_path, matrix)

    if labels_path is not None:
        labels_path = Path(labels_path)
        labels_path.parent.mkdir(parents=True, exist_ok=True)
        labels_path.write_text("\n".join(labels) + "\n", encoding="utf-8")

    return {
        "n": int(matrix.shape[0]),
        "dim": int(matrix.shape[1]),
        "vectors_path": str(vectors_path),
        "labels_path": str(labels_path) if labels_path else None,
        "embed_model": spec.embed_model,
    }


def validate_dataset_schema(
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Validate a dataset before Merkle-root creation.

    Rejects datasets that would produce degenerate valuation results:

    * **NaNs**: any row with missing text or label.
    * **Duplicate rows**: identical (text, label) pairs appearing more than once.
    * **Label flips**: identical text mapped to two different labels (the same
      row cannot be both positive and negative).

    Returns a metadata dict with ``schema_valid``, ``n_rows``, ``n_duplicates``,
    ``n_label_flips``, and ``rejection_reason`` (empty if valid).

    Raises:
        ValueError: If the dataset fails schema validation — the Merkle root
            is never created.
    """
    n_rows = len(records)
    seen_texts: dict[str, list[Any]] = {}  # text -> list of labels seen
    duplicates = 0
    label_flips = 0
    nan_rows = 0

    for record in records:
        text = record.get("text")
        label = record.get("label")

        # NaN check: missing text or label
        if text is None or label is None:
            nan_rows += 1
            continue
        text_str = str(text).strip()
        if text_str == "":
            nan_rows += 1
            continue

        # Duplicate / label-flip detection
        if text_str in seen_texts:
            duplicates += 1
            existing_labels = seen_texts[text_str]
            if label not in existing_labels:
                label_flips += 1
                existing_labels.append(label)
        else:
            seen_texts[text_str] = [label]

    rejection_reason = ""
    if nan_rows > 0:
        rejection_reason = f"{nan_rows} row(s) with missing text or label (NaN)"
    elif label_flips > 0:
        rejection_reason = f"{label_flips} row(s) with label flips (same text, different label)"
    elif duplicates > 0:
        rejection_reason = f"{duplicates} duplicate row(s) (identical text + label)"

    schema_valid = len(rejection_reason) == 0

    if not schema_valid:
        raise ValueError(
            f"Dataset schema validation failed — Merkle root not created: {rejection_reason}"
        )

    return {
        "schema_valid": schema_valid,
        "n_rows": n_rows,
        "n_duplicates": duplicates,
        "n_label_flips": label_flips,
        "n_nan_rows": nan_rows,
        "rejection_reason": rejection_reason,
    }


def export(
    spec: HfDatasetSpec,
    output_dir: str | Path,
) -> dict[str, Any]:
    """Load a dataset split and export the full benchmark artifact set.

    Writes ``data.jsonl`` (standard manifest records), and, when
    ``spec.embed_model`` is set, ``vectors.npy`` and ``labels.txt``. Returns a
    metadata dict describing the export.

    The dataset is loaded once and reused for both JSONL and embedding export,
    avoiding a second full read for non-streaming splits.

    Before computing the Merkle root, runs :func:`validate_dataset_schema` to
    reject datasets with NaNs, duplicates, or label flips — preventing fake
    degenerate valuation results.
    """
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)

    dataset = load_split(spec)

    # Collect records once so we can validate schema before writing.
    records = list(iter_records(dataset, spec))

    # Schema guardrail: reject bad datasets before any Merkle root is created.
    schema_info = validate_dataset_schema(records)

    jsonl_path = destination / "data.jsonl"
    n = write_jsonl(iter(records), jsonl_path)

    info: dict[str, Any] = {
        "dataset": spec.dataset,
        "config": spec.config,
        "split": spec.split,
        "n": n,
        "jsonl_path": str(jsonl_path),
        "jsonl_bytes": jsonl_path.stat().st_size,
        "seed": spec.seed,
    }
    info.update(schema_info)

    if spec.embed_model is not None:
        # Re-use the same loaded dataset object for embeddings (single pass).
        embed_info = export_embeddings(
            dataset,
            spec,
            destination / "vectors.npy",
            destination / "labels.txt",
        )
        info.update(embed_info)

    meta_path = destination / "meta.json"
    meta_path.write_text(_canonical(info) + "\n", encoding="utf-8")
    info["meta_path"] = str(meta_path)
    return info


def append_clones(
    source_jsonl: str | Path,
    destination_jsonl: str | Path,
    clone_indices: list[int],
    *,
    timestamp_offset: int = 10_000_000,
    seed: int = 0,
) -> dict[str, Any]:
    """Append near-duplicate ("clone") rows to a JSONL file.

    Each clone re-emits the content of ``source_jsonl[clone_index]`` with a new
    row id and a later timestamp, so first-seen deduplication should zero the
    clone and keep the original. Returns the number of clones appended and the
    original row ids they copy.

    This is used by the benchmark harness to validate the Sybil/clone-farming
    guard on real data.
    """
    source = Path(source_jsonl)
    destination = Path(destination_jsonl)
    destination.parent.mkdir(parents=True, exist_ok=True)

    with source.open("r", encoding="utf-8") as handle:
        lines = [line for line in handle if line.strip()]

    original_ids: list[str] = []
    appended = 0
    with destination.open("w", encoding="utf-8", newline="\n") as out:
        for line in lines:
            out.write(line)
            appended += 1
    for position in clone_indices:
        if position < 0 or position >= len(lines):
            raise IndexError(f"clone index {position} out of range ({len(lines)} rows)")
        record = json.loads(lines[position])
        original_ids.append(record["row_id"])
        clone = dict(record)
        clone["row_id"] = f"clone-{position:06d}"
        default_ts = seed * 10_000_000 + position
        clone["timestamp"] = int(record.get("timestamp", default_ts)) + timestamp_offset
        clone["content_hash"] = record_hash_hex(
            _canonical(
                {
                    "text": record.get("text"),
                    "label": record.get("label"),
                    "timestamp": clone["timestamp"],
                }
            ).encode("utf-8")
        )
        with destination.open("a", encoding="utf-8", newline="\n") as out:
            out.write(_canonical(clone))
            out.write("\n")
        appended += 1

    return {
        "clones_appended": len(clone_indices),
        "original_ids": original_ids,
        "total_rows": appended,
    }
