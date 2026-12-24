"""One execution path for every transport.

The CLI, the HTTP API and library users all end up in :func:`execute`. The only
things a transport may do are validate input, enforce access rules, and serialise
the result. A second estimation loop would silently fall outside the determinism
and correctness tests.

Jobs are content-addressed by :meth:`JobSpec.config_hash`: it folds in the data
and label file bytes, so submitting the same request twice returns the same job,
while editing a file creates a new one.
"""

from __future__ import annotations

import builtins
import ctypes
import json
import os
import sqlite3
import tempfile
import time
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np

from dshap import __version__
from dshap.cache import SqliteValueCache
from dshap.exact import exact_shapley
from dshap.ingest import (
    EmbeddingData,
    EmbeddingError,
    IngestError,
    file_sha256,
    read_csv,
    read_embeddings,
    train_validation_split,
)
from dshap.ingest.embeddings import train_validation_split_embeddings
from dshap.knn import BACKENDS as KNN_BACKENDS
from dshap.knn import knn_shapley
from dshap.knn.exact import Backend as KNNBackend
from dshap.lock import LockUnavailableError, exclusive_lock
from dshap.manifest import (
    ManifestError,
    PayoutPolicy,
    build_manifest,
    canonical_dumps,
    load_manifest,
    verify_manifest,
    write_manifest,
)
from dshap.models import AVAILABLE_MODELS, ModelError, ModelSpec, TabularTask
from dshap.permutation import Truncation, TruncationKind
from dshap.results import ValuesTable, read_values, write_text_atomic, write_values
from dshap.tmc import tmc_shapley

Estimator = Literal["knn", "tmc", "exact"]
JobStatus = Literal["queued", "running", "completed", "failed"]
ESTIMATORS: tuple[Estimator, ...] = ("knn", "tmc", "exact")
STATUSES: tuple[JobStatus, ...] = ("queued", "running", "completed", "failed")
TRUNCATIONS = ("none", "performance", "marginal")

DEFAULT_MAX_ROWS = 1_000_000
_FALLBACK_MEMORY = 4 * 1024**3

# Upper bounds on the *analytical* knobs. The memory admission check prices the
# data, not the work: `n_permutations` costs no memory but can occupy the single
# execution slot for days, and it is part of `config_hash`, so every such request
# is a distinct job that cannot be deduplicated away. These are deliberately
# generous (a 10M-permutation run is ~5 days of CPU) but finite, so one request
# cannot wedge a server.
MAX_PERMUTATIONS = 10_000_000
MAX_QUERIES = 10_000_000
MAX_NEIGHBOURS = 1_000_000
MAX_WORKERS = 256


class JobError(ValueError):
    """Raised when a job spec is invalid or cannot be executed."""


class AdmissionError(RuntimeError):
    """Raised when a job is projected to exceed the memory or row budget."""


class JobConflictError(RuntimeError):
    """Raised when a job completes while another process is trying to run it."""


def default_home() -> Path:
    """Return ``$DSHAP_HOME`` or ``./.dshap``."""
    override = os.environ.get("DSHAP_HOME")
    return Path(override) if override else Path.cwd() / ".dshap"


def physical_memory_bytes() -> int | None:
    """Best-effort physical RAM lookup without a psutil dependency."""
    if os.name == "nt":

        class _MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = _MemoryStatus()
        status.dwLength = ctypes.sizeof(_MemoryStatus)
        # ``ctypes.windll`` is Windows-only, so it is absent from the Linux stubs.
        # The branch is never executed there, but mypy still has to type-check it.
        kernel32 = cast(Any, ctypes).windll.kernel32
        if kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return int(status.ullTotalPhys)
        return None
    sysconf = getattr(os, "sysconf", None)
    if sysconf is None:
        return None
    try:
        page_size = int(sysconf("SC_PAGE_SIZE"))
        pages = int(sysconf("SC_PHYS_PAGES"))
    except (TypeError, ValueError):
        return None
    return page_size * pages


def default_max_memory_bytes() -> int:
    """Return ``DSHAP_MAX_MEMORY`` or 60% of physical RAM."""
    override = os.environ.get("DSHAP_MAX_MEMORY")
    if override:
        try:
            value = int(override)
        except ValueError as exc:
            raise JobError(
                f"DSHAP_MAX_MEMORY must be an integer byte count, got {override!r}"
            ) from exc
        if value < 1:
            raise JobError(f"DSHAP_MAX_MEMORY must be positive, got {value}")
        return value
    physical = physical_memory_bytes()
    return int(0.6 * physical) if physical else _FALLBACK_MEMORY


def default_max_rows() -> int:
    """Return ``DSHAP_MAX_ROWS`` or one million."""
    override = os.environ.get("DSHAP_MAX_ROWS")
    if override:
        try:
            value = int(override)
        except ValueError as exc:
            raise JobError(f"DSHAP_MAX_ROWS must be an integer, got {override!r}") from exc
        if value < 1:
            raise JobError(f"DSHAP_MAX_ROWS must be positive, got {value}")
        return value
    return DEFAULT_MAX_ROWS


@dataclass(frozen=True, slots=True)
class JobSpec:
    """A fully explicit valuation request."""

    estimator: Estimator
    data: str
    labels: str | None = None
    label_column: str | None = None
    feature_columns: tuple[str, ...] | None = None
    model: str = "ridge"
    ridge_alpha: float = 1.0
    k: int = 10
    validation_fraction: float = 0.2
    max_queries: int | None = None
    query_batch_size: int | None = None
    n_permutations: int = 2000
    truncation: str = "none"
    eps: float = 1e-3
    seed: int = 0
    workers: int = 1
    checkpoint: bool = True
    policy: PayoutPolicy = "clamp"
    backend: str = "numpy"
    """KNN kernel to use: ``numpy`` (default) or ``rust`` (needs dshap-python)."""
    precision: str = "float32"
    """Similarity dtype for knn jobs. Inputs are centred before the cast; see knn_shapley."""
    sybil_epsilon: float | None = None
    """knn only: first-seen dedup radius. ``0`` removes exact duplicates; ``None`` disables."""

    def __post_init__(self) -> None:
        if self.estimator not in ESTIMATORS:
            raise JobError(f"unknown estimator {self.estimator!r}; choose from {ESTIMATORS}")
        if not self.data:
            raise JobError("data path is required")
        if self.estimator == "knn":
            if not self.labels:
                raise JobError("knn jobs require --labels")
        else:
            if not self.label_column:
                raise JobError(f"{self.estimator} jobs require --label-column")
        if self.model not in AVAILABLE_MODELS:
            raise JobError(f"unknown model {self.model!r}; choose from {AVAILABLE_MODELS}")
        if not np.isfinite(self.ridge_alpha) or self.ridge_alpha <= 0.0:
            raise JobError(f"ridge_alpha must be positive, got {self.ridge_alpha}")
        if self.k < 1:
            raise JobError(f"k must be >= 1, got {self.k}")
        if not 0.0 < self.validation_fraction < 1.0:
            raise JobError(f"validation_fraction must be in (0, 1), got {self.validation_fraction}")
        if self.max_queries is not None and self.max_queries < 1:
            raise JobError(f"max_queries must be positive, got {self.max_queries}")
        if self.max_queries is not None and self.max_queries > MAX_QUERIES:
            raise JobError(f"max_queries must be <= {MAX_QUERIES}, got {self.max_queries}")
        if self.query_batch_size is not None and self.query_batch_size < 1:
            raise JobError(f"query_batch_size must be positive, got {self.query_batch_size}")
        if self.n_permutations < 1:
            raise JobError(f"n_permutations must be positive, got {self.n_permutations}")
        if self.n_permutations > MAX_PERMUTATIONS:
            raise JobError(
                f"n_permutations must be <= {MAX_PERMUTATIONS}, got {self.n_permutations}; "
                "raise the bound deliberately if you really mean it"
            )
        if self.k > MAX_NEIGHBOURS:
            raise JobError(f"k must be <= {MAX_NEIGHBOURS}, got {self.k}")
        if self.truncation not in TRUNCATIONS:
            raise JobError(f"unknown truncation {self.truncation!r}; choose from {TRUNCATIONS}")
        if not np.isfinite(self.eps) or self.eps <= 0.0:
            raise JobError(f"eps must be positive, got {self.eps}")
        if self.seed < 0:
            raise JobError(f"seed must be non-negative, got {self.seed}")
        if self.workers < 1:
            raise JobError(f"workers must be >= 1, got {self.workers}")
        if self.workers > MAX_WORKERS:
            raise JobError(f"workers must be <= {MAX_WORKERS}, got {self.workers}")
        if self.policy not in ("shift", "clamp"):
            raise JobError(f"unknown payout policy {self.policy!r}")
        if self.backend not in KNN_BACKENDS:
            raise JobError(f"unknown backend {self.backend!r}; choose from {KNN_BACKENDS}")
        if self.backend == "rust" and self.estimator != "knn":
            raise JobError("the rust backend only applies to knn jobs")
        if self.precision not in ("float32", "float64"):
            raise JobError(f"precision must be 'float32' or 'float64', got {self.precision!r}")
        if self.sybil_epsilon is not None and (
            not np.isfinite(self.sybil_epsilon) or self.sybil_epsilon < 0.0
        ):
            raise JobError(f"sybil_epsilon must be finite and >= 0, got {self.sybil_epsilon}")
        if self.sybil_epsilon is not None and self.estimator != "knn":
            raise JobError("sybil_epsilon only applies to knn jobs")

    def to_dict(self) -> dict[str, object]:
        """Return the public JSON form."""
        return {
            "estimator": self.estimator,
            "data": self.data,
            "labels": self.labels,
            "label_column": self.label_column,
            "feature_columns": list(self.feature_columns) if self.feature_columns else None,
            "model": self.model,
            "ridge_alpha": self.ridge_alpha,
            "k": self.k,
            "validation_fraction": self.validation_fraction,
            "max_queries": self.max_queries,
            "query_batch_size": self.query_batch_size,
            "n_permutations": self.n_permutations,
            "truncation": self.truncation,
            "eps": self.eps,
            "seed": self.seed,
            "workers": self.workers,
            "checkpoint": self.checkpoint,
            "policy": self.policy,
            "backend": self.backend,
            "precision": self.precision,
            "sybil_epsilon": self.sybil_epsilon,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> JobSpec:
        """Parse and whitelist a request body."""
        allowed = set(cls.__dataclass_fields__)
        unknown = sorted(set(payload) - allowed)
        if unknown:
            raise JobError(f"unknown job fields: {unknown}")

        def text(name: str, default: str | None = None) -> str | None:
            value = payload.get(name, default)
            if value is None:
                return None
            if not isinstance(value, str):
                raise JobError(f"{name} must be a string")
            return value

        def integer(name: str, default: int) -> int:
            value = payload.get(name, default)
            if isinstance(value, bool) or not isinstance(value, int):
                raise JobError(f"{name} must be an integer")
            return value

        def optional_integer(name: str, default: int | None = None) -> int | None:
            value = payload.get(name, default)
            if value is None:
                return None
            if isinstance(value, bool) or not isinstance(value, int):
                raise JobError(f"{name} must be an integer or null")
            return value

        def number(name: str, default: float) -> float:
            value = payload.get(name, default)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise JobError(f"{name} must be a number")
            return float(value)

        def optional_number(name: str) -> float | None:
            value = payload.get(name)
            if value is None:
                return None
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise JobError(f"{name} must be a number or null")
            return float(value)

        def boolean(name: str, default: bool) -> bool:
            value = payload.get(name, default)
            if not isinstance(value, bool):
                raise JobError(f"{name} must be a boolean")
            return value

        raw_features = payload.get("feature_columns")
        if raw_features is None:
            feature_columns: tuple[str, ...] | None = None
        elif isinstance(raw_features, list) and all(isinstance(item, str) for item in raw_features):
            feature_columns = tuple(cast(list[str], raw_features))
        else:
            raise JobError("feature_columns must be a list of strings or null")

        estimator = text("estimator")
        if estimator is None:
            raise JobError("estimator is required")
        return cls(
            estimator=cast(Estimator, estimator),
            data=text("data") or "",
            labels=text("labels"),
            label_column=text("label_column"),
            feature_columns=feature_columns,
            model=text("model", "ridge") or "ridge",
            ridge_alpha=number("ridge_alpha", 1.0),
            k=integer("k", 10),
            validation_fraction=number("validation_fraction", 0.2),
            max_queries=optional_integer("max_queries"),
            query_batch_size=optional_integer("query_batch_size"),
            n_permutations=integer("n_permutations", 2000),
            truncation=text("truncation", "none") or "none",
            eps=number("eps", 1e-3),
            seed=integer("seed", 0),
            workers=integer("workers", 1),
            checkpoint=boolean("checkpoint", True),
            policy=cast(PayoutPolicy, text("policy", "clamp") or "clamp"),
            backend=text("backend", "numpy") or "numpy",
            precision=text("precision", "float32") or "float32",
            sybil_epsilon=optional_number("sybil_epsilon"),
        )

    def _identity_payload(self) -> dict[str, object]:
        payload = self.to_dict()
        payload["engine_version"] = __version__
        data_path = Path(self.data).resolve()
        payload["data"] = str(data_path)
        payload["data_sha256"] = file_sha256(data_path)
        if self.labels is not None:
            labels_path = Path(self.labels).resolve()
            payload["labels"] = str(labels_path)
            payload["labels_sha256"] = file_sha256(labels_path)
        return payload

    def config_hash(self) -> str:
        """Content-addressed identity of this exact request and its inputs."""
        import hashlib

        try:
            payload = self._identity_payload()
        except OSError as exc:
            raise JobError(f"cannot read job inputs: {exc}") from exc
        return hashlib.sha256(canonical_dumps(payload).encode("utf-8")).hexdigest()

    def input_sha256(self) -> dict[str, str | None]:
        """Content hashes of the data and label files as they are now."""
        try:
            return {
                "data": file_sha256(Path(self.data).resolve()),
                "labels": (
                    file_sha256(Path(self.labels).resolve()) if self.labels is not None else None
                ),
            }
        except OSError as exc:
            raise JobError(f"cannot read job inputs: {exc}") from exc

    def cache_namespace(self, input_sha256: Mapping[str, str | None] | None = None) -> str:
        """Namespace for coalition values that survive parameter changes.

        The number of permutations is deliberately excluded: coalition values do
        not depend on how many orderings will eventually be sampled. Pass
        ``input_sha256`` (from the snapshot a job actually reads) so the namespace
        describes the bytes that were used, not a second read of the file.
        The namespace includes the engine version, so an upgraded engine does not
        reuse coalition values computed by an older one.
        """
        import hashlib

        try:
            hashes = self.input_sha256() if input_sha256 is None else dict(input_sha256)
            payload = {
                "engine_version": __version__,
                "estimator": self.estimator,
                "data_sha256": hashes["data"],
                "labels_sha256": hashes.get("labels"),
                "label_column": self.label_column,
                "feature_columns": list(self.feature_columns) if self.feature_columns else None,
                "model": self.model,
                "ridge_alpha": self.ridge_alpha,
                "validation_fraction": self.validation_fraction,
                "seed": self.seed,
                # KNN-only parameters change the game; keep them scoped so a
                # tabular cache is not fragmented by irrelevant fields.
                "k": self.k if self.estimator == "knn" else None,
                "max_queries": self.max_queries if self.estimator == "knn" else None,
                "precision": self.precision if self.estimator == "knn" else None,
                "sybil_epsilon": self.sybil_epsilon if self.estimator == "knn" else None,
            }
        except OSError as exc:
            raise JobError(f"cannot read job inputs: {exc}") from exc
        return hashlib.sha256(canonical_dumps(payload).encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class JobResult:
    """A completed run and the artifacts it wrote."""

    job_id: str
    config_hash: str
    spec: JobSpec
    table: ValuesTable
    manifest: dict[str, object]
    values_path: Path
    manifest_path: Path
    reused: bool = False

    def summary(self) -> dict[str, object]:
        """Return the compact form used by the API and job store."""
        return {
            "job_id": self.job_id,
            "config_hash": self.config_hash,
            "status": "completed",
            "row_count": self.table.n,
            "reused": self.reused,
            "values_path": str(self.values_path),
            "manifest_path": str(self.manifest_path),
            "merkle_root": cast(dict[str, object], self.manifest["data"])["merkle_root"],
            "self_sha256": self.manifest["self_sha256"],
            "diagnostics": self.table.metadata.get("diagnostics", {}),
        }


@dataclass(frozen=True, slots=True)
class JobRecord:
    """A row in the job registry."""

    job_id: str
    config_hash: str
    spec: dict[str, object]
    status: JobStatus
    created_at: float
    started_at: float | None
    finished_at: float | None
    result: dict[str, object] | None
    error: str | None


class JobStore:
    """SQLite-backed job registry with idempotent submission."""

    def __init__(self, home: str | Path | None = None) -> None:
        self._home = default_home() if home is None else Path(home)
        self._home.mkdir(parents=True, exist_ok=True)
        self._db = self._home / "jobs.db"
        self._initialize()

    @property
    def home(self) -> Path:
        """Job-store root."""
        return self._home

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(str(self._db), timeout=10.0)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA synchronous=NORMAL")
        return connection

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id      TEXT PRIMARY KEY,
                    config_hash TEXT NOT NULL UNIQUE,
                    spec_json   TEXT NOT NULL,
                    status      TEXT NOT NULL,
                    created_at  REAL NOT NULL,
                    started_at  REAL,
                    finished_at REAL,
                    result_json TEXT,
                    error       TEXT
                )
                """
            )

    def submit(self, spec: JobSpec, *, config_hash: str | None = None) -> JobRecord:
        """Insert a job, or return the existing job for the same content hash.

        ``config_hash`` lets a caller that already computed the content hash
        avoid reading every input file a second time; it must be the digest of
        ``spec`` (the API computes it once when queueing a background job).
        """
        return self.submit_recorded(spec, config_hash=config_hash)[0]

    def submit_recorded(
        self, spec: JobSpec, *, config_hash: str | None = None
    ) -> tuple[JobRecord, bool]:
        """As :meth:`submit`, also reporting whether this call created the row."""
        digest = spec.config_hash() if config_hash is None else config_hash
        with self._connect() as connection:
            existing = connection.execute(
                "SELECT * FROM jobs WHERE config_hash = ?", (digest,)
            ).fetchone()
            if existing is not None:
                return self._record(existing), False
            job_id = digest[:32]
            connection.execute(
                """
                INSERT OR IGNORE INTO jobs
                    (job_id, config_hash, spec_json, status, created_at)
                VALUES (?, ?, ?, 'queued', ?)
                """,
                (job_id, digest, canonical_dumps(spec.to_dict()), time.time()),
            )
            row = connection.execute(
                "SELECT * FROM jobs WHERE config_hash = ?", (digest,)
            ).fetchone()
        if row is None:  # pragma: no cover - insert followed by select
            raise JobConflictError(f"failed to create job {job_id}")
        return self._record(row), True

    def _record(self, row: sqlite3.Row) -> JobRecord:
        status = cast(JobStatus, row["status"])
        if status not in STATUSES:  # pragma: no cover - only this module writes statuses
            raise JobError(f"unknown persisted status {status!r}")
        result = json.loads(row["result_json"]) if row["result_json"] else None
        return JobRecord(
            job_id=str(row["job_id"]),
            config_hash=str(row["config_hash"]),
            spec=cast(dict[str, object], json.loads(row["spec_json"])),
            status=status,
            created_at=float(row["created_at"]),
            started_at=float(row["started_at"]) if row["started_at"] is not None else None,
            finished_at=float(row["finished_at"]) if row["finished_at"] is not None else None,
            result=cast(dict[str, object] | None, result),
            error=str(row["error"]) if row["error"] is not None else None,
        )

    def get(self, job_id: str) -> JobRecord | None:
        """Return one job, or ``None``."""
        with self._connect() as connection:
            row = connection.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        return self._record(row) if row is not None else None

    def list(self, *, limit: int = 50) -> list[JobRecord]:
        """Return the most recently created jobs."""
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [self._record(row) for row in rows]

    def pending(self) -> builtins.list[JobRecord]:
        """Queued and running rows, oldest first. Used to reconcile after a restart."""
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM jobs WHERE status IN ('queued', 'running') ORDER BY created_at ASC"
            ).fetchall()
        return [self._record(row) for row in rows]

    def mark_running(self, job_id: str) -> None:
        """Claim a job for execution.

        A ``running`` row can be reclaimed: that is what a crash leaves behind,
        and refusing to resume it would make checkpoints useless. The API
        serialises execution with a lock, so two live requests cannot race here.
        """
        with self._connect() as connection:
            cursor = connection.execute(
                """
                UPDATE jobs
                SET status = 'running', started_at = ?, error = NULL
                WHERE job_id = ? AND status != 'completed'
                """,
                (time.time(), job_id),
            )
            if cursor.rowcount == 0:
                row = connection.execute(
                    "SELECT status FROM jobs WHERE job_id = ?", (job_id,)
                ).fetchone()
                if row is None:
                    raise JobError(f"unknown job {job_id}")
                raise JobConflictError(f"job {job_id} is already completed")

    def mark_succeeded(self, job_id: str, result: Mapping[str, object]) -> None:
        """Persist a successful result summary."""
        with self._connect() as connection:
            connection.execute(
                """
                UPDATE jobs
                SET status = 'completed', finished_at = ?, result_json = ?, error = NULL
                WHERE job_id = ?
                """,
                (time.time(), canonical_dumps(result), job_id),
            )

    def mark_failed(self, job_id: str, error: str) -> None:
        """Persist a failure without losing the spec."""
        with self._connect() as connection:
            connection.execute(
                "UPDATE jobs SET status = 'failed', finished_at = ?, error = ? WHERE job_id = ?",
                (time.time(), error, job_id),
            )


def _check_path(path: str, name: str) -> Path:
    resolved = Path(path).resolve()
    if not resolved.exists():
        raise JobError(f"{name} does not exist: {path}")
    if not resolved.is_file():
        raise JobError(f"{name} is not a regular file: {path}")
    return resolved


@dataclass(frozen=True, slots=True)
class _Inputs:
    """Private snapshot copies of a job's inputs, hashed as they were copied.

    Every byte the job reads comes from these copies, and every hash recorded
    in the manifest is the hash of those same bytes. A file that changes on
    disk during the run therefore cannot change the result or its identity.
    """

    data: Path
    data_sha256: str
    labels: Path | None
    labels_sha256: str | None

    def hashes(self) -> dict[str, str | None]:
        return {"data": self.data_sha256, "labels": self.labels_sha256}


def _snapshot_one(source: str, scratch: Path, name: str) -> tuple[Path, str]:
    import hashlib

    origin = _check_path(source, name)
    # Keep the suffix: the loaders choose their parser from it.
    copy = scratch / f"{name}{origin.suffix}"
    digest = hashlib.sha256()
    try:
        with origin.open("rb") as reader, copy.open("wb") as writer:
            while block := reader.read(1 << 20):
                digest.update(block)
                writer.write(block)
    except OSError as exc:
        raise JobError(f"cannot snapshot {name} input {source}: {exc}") from exc
    return copy, digest.hexdigest()


def _snapshot_inputs(
    spec: JobSpec, scratch: Path, expected: Mapping[str, str | None] | None
) -> _Inputs:
    data_path, data_hash = _snapshot_one(spec.data, scratch, "data")
    labels_path: Path | None = None
    labels_hash: str | None = None
    if spec.labels is not None:
        labels_path, labels_hash = _snapshot_one(spec.labels, scratch, "labels")
    if expected is not None:
        for key, actual in (("data", data_hash), ("labels", labels_hash)):
            wanted = expected.get(key)
            if wanted is not None and wanted != actual:
                raise JobError(
                    f"{key} input changed after the job was submitted "
                    f"(expected {wanted}, read {actual}); resubmit the job"
                )
    return _Inputs(data_path, data_hash, labels_path, labels_hash)


def _split_sizes(n: int, validation_fraction: float) -> tuple[int, int]:
    """Train and validation sizes, matching the ingest split arithmetic exactly."""
    if not 0.0 < validation_fraction < 1.0:
        raise JobError(f"validation_fraction must be in (0, 1), got {validation_fraction}")
    if n < 2:
        raise JobError(f"at least 2 rows are required, got {n}")
    validation = min(max(round(n * validation_fraction), 1), n - 1)
    return n - validation, validation


def _preflight_knn(spec: JobSpec, inputs: _Inputs) -> tuple[int, int, int, int]:
    """Row and dimension counts from the ``.npy`` header, without loading values."""
    try:
        shape = np.load(inputs.data, mmap_mode="r", allow_pickle=False).shape
    except (OSError, ValueError) as exc:
        raise JobError(f"cannot read embeddings: {exc}") from exc
    if len(shape) != 2:
        raise JobError(f"embeddings must be 2-D, got shape {shape}")
    n, dim = int(shape[0]), int(shape[1])
    n_train, n_queries = _split_sizes(n, spec.validation_fraction)
    return n, dim, n_train, n_queries


def _preflight_tabular(spec: JobSpec, inputs: _Inputs) -> tuple[int, int, int, int, int]:
    """Row, feature and class counts from one streaming pass over the CSV."""
    import csv

    try:
        with inputs.data.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            headers = list(reader.fieldnames or [])
            label = spec.label_column or ""
            if label not in headers:
                raise JobError(f"label column {label!r} not in {headers}")
            features = (
                list(spec.feature_columns)
                if spec.feature_columns
                else [name for name in headers if name != label]
            )
            n = 0
            classes: set[str | None] = set()
            for record in reader:
                n += 1
                classes.add(record.get(label))
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        raise JobError(f"cannot read tabular data: {exc}") from exc
    n_train, n_queries = _split_sizes(n, spec.validation_fraction)
    return n, len(features), n_train, n_queries, len(classes)


def _read_embeddings(spec: JobSpec, inputs: _Inputs) -> tuple[EmbeddingData, EmbeddingData]:
    if inputs.labels is None:
        raise JobError("knn jobs require --labels")
    data = read_embeddings(inputs.data, inputs.labels)
    return train_validation_split_embeddings(
        data, validation_fraction=spec.validation_fraction, seed=spec.seed
    )


def _knn_batch_size(
    n_train: int,
    n_queries: int,
    dim: int,
    requested: int | None,
    limit: int,
) -> int:
    base = (n_train + n_queries) * dim * 8
    if requested is not None:
        batch = min(requested, n_queries)
        estimate = base + n_train * batch * 45
        if estimate > limit:
            raise AdmissionError(
                f"knn job needs about {estimate} bytes; the budget is {limit} bytes"
            )
        return batch
    per_query = max(1, n_train * 45)
    available = max(0, limit - base)
    batch = max(1, min(n_queries, available // per_query))
    estimate = base + n_train * batch * 45
    if estimate > limit:
        raise AdmissionError(
            f"knn data alone needs about {base} bytes; the budget is {limit} bytes"
        )
    return batch


def _check_admission(
    spec: JobSpec,
    *,
    n_rows: int,
    dim: int,
    n_train: int,
    n_queries: int,
    n_classes: int,
    limit: int,
    max_rows: int,
) -> None:
    if n_rows > max_rows:
        raise AdmissionError(f"dataset has {n_rows} rows; the limit is {max_rows}")
    if spec.estimator == "knn":
        _knn_batch_size(n_train, n_queries, dim, spec.query_batch_size, limit)
        return
    # Tabular: the parent keeps the full frame plus both splits; each TMC worker
    # receives its own copy of the training/validation split. The Gram matrix,
    # design matrix, one-hot targets and score block are counted separately
    # because they scale with rows and classes, not just with feature count.
    workers = spec.workers if spec.estimator == "tmc" else 1
    estimate = (
        (3 + 2 * workers) * n_rows * dim * 8
        + (dim + 1) ** 2 * 8
        + n_train * (dim + 1) * 8
        + n_train * n_classes * 8
        + n_queries * n_classes * 8
        + 16 * 1024 * 1024
    )
    if estimate > limit:
        raise AdmissionError(
            f"tabular job needs about {estimate} bytes; the budget is {limit} bytes"
        )


def _engine_metadata() -> dict[str, object]:
    return {
        "name": "dshap-engine",
        "version": __version__,
        "git_sha": os.environ.get("DSHAP_GIT_SHA", "unknown"),
    }


def execute(
    spec: JobSpec,
    *,
    home: str | Path | None = None,
    max_memory_bytes: int | None = None,
    max_rows: int | None = None,
    config_hash: str | None = None,
    expected_inputs: Mapping[str, str | None] | None = None,
) -> JobResult:
    """Run a job from a verified snapshot of its inputs.

    ``expected_inputs`` are the content hashes taken when the job was submitted
    (see :meth:`JobSpec.input_sha256`). If the bytes read differ, the job is
    refused rather than run under the wrong identity.

    Raises:
        JobError: On invalid or missing inputs, or inputs changed since submission.
        AdmissionError: When the projected footprint exceeds the budget. This is
            decided from file headers before any value array is loaded.
        ManifestError: When Shapley values cannot be converted to a payout.
    """
    home_path = default_home() if home is None else Path(home)
    memory_limit = default_max_memory_bytes() if max_memory_bytes is None else max_memory_bytes
    row_limit = default_max_rows() if max_rows is None else max_rows
    if memory_limit < 1:
        raise JobError(f"max_memory_bytes must be positive, got {memory_limit}")
    if row_limit < 1:
        raise JobError(f"max_rows must be positive, got {row_limit}")
    digest = spec.config_hash() if config_hash is None else config_hash
    with tempfile.TemporaryDirectory(prefix="dshap-inputs-") as scratch:
        inputs = _snapshot_inputs(spec, Path(scratch), expected_inputs)
        return _execute_snapshot(
            spec,
            inputs,
            digest=digest,
            home_path=home_path,
            memory_limit=memory_limit,
            row_limit=row_limit,
        )


def _execute_snapshot(
    spec: JobSpec,
    inputs: _Inputs,
    *,
    digest: str,
    home_path: Path,
    memory_limit: int,
    row_limit: int,
) -> JobResult:
    """Run a job and write ``values.json`` and ``manifest.json`` under ``home``.

    This is the only function that decides what a job means. Both transports call
    it, so the correctness and determinism gates cover the whole product.

    ``config_hash`` lets a caller that already computed the content hash (the job
    registry does) avoid reading every input file a second time.

    Raises:
        JobError: On invalid or missing inputs.
        AdmissionError: When the projected footprint exceeds the budget.
        ManifestError: When Shapley values cannot be converted to a payout.
    """
    job_id = digest[:32]
    run_dir = home_path / "runs" / job_id

    if spec.estimator == "knn":
        n_all, dim_pre, n_train_pre, n_queries_pre = _preflight_knn(spec, inputs)
        _check_admission(
            spec,
            n_rows=n_all,
            dim=dim_pre,
            n_train=n_train_pre,
            n_queries=n_queries_pre,
            n_classes=0,
            limit=memory_limit,
            max_rows=row_limit,
        )
        knn_train, knn_validation = _read_embeddings(spec, inputs)
        if knn_train.n < 1 or knn_validation.n < 1:
            raise JobError("knn jobs need at least one training and one validation row")
        _check_admission(
            spec,
            n_rows=knn_train.n + knn_validation.n,
            dim=knn_train.dim,
            n_train=knn_train.n,
            n_queries=knn_validation.n,
            n_classes=len(knn_train.label_names),
            limit=memory_limit,
            max_rows=row_limit,
        )
        batch = _knn_batch_size(
            knn_train.n, knn_validation.n, knn_train.dim, spec.query_batch_size, memory_limit
        )
        knn_result = knn_shapley(
            knn_train.vectors,
            knn_train.labels,
            knn_validation.vectors,
            knn_validation.labels,
            k=spec.k,
            query_batch_size=batch,
            max_queries=spec.max_queries,
            seed=spec.seed,
            backend=cast(KNNBackend, spec.backend),
            precision=cast(Literal["float32", "float64"], spec.precision),
            sybil_epsilon=spec.sybil_epsilon,
        )
        phi = np.asarray(knn_result.phi, dtype=np.float64)
        stderr = np.zeros(knn_train.n, dtype=np.float64)
        diagnostics: dict[str, object] = {
            "branch": knn_result.branch,
            "backend": knn_result.backend,
            "k": knn_result.k,
            "n_queries": knn_result.n_queries,
            "query_batch_size": knn_result.query_batch_size,
            "estimated_peak_bytes": knn_result.estimated_peak_bytes,
            "nu_empty": 0.0,
            "nu_full": knn_result.nu_full,
            "truncation_rate": 0.0,
            "efficiency_residual": abs(float(phi.sum()) - knn_result.nu_full),
        }
        row_ids = knn_train.row_ids
        row_hashes = knn_train.row_sha256
        data_hashes = {
            "file_sha256": inputs.data_sha256,
            "labels_sha256": inputs.labels_sha256,
        }
        run_model = "knn"
    else:
        n_all, dim_pre, n_train_pre, n_queries_pre, n_classes_pre = _preflight_tabular(spec, inputs)
        _check_admission(
            spec,
            n_rows=n_all,
            dim=dim_pre,
            n_train=n_train_pre,
            n_queries=n_queries_pre,
            n_classes=n_classes_pre,
            limit=memory_limit,
            max_rows=row_limit,
        )
        full = read_csv(
            inputs.data,
            label_column=spec.label_column or "",
            feature_columns=list(spec.feature_columns) if spec.feature_columns else None,
        )
        tabular_train, tabular_validation = train_validation_split(
            full, validation_fraction=spec.validation_fraction, seed=spec.seed
        )
        if tabular_train.n < 2:
            raise JobError("tabular jobs need at least two training rows")
        _check_admission(
            spec,
            n_rows=full.n,
            dim=full.dim,
            n_train=tabular_train.n,
            n_queries=tabular_validation.n,
            n_classes=len(full.label_names),
            limit=memory_limit,
            max_rows=row_limit,
        )
        task = TabularTask(
            features=tabular_train.features,
            labels=tabular_train.labels,
            validation_features=tabular_validation.features,
            validation_labels=tabular_validation.labels,
            model=ModelSpec.from_name(spec.model, alpha=spec.ridge_alpha),
            n_classes=len(full.label_names),
        )
        if spec.estimator == "exact":
            exact = exact_shapley(task, tabular_train.n)
            phi = np.asarray(exact.phi, dtype=np.float64)
            stderr = np.zeros(tabular_train.n, dtype=np.float64)
            diagnostics = {
                "n_subsets": exact.n_subsets,
                "nu_empty": exact.nu_empty,
                "nu_full": exact.nu_full,
                "efficiency_residual": exact.efficiency_residual,
                "truncation_rate": 0.0,
            }
        else:
            cache = (
                SqliteValueCache(
                    home_path / "cache.sqlite",
                    namespace=spec.cache_namespace(inputs.hashes()),
                )
                if spec.workers == 1
                else None
            )
            checkpoint = run_dir / "checkpoint.bin" if spec.checkpoint else None
            try:
                estimate = tmc_shapley(
                    task,
                    tabular_train.n,
                    n_permutations=spec.n_permutations,
                    seed=spec.seed,
                    truncation=Truncation(kind=cast(TruncationKind, spec.truncation), eps=spec.eps),
                    workers=spec.workers,
                    cache=cache,
                    checkpoint=checkpoint,
                    keep_samples=False,
                )
            finally:
                if cache is not None:
                    cache.close()
            phi = np.asarray(estimate.phi, dtype=np.float64)
            stderr = np.asarray(estimate.stderr, dtype=np.float64)
            diagnostics = {
                "n_permutations": estimate.n_permutations,
                "nu_empty": estimate.nu_empty,
                "nu_full": estimate.nu_full,
                "efficiency_residual": estimate.efficiency_residual,
                "truncation_rate": estimate.truncation_rate,
                "mean_prefix_fraction": estimate.mean_prefix_fraction,
                "resumed_from": estimate.resumed_from,
            }
        row_ids = tabular_train.row_ids
        row_hashes = tabular_train.row_sha256
        data_hashes = {"file_sha256": inputs.data_sha256}
        run_model = spec.model

    run_block: dict[str, object] = {
        "config_hash": digest,
        "seed": spec.seed,
        "estimator": spec.estimator,
        "truncation": spec.truncation if spec.estimator == "tmc" else "none",
        "workers": spec.workers if spec.estimator == "tmc" else 1,
        "model": run_model,
        "validation_fraction": spec.validation_fraction,
    }
    if spec.estimator == "knn":
        # Everything an independent re-execution needs. Without these the
        # verifier cannot reproduce query subsampling or the similarity dtype.
        run_block.update(
            {
                "k": spec.k,
                "max_queries": spec.max_queries,
                "backend": spec.backend,
                "precision": spec.precision,
                "sybil_epsilon": spec.sybil_epsilon,
                "query_batch_size": diagnostics["query_batch_size"],
            }
        )
    metadata: dict[str, object] = {
        "engine": _engine_metadata(),
        "run": run_block,
        "data": {"row_count": len(row_ids), **data_hashes},
        "diagnostics": diagnostics,
    }
    table = ValuesTable(
        row_ids=row_ids,
        row_sha256=row_hashes,
        phi=phi,
        stderr=stderr,
        metadata=metadata,
    )

    manifest = build_manifest(table, policy=spec.policy)
    values_path = run_dir / "values.json"
    manifest_path = run_dir / "manifest.json"
    write_values(values_path, table)
    write_manifest(manifest_path, manifest)
    write_text_atomic(run_dir / "spec.json", canonical_dumps(spec.to_dict()) + "\n")

    return JobResult(
        job_id=job_id,
        config_hash=digest,
        spec=spec,
        table=table,
        manifest=manifest,
        values_path=values_path,
        manifest_path=manifest_path,
    )


def _load_result(record: JobRecord, home: Path) -> JobResult:
    run_dir = home / "runs" / record.job_id
    values_path = run_dir / "values.json"
    manifest_path = run_dir / "manifest.json"
    spec = JobSpec.from_dict(record.spec)
    table = read_values(values_path)
    manifest = load_manifest(manifest_path)
    # Reuse must not trust artifacts just because the job row says "completed".
    verify_manifest(manifest)
    return JobResult(
        job_id=record.job_id,
        config_hash=record.config_hash,
        spec=spec,
        table=table,
        manifest=manifest,
        values_path=values_path,
        manifest_path=manifest_path,
        reused=True,
    )


def _execute_locked(
    record: JobRecord,
    spec: JobSpec,
    *,
    registry: JobStore,
    home: Path,
    max_memory_bytes: int | None,
    max_rows: int | None,
    expected_inputs: Mapping[str, str | None] | None = None,
) -> JobResult:
    """Claim, execute, and record one job. Caller holds the run-directory lock."""
    registry.mark_running(record.job_id)
    try:
        result = execute(
            spec,
            home=home,
            max_memory_bytes=max_memory_bytes,
            max_rows=max_rows,
            config_hash=record.config_hash,
            expected_inputs=expected_inputs,
        )
    except BaseException as exc:
        registry.mark_failed(record.job_id, f"{type(exc).__name__}: {exc}")
        raise
    registry.mark_succeeded(record.job_id, result.summary())
    return replace(result, job_id=record.job_id, reused=False)


def run_job(
    spec: JobSpec,
    *,
    home: str | Path | None = None,
    store: JobStore | None = None,
    max_memory_bytes: int | None = None,
    max_rows: int | None = None,
    config_hash: str | None = None,
) -> JobResult:
    """Submit, execute, and record a job, reusing a completed identical run.

    Execution is exclusive per job: a lock file in ``runs/<job_id>/`` is held for
    the duration, so the same content-addressed job cannot be executed twice at
    once. That matters because the run directory also holds the append-only TMC
    checkpoint log, which two writers would interleave into a torn record. A
    ``running`` row left behind by a killed process is still reclaimed -- the
    kernel drops the lock when the process dies, which is what makes reclaiming
    safe, and the estimator then replays the checkpoint. A database row alone
    cannot tell "crashed" from "still working"; the lock can.

    Raises:
        JobConflictError: If the job already completed, or if another process
            is currently executing it.
        JobError, AdmissionError, ManifestError: From validation or execution.
    """
    home_path = default_home() if home is None else Path(home)
    registry = JobStore(home_path) if store is None else store
    if store is not None and home is None:
        home_path = registry.home
    expected_inputs = spec.input_sha256()
    record = registry.submit(spec, config_hash=config_hash)
    if record.status == "completed":
        return _load_result(record, home_path)

    lock_path = home_path / "runs" / record.job_id / ".lock"
    try:
        with exclusive_lock(
            lock_path,
            message=(
                f"job {record.job_id} is already running in another process; "
                "wait for it to finish or use a different config to run in parallel"
            ),
        ):
            return _execute_locked(
                record,
                spec,
                registry=registry,
                home=home_path,
                max_memory_bytes=max_memory_bytes,
                max_rows=max_rows,
                expected_inputs=expected_inputs,
            )
    except LockUnavailableError as exc:
        raise JobConflictError(str(exc)) from exc


def job_spec_from_json(text: str) -> JobSpec:
    """Parse a JSON object into a validated :class:`JobSpec`."""
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise JobError(f"invalid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise JobError("job body must be a JSON object")
    return JobSpec.from_dict(cast(dict[str, object], payload))


__all__ = [
    "AdmissionError",
    "EmbeddingError",
    "Estimator",
    "IngestError",
    "JobConflictError",
    "JobError",
    "JobRecord",
    "JobResult",
    "JobSpec",
    "JobStore",
    "ManifestError",
    "ModelError",
    "default_home",
    "default_max_memory_bytes",
    "default_max_rows",
    "execute",
    "job_spec_from_json",
    "physical_memory_bytes",
    "run_job",
]
