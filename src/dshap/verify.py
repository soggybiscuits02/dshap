"""Independent re-execution of a kNN manifest from the raw files it was built from.

:func:`dshap.manifest.verify_manifest` checks that a manifest is internally
consistent. This module adds the step that makes the valuation checkable by a
party who did not run the job: it hashes the raw inputs, re-reads them, repeats
the job's train/validation split, and re-runs the valuation.

Trust that remains after a successful call: the raw files you pass in are the
dataset the payee cares about (this module proves they match the manifest, not
that they are the right dataset), and the installed ``dshap`` build computes
the same kernel as the producer's, to the tolerances documented on
:func:`dshap.manifest.verify_manifest_from_data`.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from dshap.ingest import file_sha256, read_embeddings
from dshap.ingest.embeddings import train_validation_split_embeddings
from dshap.manifest import DataVerification, ManifestError, verify_manifest_from_data


def verify_knn_files(
    manifest: Mapping[str, object],
    vectors_path: str | Path,
    labels_path: str | Path,
    *,
    rtol: float = 1e-6,
    atol: float = 1e-7,
    bps_tolerance: int = 0,
) -> DataVerification:
    """Verify a kNN manifest against the raw ``.npy`` and label files.

    Raises:
        ManifestError: If a file hash differs from the manifest, or if any
            recomputed value diverges. The message names the first failure.
    """
    data_block = manifest.get("data")
    run = manifest.get("run")
    if not isinstance(data_block, Mapping) or not isinstance(run, Mapping):
        raise ManifestError("manifest is missing its data or run block")
    if run.get("estimator") != "knn":
        raise ManifestError(
            "independent re-execution supports knn manifests only; "
            f"got estimator {run.get('estimator')!r}"
        )
    for key, path in (("file_sha256", vectors_path), ("labels_sha256", labels_path)):
        recorded = data_block.get(key)
        if not isinstance(recorded, str):
            raise ManifestError(f"manifest data.{key} is missing; cannot bind the raw file")
        actual = file_sha256(Path(path))
        if actual != recorded:
            raise ManifestError(f"{key} mismatch for {path}: manifest {recorded}, file {actual}")

    embeddings = read_embeddings(Path(vectors_path), Path(labels_path))
    train, validation = train_validation_split_embeddings(
        embeddings,
        validation_fraction=float(run["validation_fraction"]),
        seed=int(run["seed"]),
    )
    return verify_manifest_from_data(
        manifest,
        train.vectors,
        train.labels,
        validation.vectors,
        validation.labels,
        train_row_ids=train.row_ids,
        train_row_sha256=train.row_sha256,
        rtol=rtol,
        atol=atol,
        bps_tolerance=bps_tolerance,
    )
