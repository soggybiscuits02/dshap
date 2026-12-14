"""Independent re-execution: a manifest is checked against its raw inputs, not only itself."""

from __future__ import annotations

import numpy as np
import pytest

from dshap.jobs import JobSpec, run_job
from dshap.manifest import ManifestError, build_manifest, verify_manifest
from dshap.results import ValuesTable
from dshap.verify import verify_knn_files


def _knn_spec(vectors, labels, **overrides):
    payload = {
        "estimator": "knn",
        "data": str(vectors),
        "labels": str(labels),
        "k": 3,
        "validation_fraction": 0.25,
        "seed": 3,
    }
    payload.update(overrides)
    return JobSpec.from_dict(payload)


@pytest.fixture
def honest(make_embeddings, tmp_path):
    vectors, labels = make_embeddings(n=40)
    result = run_job(_knn_spec(vectors, labels), home=tmp_path / "state")
    return result, vectors, labels


def _rebuild_with_phi(result, phi):
    """A manifest that is internally consistent but carries different values."""
    table = result.table
    tampered = ValuesTable(
        row_ids=table.row_ids,
        row_sha256=table.row_sha256,
        phi=np.asarray(phi, dtype=np.float64),
        stderr=table.stderr,
        metadata=table.metadata,
    )
    return build_manifest(tampered, policy=result.manifest["policy"])


def test_honest_manifest_passes_both_checks(honest):
    result, vectors, labels = honest
    verify_manifest(result.manifest)
    report = verify_knn_files(result.manifest, vectors, labels)
    assert report.n_rows == result.table.n
    assert report.row_hashes_checked
    assert report.max_abs_phi_error < 1e-9
    assert report.max_bps_delta == 0


def test_internally_consistent_but_wrong_phi_passes_internal_and_fails_recompute(honest):
    result, vectors, labels = honest
    phi = np.asarray(result.table.phi, dtype=np.float64).copy()
    phi[0] += 0.05
    forged = _rebuild_with_phi(result, phi)
    verify_manifest(forged)  # the self-hash and bps are consistent: the forgery passes this
    with pytest.raises(ManifestError, match="phi mismatch"):
        verify_knn_files(forged, vectors, labels)


def test_changed_raw_bytes_are_rejected_before_recompute(honest):
    result, vectors, labels = honest
    data = np.load(vectors)
    data[0, 0] += 1.0
    np.save(vectors, data)
    with pytest.raises(ManifestError, match="file_sha256 mismatch"):
        verify_knn_files(result.manifest, vectors, labels)


def test_forged_row_hash_is_caught_against_the_data(honest):
    result, vectors, labels = honest
    hashes = list(result.table.row_sha256)
    hashes[0] = "0" * 64
    forged_table = ValuesTable(
        row_ids=result.table.row_ids,
        row_sha256=tuple(hashes),
        phi=result.table.phi,
        stderr=result.table.stderr,
        metadata=result.table.metadata,
    )
    forged = build_manifest(forged_table, policy=result.manifest["policy"])
    verify_manifest(forged)
    with pytest.raises(ManifestError, match="content hash differs"):
        verify_knn_files(forged, vectors, labels)


def test_manifest_without_reexecution_metadata_is_refused(honest):
    result, vectors, labels = honest
    legacy = dict(result.manifest)
    run = dict(legacy["run"])
    run.pop("k")
    legacy["run"] = run
    legacy.pop("self_sha256")
    from dshap.manifest import _sha256_hex, canonical_bytes

    legacy["self_sha256"] = _sha256_hex(canonical_bytes(legacy))
    with pytest.raises(ManifestError, match="predates re-execution metadata"):
        verify_knn_files(legacy, vectors, labels)


def test_exact_estimator_manifests_are_not_claimed_as_reexecutable(make_csv, tmp_path):
    path = make_csv(n=12)
    result = run_job(
        JobSpec.from_dict(
            {
                "estimator": "exact",
                "data": str(path),
                "label_column": "label",
                "model": "ridge",
                "validation_fraction": 0.25,
                "seed": 1,
            }
        ),
        home=tmp_path / "state",
    )
    with pytest.raises(ManifestError, match="knn manifests only"):
        verify_knn_files(result.manifest, path, path)


def _row_bytes_for(train):
    """The exact bytes the producer hashes: label name, NUL, little-endian float64 vector."""
    return [
        train.label_names[int(train.labels[i])].encode("utf-8")
        + b"\x00"
        + np.ascontiguousarray(train.vectors[i], dtype="<f8").tobytes()
        for i in range(len(train.labels))
    ]


def test_row_bytes_bind_the_dataset_root_to_raw_data(honest):
    from dshap.ingest import read_embeddings
    from dshap.ingest.embeddings import train_validation_split_embeddings
    from dshap.manifest import verify_manifest_from_data

    result, vectors, labels = honest
    emb = read_embeddings(vectors, labels)
    train, validation = train_validation_split_embeddings(emb, validation_fraction=0.25, seed=3)
    report = verify_manifest_from_data(
        result.manifest,
        train.vectors,
        train.labels,
        validation.vectors,
        validation.labels,
        train_row_ids=train.row_ids,
        row_bytes=_row_bytes_for(train),
    )
    assert report.row_hashes_checked
    assert report.max_bps_delta == 0


def test_row_bytes_with_altered_content_fail_the_dataset_root(honest):
    from dshap.ingest import read_embeddings
    from dshap.ingest.embeddings import train_validation_split_embeddings
    from dshap.manifest import verify_manifest_from_data

    result, vectors, labels = honest
    emb = read_embeddings(vectors, labels)
    train, validation = train_validation_split_embeddings(emb, validation_fraction=0.25, seed=3)
    chunks = _row_bytes_for(train)
    chunks[0] = chunks[0] + b"\x00"
    with pytest.raises(ManifestError, match="content hash differs"):
        verify_manifest_from_data(
            result.manifest,
            train.vectors,
            train.labels,
            validation.vectors,
            validation.labels,
            train_row_ids=train.row_ids,
            row_bytes=chunks,
        )


def test_row_bytes_and_precomputed_hashes_are_mutually_exclusive(honest):
    from dshap.manifest import verify_manifest_from_data

    result, vectors, labels = honest
    from dshap.ingest import read_embeddings
    from dshap.ingest.embeddings import train_validation_split_embeddings

    emb = read_embeddings(vectors, labels)
    train, validation = train_validation_split_embeddings(emb, validation_fraction=0.25, seed=3)
    with pytest.raises(ManifestError, match="not both"):
        verify_manifest_from_data(
            result.manifest,
            train.vectors,
            train.labels,
            validation.vectors,
            validation.labels,
            train_row_ids=train.row_ids,
            train_row_sha256=train.row_sha256,
            row_bytes=_row_bytes_for(train),
        )
