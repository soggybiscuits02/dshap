"""Consumes tests/vectors/payout_vectors.json (the cross-language vectors).

The same file is read by ``crates/dshap-stylus/tests/payout_vectors.rs`` and
``contracts/test/PayoutVectors.t.sol``. Each negative case lists the consumers
that can check it in ``checked_by``; this file checks all of them.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from dshap.ingest.embeddings import read_embeddings, train_validation_split_embeddings
from dshap.jobs import JobSpec, run_job
from dshap.manifest import (
    ManifestError,
    apportion_bps,
    build_manifest,
    canonical_bytes,
    merkle_root,
    verify_manifest,
    verify_manifest_from_data,
)
from dshap.results import ValuesTable

VECTORS = Path(__file__).resolve().parent / "vectors" / "payout_vectors.json"


@pytest.fixture(scope="module")
def doc() -> dict:
    return json.loads(VECTORS.read_text(encoding="utf-8"))


def _case(doc, section, case_id):
    return next(case for case in doc[section] if case["id"] == case_id)


def test_apportion_vectors_match_python(doc):
    for case in doc["apportion"]:
        got = apportion_bps(case["scores"], case["row_ids"])
        assert got == case["expected_bps"], case["id"]
        assert sum(got) == doc["bps_total"], case["id"]


def test_merkle_vectors_match_python(doc):
    for case in doc["merkle"]:
        assert merkle_root(case["row_sha256"]) == case["root"], case["id"]


def test_bps_negative_cases_are_rejected_by_python(doc):
    for case in (c for c in doc["negative"] if c["kind"] == "bps_tampered"):
        base = _case(doc, "apportion", case["base"])
        mutated = list(base["expected_bps"])
        mutated[case["mutate"]["index"]] += case["mutate"]["delta"]
        if case["mutate"]["compensate_index"] >= 0:
            mutated[case["mutate"]["compensate_index"]] -= case["mutate"]["delta"]
        assert mutated != apportion_bps(base["scores"], base["row_ids"]), case["id"]


def test_root_negative_cases_change_the_root(doc):
    for case in (c for c in doc["negative"] if c["kind"] == "root_tampered"):
        base = _case(doc, "merkle", case["base"])
        hashes = list(base["row_sha256"])
        leaf = case["mutate"]["leaf_index"]
        hashes[leaf] = hashlib.sha256(b"tampered").hexdigest()
        assert merkle_root(hashes) != base["root"], case["id"]


# --------------------------------------------------------------- manifest-level


def _honest(tmp_path):
    rng = np.random.default_rng(20261211)
    vectors = rng.normal(size=(40, 3))
    labels = (vectors[:, 0] > 0).astype(np.int64)
    vec_path, lab_path = tmp_path / "vectors.npy", tmp_path / "labels.npy"
    np.save(vec_path, vectors)
    np.save(lab_path, labels)
    spec = JobSpec.from_dict(
        {
            "estimator": "knn",
            "data": str(vec_path),
            "labels": str(lab_path),
            "k": 3,
            "validation_fraction": 0.25,
            "seed": 7,
        }
    )
    return run_job(spec, home=tmp_path / "state"), vec_path, lab_path


def _train(vec_path, lab_path):
    emb = read_embeddings(vec_path, lab_path)
    return train_validation_split_embeddings(emb, validation_fraction=0.25, seed=7)


def _row_bytes(train):
    return [
        train.label_names[int(train.labels[i])].encode("utf-8")
        + b"\x00"
        + np.ascontiguousarray(train.vectors[i], dtype="<f8").tobytes()
        for i in range(len(train.labels))
    ]


def _verify_with(manifest, train, validation, **kwargs):
    return verify_manifest_from_data(
        manifest,
        train.vectors,
        train.labels,
        validation.vectors,
        validation.labels,
        train_row_ids=train.row_ids,
        **kwargs,
    )


def _rehash(manifest):
    manifest.pop("self_sha256", None)
    manifest["self_sha256"] = hashlib.sha256(canonical_bytes(manifest)).hexdigest()
    return manifest


def test_honest_manifest_passes_all_checks(tmp_path):
    result, vec_path, lab_path = _honest(tmp_path)
    train, validation = _train(vec_path, lab_path)
    report = _verify_with(result.manifest, train, validation, row_bytes=_row_bytes(train))
    assert report.max_bps_delta == 0


def test_negative_row_bytes_flipped_is_rejected(tmp_path, doc):
    assert _case(doc, "negative", "row_bytes_flipped")["checked_by"] == ["python"]
    result, vec_path, lab_path = _honest(tmp_path)
    train, validation = _train(vec_path, lab_path)
    chunks = _row_bytes(train)
    flipped = bytearray(chunks[0])
    flipped[-1] ^= 0x01
    chunks[0] = bytes(flipped)
    with pytest.raises(ManifestError, match="content hash differs"):
        _verify_with(result.manifest, train, validation, row_bytes=chunks)


def test_negative_payee_share_moved_is_rejected(tmp_path, doc):
    assert _case(doc, "negative", "payee_share_moved")["checked_by"] == ["python"]
    result, vec_path, lab_path = _honest(tmp_path)
    train, validation = _train(vec_path, lab_path)
    owners = {row_id: f"0x{(i % 3 + 1):040x}" for i, row_id in enumerate(result.table.row_ids)}
    table: ValuesTable = result.table
    manifest = build_manifest(table, policy=result.manifest["policy"], contributors=owners)
    verify_manifest(manifest)
    _verify_with(manifest, train, validation)  # honest: passes

    tampered = json.loads(json.dumps(manifest))
    tampered["payees"][0]["payout_bps"] += 1
    tampered["payees"][1]["payout_bps"] -= 1
    _rehash(tampered)
    with pytest.raises(ManifestError, match="payees do not match"):
        _verify_with(tampered, train, validation)


def test_negative_phi_forged_and_rehashed_is_rejected(tmp_path, doc):
    assert _case(doc, "negative", "phi_forged_and_rehashed")["checked_by"] == ["python"]
    result, vec_path, lab_path = _honest(tmp_path)
    train, validation = _train(vec_path, lab_path)
    phi = np.asarray(result.table.phi, dtype=np.float64).copy()
    phi[0] += 0.05
    forged_table = ValuesTable(
        row_ids=result.table.row_ids,
        row_sha256=result.table.row_sha256,
        phi=phi,
        stderr=result.table.stderr,
        metadata=result.table.metadata,
    )
    forged = build_manifest(forged_table, policy=result.manifest["policy"])
    verify_manifest(forged)  # internally consistent: passes the internal check
    with pytest.raises(ManifestError, match="phi mismatch"):
        _verify_with(forged, train, validation)
