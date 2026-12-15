"""Tamper and challenge: what the offline checks catch, and what they cannot.

A payee receives a manifest and wants to know whether the numbers in it are
correct. This script runs three forgeries against an honest kNN-Shapley
manifest and shows which check catches each one:

    1. ``verify_manifest`` checks internal consistency only. A producer who
       tampers and then recomputes every hash passes it.
    2. ``verify_manifest_from_data`` re-runs the valuation from the raw inputs.
       It catches a forged value, a changed row, and a changed payee split.

For each failure it prints the evidence a challenger would submit. The on-chain
step (``DatasetRegistry.challengeDataset`` and ``resolveChallenge``) is described
in ``docs/SECURITY.md`` section 11. This script does not submit a transaction.

The data is synthetic (seeded Gaussian embeddings). This is a verification demo,
not a benchmark, and nothing here measures ML quality.

    python examples/tamper_and_challenge_demo.py
"""

from __future__ import annotations

import hashlib
import json
import tempfile
from collections.abc import Callable
from pathlib import Path

import numpy as np

from dshap.ingest.embeddings import (
    EmbeddingData,
    read_embeddings,
    train_validation_split_embeddings,
)
from dshap.jobs import JobSpec, run_job
from dshap.manifest import (
    ManifestError,
    build_manifest,
    canonical_bytes,
    verify_manifest,
    verify_manifest_from_data,
)
from dshap.results import ValuesTable

SEED = 20261211
SPLIT_SEED = 7
OWNERS = 4


def _rehash(manifest: dict[str, object]) -> dict[str, object]:
    manifest.pop("self_sha256", None)
    manifest["self_sha256"] = hashlib.sha256(canonical_bytes(manifest)).hexdigest()
    return manifest


def _row_bytes(train: EmbeddingData) -> list[bytes]:
    """The exact bytes the producer hashed for each training row."""
    return [
        train.label_names[int(train.labels[i])].encode("utf-8")
        + b"\x00"
        + np.ascontiguousarray(train.vectors[i], dtype="<f8").tobytes()
        for i in range(len(train.labels))
    ]


def _report(title: str, check: Callable[[], None]) -> None:
    try:
        check()
    except ManifestError as error:
        print(f"  REJECTED  {title}\n            evidence: {error}")
    else:
        print(f"  ACCEPTED  {title}")


def main() -> None:
    work = Path(tempfile.mkdtemp(prefix="dshap-tamper-"))
    rng = np.random.default_rng(SEED)
    vectors = rng.normal(size=(60, 4))
    labels = (vectors[:, 0] + 0.5 * vectors[:, 1] > 0).astype(np.int64)
    vec_path, lab_path = work / "vectors.npy", work / "labels.npy"
    np.save(vec_path, vectors)
    np.save(lab_path, labels)

    spec = JobSpec.from_dict(
        {
            "estimator": "knn",
            "data": str(vec_path),
            "labels": str(lab_path),
            "k": 3,
            "validation_fraction": 0.25,
            "seed": SPLIT_SEED,
        }
    )
    result = run_job(spec, home=work / "state")
    emb = read_embeddings(vec_path, lab_path)
    train, validation = train_validation_split_embeddings(
        emb, validation_fraction=0.25, seed=SPLIT_SEED
    )
    owners = {rid: f"0x{(i % OWNERS) + 1:040x}" for i, rid in enumerate(result.table.row_ids)}
    honest = build_manifest(result.table, policy=result.manifest["policy"], contributors=owners)
    first_row = result.table.row_ids[0]

    def check(manifest: dict[str, object], row_bytes: list[bytes] | None = None) -> None:
        verify_manifest_from_data(
            manifest,
            train.vectors,
            train.labels,
            validation.vectors,
            validation.labels,
            train_row_ids=train.row_ids,
            row_bytes=row_bytes,
        )

    print("Honest manifest")
    verify_manifest(honest)
    check(honest, _row_bytes(train))
    print("  ACCEPTED  internal consistency and re-execution from raw data\n")

    print("Forgery 1: a value is changed, then every hash is recomputed")
    phi = np.asarray(result.table.phi, dtype=np.float64).copy()
    phi[0] += 0.05
    forged_table = ValuesTable(
        row_ids=result.table.row_ids,
        row_sha256=result.table.row_sha256,
        phi=phi,
        stderr=result.table.stderr,
        metadata=result.table.metadata,
    )
    forged = build_manifest(forged_table, policy=result.manifest["policy"], contributors=owners)
    _report("verify_manifest (internal)", lambda: verify_manifest(forged))
    _report("verify_manifest_from_data", lambda: check(forged))
    print(f"            challenge: row {first_row}, claimed phi {float(phi[0]):.6f}\n")

    print("Forgery 2: one training row's bytes are altered")
    chunks = _row_bytes(train)
    altered = bytearray(chunks[0])
    altered[-1] ^= 0x01
    chunks[0] = bytes(altered)
    _report("verify_manifest_from_data with altered row bytes", lambda: check(honest, chunks))
    print(f"            challenge: row {first_row}, bytes do not hash to the committed row\n")

    print("Forgery 3: 1 bps moved between two payees, then rehashed")
    payees = json.loads(json.dumps(honest))
    payees["payees"][0]["payout_bps"] += 1
    payees["payees"][1]["payout_bps"] -= 1
    _rehash(payees)
    _report("verify_manifest (internal)", lambda: verify_manifest(payees))
    _report("verify_manifest_from_data", lambda: check(payees))
    print("            challenge: payee split does not match the re-derived split\n")

    print(
        "Limit: none of these checks shows that the raw data is the right dataset, or\n"
        "that the installed dshap build is the one the producer claims. See docs/SECURITY.md."
    )


if __name__ == "__main__":
    main()
