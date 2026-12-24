"""Regression tests for three reported defects.

1. float32 on offset coordinates (lat/lon) lost accuracy before centring.
2. Deduplicated clones were paid under the default `shift` policy.
3. `value knn` had no precision or dedup option, and re-execution ignored them.
"""

from __future__ import annotations

import json

import numpy as np

from dshap.cli import main
from dshap.jobs import JobSpec
from dshap.knn import knn_shapley
from dshap.manifest import build_manifest
from dshap.results import ValuesTable


def _offset_coordinates(seed: int = 0):
    """Lat/lon-like data: a large offset with a small spread between neighbours."""
    rng = np.random.default_rng(seed)
    offset = np.array([40.7, -74.0])
    x = offset + rng.normal(0.0, 0.01, size=(2000, 2))
    q = offset + rng.normal(0.0, 0.01, size=(200, 2))
    y = (x[:, 0] > offset[0]).astype(np.int64)
    yq = (q[:, 0] > offset[0]).astype(np.int64)
    return x, y, q, yq


def test_float32_is_accurate_on_offset_coordinates():
    x, y, q, yq = _offset_coordinates()
    reference = knn_shapley(x, y, q, yq, k=5, precision="float64").phi
    default = knn_shapley(x, y, q, yq, k=5).phi
    rel_err = np.max(np.abs(default - reference)) / np.max(np.abs(reference))
    top_ref = set(np.argsort(-reference)[:20])
    top_default = set(np.argsort(-default)[:20])
    assert rel_err < 1e-4
    assert top_ref == top_default


def test_translation_does_not_change_exact_values():
    x, y, q, yq = _offset_coordinates(seed=3)
    shift = np.array([1000.0, -250.0])
    base = knn_shapley(x, y, q, yq, k=5, precision="float64").phi
    moved = knn_shapley(x + shift, y, q + shift, yq, k=5, precision="float64").phi
    np.testing.assert_allclose(moved, base, rtol=0, atol=1e-10)


def test_dedup_clones_get_zero_payout_under_default_policy():
    rng = np.random.default_rng(5)
    base = rng.normal(size=(40, 3))
    clones = np.repeat(base[:1], 25, axis=0)  # 25 exact copies of one row
    x = np.vstack([base, clones])
    y = (x[:, 0] > 0).astype(np.int64)
    q = rng.normal(size=(30, 3))
    yq = (q[:, 0] > 0).astype(np.int64)
    phi = knn_shapley(x, y, q, yq, k=3, sybil_epsilon=0.0).phi
    clone_phi = phi[40:]
    assert np.all(clone_phi == 0.0)

    ids = [f"row-{i:03d}" for i in range(x.shape[0])]
    table = ValuesTable(
        row_ids=tuple(ids),
        row_sha256=tuple(f"{i:064x}" for i in range(x.shape[0])),
        phi=phi,
        stderr=np.zeros_like(phi),
        metadata={
            "run": {"config_hash": "t", "seed": 0, "estimator": "knn"},
            "data": {"row_count": x.shape[0]},
            "diagnostics": {},
        },
    )
    manifest = build_manifest(table)  # default policy
    assert manifest["policy"] == "clamp"
    bps = {row["row_id"]: row["payout_bps"] for row in manifest["rows"]}
    assert all(bps[ids[40 + i]] == 0 for i in range(25))


def test_default_policy_is_clamp_everywhere():
    assert JobSpec(estimator="knn", data="x.npy", labels="y.npy").policy == "clamp"
    assert JobSpec.from_dict({"estimator": "knn", "data": "x.npy", "labels": "y.npy"}).policy == (
        "clamp"
    )


def test_cli_knn_records_precision_and_dedup_and_reverifies(tmp_path, capsys):
    rng = np.random.default_rng(9)
    vectors = rng.normal(size=(30, 3))
    vectors[10:13] = vectors[9]  # exact duplicates
    labels = (vectors[:, 0] > 0).astype(np.int64)
    vec_path, lab_path = tmp_path / "v.npy", tmp_path / "l.npy"
    np.save(vec_path, vectors)
    np.save(lab_path, labels)
    manifest_path = tmp_path / "m.json"
    code = main(
        [
            "--home",
            str(tmp_path / "state"),
            "value",
            "knn",
            "--data",
            str(vec_path),
            "--labels",
            str(lab_path),
            "--k",
            "3",
            "--precision",
            "float64",
            "--sybil-epsilon",
            "0",
            "--manifest",
            str(manifest_path),
        ]
    )
    assert code == 0
    run = json.loads(manifest_path.read_text())["run"]
    assert run["precision"] == "float64"
    assert run["sybil_epsilon"] == 0.0
    capsys.readouterr()
    code = main(
        [
            "manifest",
            "verify",
            "--manifest",
            str(manifest_path),
            "--embeddings",
            str(vec_path),
            "--labels",
            str(lab_path),
        ]
    )
    assert code == 0
