"""Tests for the Bittensor validator hook (examples/bittensor_validator_hook.py).

Covers the four regressions found when running the hook against real data:

1. Hook must run out of the box (no argument-order crash).
2. Multi-row miner datasets mapped to miner_uid (not one vector per miner).
3. Timestamp-ordered first-seen dedup: clones within sybil_epsilon get 0 bps;
   the original miner keeps 100%.
4. Label-consistency check zeroes mislabeled/spam rows.
5. Provenance: a miner whose file hash doesn't match committed_root is slashed.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Make the examples directory importable for the hook under test.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "examples"))

import numpy as np
import pytest

# This module drives the compiled kernel end to end, and so does the hook under
# test. A source checkout that has not run `maturin develop` must skip these
# tests rather than fail collection -- otherwise a plain `pytest` in a fresh
# clone looks broken. CI builds the wheel first, so the guard never fires there.
try:  # pragma: no cover - the extension is always present in CI
    import dshap_python as dshap
    from bittensor_validator_hook import DshapBittensorScorer, MinerSubmission
except ImportError:  # pragma: no cover - exercised by a plain source checkout
    dshap = None
    DshapBittensorScorer = None
    MinerSubmission = None
    _EXTENSION_MISSING = True
else:
    _EXTENSION_MISSING = False

pytestmark = pytest.mark.skipif(
    _EXTENSION_MISSING,
    reason="compiled dshap_python extension not installed; run `maturin develop`",
)


def _write_jsonl(path: Path, rows: list[str]) -> None:
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def _compute_shard_root(path: Path) -> str:
    root, _count = dshap.streaming_ingest(
        str(path), records_per_chunk=10_000, solidity_compatible=True
    )
    return root


def _make_submission(
    tmp: Path,
    uid: int,
    timestamp: int,
    embeddings: np.ndarray,
    labels: np.ndarray,
    corrupt_root: bool = False,
) -> MinerSubmission:
    path = tmp / f"miner_{uid}.jsonl"
    _write_jsonl(
        path,
        [
            json.dumps({"emb": e.tolist(), "lbl": int(label)})
            for e, label in zip(embeddings, labels, strict=True)
        ],
    )
    root = _compute_shard_root(path)
    if corrupt_root:
        root = "0x" + "ff" * 32  # guaranteed mismatch
    return MinerSubmission(
        uid=uid,
        file_path=path,
        committed_root=root,
        commitment_timestamp=timestamp,
        embeddings=embeddings,
        labels=labels,
    )


# -----------------------------------------------------------------------
# Test 1: honest miner keeps 100%; clones get 0 (first-seen winner-take-all)
# -----------------------------------------------------------------------


def test_clones_receive_zero_bps(tmp_path):
    rng = np.random.default_rng(42)
    dim = 8
    n_val = 50

    x_val = rng.standard_normal((n_val, dim)).astype(np.float64)
    y_val = rng.integers(0, 3, size=n_val).astype(np.int64)

    # Honest miner: timestamp 100 (earliest -> first-seen priority)
    honest_emb = rng.standard_normal((5, dim)).astype(np.float64)
    honest_lbl = rng.integers(0, 3, size=5).astype(np.int64)
    _write_jsonl(
        tmp_path / "honest.jsonl",
        [
            json.dumps({"emb": e.tolist(), "lbl": int(label)})
            for e, label in zip(honest_emb, honest_lbl, strict=True)
        ],
    )
    honest_root = _compute_shard_root(tmp_path / "honest.jsonl")

    # 5 clone miners: exact copies, later timestamps
    clones = []
    for i in range(5):
        clones.append(
            _make_submission(
                tmp_path,
                uid=100 + i,
                timestamp=200 + i,
                embeddings=honest_emb.copy(),
                labels=honest_lbl.copy(),
            )
        )

    honest_sub = MinerSubmission(
        uid=0,
        file_path=tmp_path / "honest.jsonl",
        committed_root=honest_root,
        commitment_timestamp=100,
        embeddings=honest_emb,
        labels=honest_lbl,
    )

    scorer = DshapBittensorScorer(k_neighbors=5, sybil_epsilon=0.15)
    result = scorer.score_submissions(
        [honest_sub, *clones], x_val, y_val
    )

    # Honest miner gets all the weight
    assert result.basis_points[0] > 0, "honest miner must receive positive bps"
    for i in range(5):
        assert result.basis_points[100 + i] == 0, f"clone {i} must receive 0 bps"
    assert sum(result.basis_points.values()) == 10_000
    assert result.duplicate_rows_zeroed == 25  # 5 clones × 5 rows each


# -----------------------------------------------------------------------
# Test 2: provenance mismatch -> slashed to 0
# -----------------------------------------------------------------------


def test_provenance_mismatch_slashed(tmp_path):
    rng = np.random.default_rng(1)
    dim = 4
    n_val = 20

    x_val = rng.standard_normal((n_val, dim)).astype(np.float64)
    y_val = rng.integers(0, 2, size=n_val).astype(np.int64)

    emb = rng.standard_normal((3, dim)).astype(np.float64)
    lbl = rng.integers(0, 2, size=3).astype(np.int64)

    # Corrupt committed root -> slash
    bad = _make_submission(
        tmp_path, uid=5, timestamp=10, embeddings=emb, labels=lbl,
        corrupt_root=True,
    )
    # Good root -> no slash
    good_root = _compute_shard_root(tmp_path / "miner_5.jsonl")
    good = _make_submission(
        tmp_path, uid=6, timestamp=10, embeddings=emb, labels=lbl,
    )
    # Override good's committed_root to actually match
    good = MinerSubmission(
        uid=6, file_path=good.file_path, committed_root=good_root,
        commitment_timestamp=10, embeddings=emb, labels=lbl,
    )

    scorer = DshapBittensorScorer(k_neighbors=3, sybil_epsilon=0.1)
    result = scorer.score_submissions([bad, good], x_val, y_val)

    assert 5 in result.slashed_uids, "bad root miner must be slashed"
    assert 6 not in result.slashed_uids, "good root miner must not be slashed"
    assert result.basis_points[5] == 0, "slashed miner gets 0 bps"
    assert result.basis_points[6] > 0, "honest miner gets positive bps"


# -----------------------------------------------------------------------
# Test 3: label-consistency check zeroes mislabeled rows
# -----------------------------------------------------------------------


def test_label_consistency_zeroes_mislabeled(tmp_path):
    rng = np.random.default_rng(3)
    dim = 4

    # Well-separated clusters: label 0 near origin, label 1 far away
    x_val = np.vstack([
        rng.normal(0, 0.1, size=(15, dim)),
        rng.normal(5, 0.1, size=(15, dim)),
    ]).astype(np.float64)
    y_val = np.array([0] * 15 + [1] * 15, dtype=np.int64)

    # Honest row: label 0, near origin (consistent with val cluster 0)
    good_emb = rng.normal(0, 0.1, size=(1, dim)).astype(np.float64)
    good_lbl = np.array([0], dtype=np.int64)

    # Mislabeled row: label 1 but near origin (should be flagged)
    bad_emb = rng.normal(0, 0.1, size=(1, dim)).astype(np.float64)
    bad_lbl = np.array([1], dtype=np.int64)

    _write_jsonl(
        tmp_path / "good.jsonl",
        [
            json.dumps({"emb": e.tolist(), "lbl": int(label)})
            for e, label in zip(good_emb, good_lbl, strict=True)
        ],
    )
    good_root = _compute_shard_root(tmp_path / "good.jsonl")

    _write_jsonl(
        tmp_path / "bad.jsonl",
        [
            json.dumps({"emb": e.tolist(), "lbl": int(label)})
            for e, label in zip(bad_emb, bad_lbl, strict=True)
        ],
    )
    bad_root = _compute_shard_root(tmp_path / "bad.jsonl")

    good_sub = MinerSubmission(
        uid=0, file_path=tmp_path / "good.jsonl", committed_root=good_root,
        commitment_timestamp=10, embeddings=good_emb, labels=good_lbl,
    )
    bad_sub = MinerSubmission(
        uid=1, file_path=tmp_path / "bad.jsonl", committed_root=bad_root,
        commitment_timestamp=10, embeddings=bad_emb, labels=bad_lbl,
    )

    scorer = DshapBittensorScorer(
        k_neighbors=5, sybil_epsilon=0.0, require_label_consensus=True
    )
    result = scorer.score_submissions([good_sub, bad_sub], x_val, y_val)

    assert result.mislabeled_rows_zeroed >= 1, "mislabeled row should be zeroed"
    assert result.basis_points[1] == 0, "mislabeled miner gets 0 bps"


# -----------------------------------------------------------------------
# Test 4: output contracts (weights sum to 1, bps sum to 10,000)
# -----------------------------------------------------------------------


def test_output_contracts(tmp_path):
    rng = np.random.default_rng(99)
    dim = 6
    n_val = 40

    x_val = rng.standard_normal((n_val, dim)).astype(np.float64)
    y_val = rng.integers(0, 3, size=n_val).astype(np.int64)

    submissions = []
    for uid in range(4):
        emb = rng.standard_normal((3, dim)).astype(np.float64)
        lbl = rng.integers(0, 3, size=3).astype(np.int64)
        path = tmp_path / f"m{uid}.jsonl"
        _write_jsonl(
            path,
            [
                json.dumps({"emb": e.tolist(), "lbl": int(label)})
                for e, label in zip(emb, lbl, strict=True)
            ],
        )
        root = _compute_shard_root(path)
        submissions.append(
            MinerSubmission(
                uid=uid, file_path=path, committed_root=root,
                commitment_timestamp=uid, embeddings=emb, labels=lbl,
            )
        )

    scorer = DshapBittensorScorer(k_neighbors=5, sybil_epsilon=0.1)
    result = scorer.score_submissions(submissions, x_val, y_val)

    assert len(result.uids) == 4
    assert len(result.weights) == 4
    assert abs(sum(result.weights) - 1.0) < 1e-9, "weights must sum to 1"
    assert sum(result.basis_points.values()) == 10_000, "bps must sum to 10,000"
    assert all(0 <= w <= 1 for w in result.weights)
    assert all(0 <= b <= 10_000 for b in result.basis_points.values())


# -----------------------------------------------------------------------
# Test 5: empty submission list
# -----------------------------------------------------------------------


def test_empty_submissions():
    scorer = DshapBittensorScorer()
    x_val = np.zeros((5, 4), dtype=np.float64)
    y_val = np.zeros(5, dtype=np.int64)
    result = scorer.score_submissions([], x_val, y_val)
    assert result.uids == []
    assert result.weights == []
    assert result.basis_points == {}
    assert result.slashed_uids == []
