"""Payee-level aggregation before the 10,000-bps apportionment (Item 8)."""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from dshap.manifest import (
    BPS_TOTAL,
    ManifestError,
    apportion_bps,
    build_manifest,
    canonical_bytes,
    verify_manifest,
)
from dshap.results import ValuesTable


def _table(phi, ids):
    phi = np.asarray(phi, dtype=np.float64)
    n = len(ids)
    return ValuesTable(
        row_ids=tuple(ids),
        row_sha256=tuple(hashlib.sha256(i.encode()).hexdigest() for i in ids),
        phi=phi,
        stderr=np.full(n, np.nan),
        metadata={"estimator": "exact", "k": 5, "seed": 0, "n_rows": n},
    )


def _address(i: int) -> str:
    return "0x" + f"{i:040x}"


def _rehash(manifest):
    manifest.pop("self_sha256", None)
    manifest["self_sha256"] = hashlib.sha256(canonical_bytes(manifest)).hexdigest()
    return manifest


def test_payees_sum_to_10000_over_more_than_10000_rows():
    n = 12_345
    ids = [f"row-{i:06d}" for i in range(n)]
    rng = np.random.default_rng(3)
    phi = rng.normal(size=n)
    owners = {rid: _address(i % 997) for i, rid in enumerate(ids)}
    manifest = build_manifest(_table(phi, ids), contributors=owners)
    verify_manifest(manifest)
    payees = manifest["payees"]
    assert len(payees) == 997
    assert sum(p["payout_bps"] for p in payees) == BPS_TOTAL
    assert sum(p["rows"] for p in payees) == n


def test_payee_share_is_not_zeroed_by_row_level_rounding():
    # One large row for payee 2 (phi = 10,000) against 10,000 unit rows for payee 1.
    # Payee 2 holds exactly half the total weight, so it must receive 5,000 bps
    # within one unit of rounding. Its share comes from the aggregate, not from
    # the rounding remainder of a single row.
    n = 10_001
    ids = [f"r{i:05d}" for i in range(n)]
    phi = np.full(n, 1.0)
    phi[0] = 1.0e4
    owners = {rid: _address(1) for rid in ids}
    owners[ids[0]] = _address(2)
    manifest = build_manifest(_table(phi, ids), contributors=owners)
    shares = {p["contributor"]: p["payout_bps"] for p in manifest["payees"]}
    assert abs(shares[_address(2)] - 5_000) <= 1
    assert sum(shares.values()) == BPS_TOTAL


def test_payee_block_is_absent_without_contributors():
    manifest = build_manifest(_table([1.0, 2.0], ["a", "b"]))
    assert "payees" not in manifest
    verify_manifest(manifest)


def test_tampered_payee_share_is_rejected_even_after_rehash():
    ids = ["a", "b", "c"]
    owners = {"a": _address(1), "b": _address(2), "c": _address(2)}
    manifest = build_manifest(_table([1.0, 2.0, 3.0], ids), contributors=owners)
    manifest["payees"][0]["payout_bps"] += 1
    manifest["payees"][1]["payout_bps"] -= 1
    _rehash(manifest)
    with pytest.raises(ManifestError, match="payees do not match"):
        verify_manifest(manifest)


def test_row_contributor_changed_after_build_is_rejected():
    ids = ["a", "b"]
    owners = {"a": _address(1), "b": _address(2)}
    manifest = build_manifest(_table([1.0, 2.0], ids), contributors=owners)
    manifest["rows"][0]["contributor"] = _address(9)
    _rehash(manifest)
    with pytest.raises(ManifestError, match="payees do not match"):
        verify_manifest(manifest)


def test_missing_contributor_is_refused():
    with pytest.raises(ManifestError, match="no contributor"):
        build_manifest(_table([1.0, 2.0], ["a", "b"]), contributors={"a": _address(1)})


@pytest.mark.parametrize("bad", ["0xabc", "not-an-address", "0x" + "g" * 40])
def test_malformed_contributor_address_is_refused(bad):
    with pytest.raises(ManifestError, match="20-byte address"):
        build_manifest(_table([1.0], ["a"]), contributors={"a": bad})


def test_addresses_are_normalised_to_lowercase():
    upper = "0x" + "AB" * 20
    manifest = build_manifest(_table([1.0], ["a"]), contributors={"a": upper})
    assert manifest["payees"][0]["contributor"] == upper.lower()


def test_apportionment_total_is_exact_for_many_payees():
    weights = [1.0] * 3000
    shares = apportion_bps(weights, [f"p{i:05d}" for i in range(3000)])
    assert sum(shares) == BPS_TOTAL
