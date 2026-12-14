"""Generate tests/vectors/payout_vectors.json, the cross-language test vectors.

The expected values come from exact integer arithmetic (no floats), so the file
does not depend on any one language's rounding. Ties in the largest-remainder
step go to the lower index. Row ids are ``row-%06d``, so index order and
row-id order agree, which keeps the Python implementation (ties by row_id) on
the same rule as the Rust one (ties by index).

Run from the repository root:

    python scripts/make_payout_vectors.py

The output is committed. CI regenerates nothing; it only reads the file.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from dshap.manifest import merkle_root

BPS = 10_000
OUT = Path(__file__).resolve().parent.parent / "tests" / "vectors" / "payout_vectors.json"


def hamilton_exact(scores: list[int], target: int = BPS) -> list[int]:
    """Largest-remainder apportionment in exact integers, ties to the lower index."""
    total = sum(scores)
    if total == 0:
        raise ValueError("zero total")
    raw = [s * target // total for s in scores]
    rem = [(s * target) % total for s in scores]
    dust = target - sum(raw)
    order = sorted(range(len(scores)), key=lambda i: (-rem[i], i))
    for i in order[:dust]:
        raw[i] += 1
    assert sum(raw) == target
    return raw


def row_ids(n: int) -> list[str]:
    return [f"row-{i:06d}" for i in range(n)]


def apportion_case(case_id: str, scores: list[int]) -> dict[str, object]:
    return {
        "id": case_id,
        "scores": scores,
        "row_ids": row_ids(len(scores)),
        "expected_bps": hamilton_exact(scores),
    }


def merkle_case(case_id: str, n: int) -> dict[str, object]:
    hashes = [hashlib.sha256(f"row-{i}".encode()).hexdigest() for i in range(n)]
    return {"id": case_id, "row_sha256": hashes, "root": merkle_root(hashes)}


def main() -> None:
    apportion = [
        apportion_case("equal_three_ties", [1, 1, 1]),
        apportion_case("six_mixed", [7, 11, 13, 17, 19, 23]),
        apportion_case("zeros_interleaved", [0, 5, 0, 7, 0]),
        apportion_case("one_dominant", [1_000_000, 1, 2]),
        apportion_case("exact_quarters", [1, 1, 1, 1]),
        apportion_case("over_10000_rows", [1] * 10_000 + [5]),
    ]
    merkle = [merkle_case(f"n{n}", n) for n in (0, 1, 2, 3, 5, 8)]
    negative = [
        {
            "id": "bps_one_unit_moved",
            "kind": "bps_tampered",
            "base": "six_mixed",
            "mutate": {"index": 0, "delta": 1, "compensate_index": 1},
            "checked_by": ["python", "rust", "forge"],
        },
        {
            "id": "bps_sum_off_by_one",
            "kind": "bps_tampered",
            "base": "equal_three_ties",
            "mutate": {"index": 0, "delta": 1, "compensate_index": -1},
            "checked_by": ["python", "rust", "forge"],
        },
        {
            "id": "root_one_leaf_changed",
            "kind": "root_tampered",
            "base": "n3",
            "mutate": {"leaf_index": 1},
            "checked_by": ["python", "rust"],
        },
        # Manifest-level cases. Each needs a full built manifest, so only pytest checks them.
        {
            "id": "row_bytes_flipped",
            "kind": "row_bytes_tampered",
            "checked_by": ["python"],
        },
        {
            "id": "payee_share_moved",
            "kind": "payee_tampered",
            "checked_by": ["python"],
        },
        {
            "id": "phi_forged_and_rehashed",
            "kind": "phi_tampered",
            "checked_by": ["python"],
        },
    ]
    doc = {
        "schema": "dshap-payout-vectors/1",
        "bps_total": BPS,
        "tie_rule": "largest remainder, ties to the lower index (equal to row_id order)",
        "apportion": apportion,
        "merkle": merkle,
        "negative": negative,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"wrote {OUT} ({len(apportion)} apportion, {len(merkle)} merkle, {len(negative)} negative)"
    )


if __name__ == "__main__":
    main()
