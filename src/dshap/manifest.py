"""Deterministic payout manifests.

A manifest is the cryptographic primitive this project offers in place of an
on-chain contract: a canonical body, a Merkle root over row hashes, integer
payout basis points, and a self-hash. It is useful precisely because it has no
runtime: any party can recompute every byte and every proof offline.

The canonical form is not ``json.dumps`` with defaults. It sorts keys, emits
ASCII only, and writes every float with ``format(x, ".17g")`` so round-tripping
through a JSON parser cannot drift the committed bytes.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

import numpy as np
import numpy.typing as npt

from dshap._version import package_version
from dshap.results import ValuesTable, write_text_atomic

SCHEMA = "dshap.manifest/1"
BPS_TOTAL = 10_000

PayoutPolicy = Literal["shift", "clamp"]
POLICIES: tuple[PayoutPolicy, ...] = ("shift", "clamp")


class ManifestError(ValueError):
    """Raised when a manifest is malformed or fails verification."""


@dataclass(frozen=True, slots=True)
class MerkleProofStep:
    """One sibling on the path from a leaf to the root."""

    side: Literal["left", "right"]
    """Whether the sibling is the left or right child at this level."""

    hash: str
    """Hex SHA-256 of the sibling subtree."""


@dataclass(frozen=True, slots=True)
class ManifestVerification:
    """Result of verifying a manifest's internal consistency."""

    merkle_root: str
    n_rows: int
    self_sha256: str


def canonical_dumps(payload: object) -> str:
    """Serialise a JSON value canonically.

    Floats are formatted with ``.17g`` and negative zero is normalised. NaN and
    infinity are rejected because they are not valid JSON and would make the
    self-hash platform-dependent.
    """
    if payload is None:
        return "null"
    if payload is True:
        return "true"
    if payload is False:
        return "false"
    if isinstance(payload, str):
        return json.dumps(payload, ensure_ascii=True)
    if isinstance(payload, int):
        return str(payload)
    if isinstance(payload, float):
        number = 0.0 if payload == 0.0 else payload
        if not np.isfinite(number):
            raise ManifestError(f"non-finite float {payload!r} is not valid JSON")
        return format(number, ".17g")
    if isinstance(payload, Mapping):
        items = cast(Mapping[object, object], payload)
        parts: list[str] = []
        for key in sorted(items, key=str):
            if not isinstance(key, str):
                raise ManifestError(f"JSON object keys must be strings, got {key!r}")
            parts.append(f"{json.dumps(key, ensure_ascii=True)}:{canonical_dumps(items[key])}")
        return "{" + ",".join(parts) + "}"
    if isinstance(payload, (list, tuple)):
        return (
            "[" + ",".join(canonical_dumps(item) for item in cast(Sequence[object], payload)) + "]"
        )
    raise ManifestError(f"unsupported JSON value {type(payload).__name__}")


def canonical_bytes(payload: object) -> bytes:
    """Canonical UTF-8 bytes of ``payload``."""
    return canonical_dumps(payload).encode("utf-8")


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _leaf_hash(row_sha256: str) -> str:
    try:
        raw = bytes.fromhex(row_sha256)
    except (TypeError, ValueError) as exc:
        raise ManifestError(f"row hash {row_sha256!r} is not hexadecimal") from exc
    if len(raw) != 32:
        raise ManifestError(f"row hash {row_sha256!r} is not a SHA-256 digest")
    return _sha256_hex(b"\x00" + raw)


def _node_hash(left: str, right: str) -> str:
    return _sha256_hex(b"\x01" + bytes.fromhex(left) + bytes.fromhex(right))


def _split_point(count: int) -> int:
    """Largest power of two strictly below ``count`` (RFC 6962)."""
    return 1 << ((count - 1).bit_length() - 1)


def merkle_root(row_sha256: Sequence[str]) -> str:
    """RFC 6962 Merkle root over canonical row hashes.

    An empty tree has the RFC 6962 empty root, ``SHA256("")``. A single leaf is
    itself (with the leaf prefix).
    """
    leaves = [_leaf_hash(value) for value in row_sha256]
    if not leaves:
        return _sha256_hex(b"")
    return _root_from_hashes(leaves)


def _root_from_hashes(leaves: list[str]) -> str:
    if len(leaves) == 1:
        return leaves[0]
    split = _split_point(len(leaves))
    return _node_hash(_root_from_hashes(leaves[:split]), _root_from_hashes(leaves[split:]))


def merkle_proof(row_sha256: Sequence[str], index: int) -> list[MerkleProofStep]:
    """Return the inclusion proof for ``index``.

    Raises:
        ManifestError: When the index is outside the tree or a row hash is
            malformed.
    """
    leaves = [_leaf_hash(value) for value in row_sha256]
    if not 0 <= index < len(leaves):
        raise ManifestError(f"row index {index} outside a tree of {len(leaves)} leaves")
    return _proof_steps(leaves, index)


def _proof_steps(leaves: list[str], index: int) -> list[MerkleProofStep]:
    if len(leaves) == 1:
        return []
    split = _split_point(len(leaves))
    if index < split:
        steps = _proof_steps(leaves[:split], index)
        steps.append(MerkleProofStep("right", _root_from_hashes(leaves[split:])))
        return steps
    steps = _proof_steps(leaves[split:], index - split)
    steps.append(MerkleProofStep("left", _root_from_hashes(leaves[:split])))
    return steps


def verify_inclusion(
    row_sha256: str,
    proof: Sequence[MerkleProofStep],
    root: str,
) -> bool:
    """Verify an inclusion proof against ``root``."""
    try:
        current = _leaf_hash(row_sha256)
        for step in proof:
            if step.side == "left":
                current = _node_hash(step.hash, current)
            else:
                current = _node_hash(current, step.hash)
    except (ManifestError, ValueError):
        return False
    return current == root


def transform_values(phi: npt.ArrayLike, policy: PayoutPolicy) -> npt.NDArray[np.float64]:
    """Map possibly-negative Shapley values to non-negative payout weights."""
    values = np.asarray(phi, dtype=np.float64)
    if values.ndim != 1:
        raise ManifestError("phi must be one-dimensional")
    if values.size == 0:
        raise ManifestError("phi must not be empty")
    if not np.all(np.isfinite(values)):
        raise ManifestError("phi contains non-finite values")
    if policy == "shift":
        # Scalar shift, not an elementwise clamp: every value moves by the same
        # amount, so relative distances between contributors are preserved.
        return values - min(float(np.min(values)), 0.0)
    if policy == "clamp":
        return np.maximum(values, 0.0)
    raise ManifestError(f"unknown payout policy {policy!r}; choose from {POLICIES}")


def apportion_bps(values: npt.ArrayLike, row_ids: Sequence[str]) -> list[int]:
    """Allocate exactly ``10000`` basis points by largest remainder.

    Ties are broken by ``row_id`` so the result is stable under any input order.
    """
    weights = np.asarray(values, dtype=np.float64)
    if weights.ndim != 1 or weights.shape[0] != len(row_ids):
        raise ManifestError("values and row_ids must have matching lengths")
    if any(not isinstance(row_id, str) for row_id in row_ids):
        raise ManifestError("row_ids must be strings")
    if len(set(row_ids)) != len(row_ids):
        raise ManifestError("row_ids must be unique")
    if not np.all(np.isfinite(weights)) or np.any(weights < 0.0):
        raise ManifestError("payout weights must be finite and non-negative")
    total = float(weights.sum())
    if total <= 0.0:
        raise ManifestError("payout weights sum to zero; refusing to invent an equal split")

    raw = weights / total * BPS_TOTAL
    bps = [int(np.floor(value)) for value in raw]
    dust = BPS_TOTAL - sum(bps)
    remainders = raw - np.floor(raw)
    order = sorted(range(len(bps)), key=lambda index: (-remainders[index], row_ids[index]))
    for position in order[:dust]:
        bps[position] += 1
    if sum(bps) != BPS_TOTAL:  # pragma: no cover - arithmetic invariant
        raise ManifestError(f"apportionment produced {sum(bps)} bps, not {BPS_TOTAL}")
    return bps


def _mapping(value: object, name: str) -> dict[str, object]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ManifestError(f"{name} must be an object")
    return {str(key): item for key, item in cast(Mapping[object, object], value).items()}


def _as_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ManifestError(f"{name} must be a number")
    number = float(value)
    if not np.isfinite(number):
        raise ManifestError(f"{name} must be finite")
    return number


def _as_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ManifestError(f"{name} must be an integer")
    return value


def _as_str(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise ManifestError(f"{name} must be a string")
    return value


def _engine_block(engine: object) -> dict[str, object]:
    resolved = _mapping(engine, "engine")
    resolved.setdefault("name", "dshap-engine")
    resolved.setdefault("version", package_version())
    resolved.setdefault("git_sha", os.environ.get("DSHAP_GIT_SHA", "unknown"))
    return resolved


def build_manifest(
    table: ValuesTable,
    *,
    policy: PayoutPolicy = "clamp",
    engine: Mapping[str, object] | None = None,
    run: Mapping[str, object] | None = None,
    data: Mapping[str, object] | None = None,
    diagnostics: Mapping[str, object] | None = None,
    contributors: Mapping[str, str] | None = None,
) -> dict[str, object]:
    """Build a canonical, self-hashed payout manifest.

    Rows are sorted by ``row_id`` before the Merkle root is computed, so caller
    ordering cannot change the commitment.

    ``contributors`` maps each ``row_id`` to the payee address that owns it.
    When given, the manifest carries a ``payees`` block: each contributor's rows
    are summed *before* basis-point apportionment. Per-row rounding then cannot
    zero out a contributor whose rows are individually small, and the number of
    payees, not the number of rows, is what the 10,000-bps total must cover.

    Raises:
        ManifestError: On an unknown policy, duplicate row ids, malformed row
            hashes, non-finite values, or payout weights summing to zero.
    """
    if policy not in POLICIES:
        raise ManifestError(f"unknown payout policy {policy!r}; choose from {POLICIES}")
    ordered = table.sorted_by_row_id()
    if len(set(ordered.row_ids)) != ordered.n:
        raise ManifestError("row_ids must be unique")
    if not np.all(np.isfinite(ordered.phi)):
        raise ManifestError("phi contains non-finite values")

    root = merkle_root(ordered.row_sha256)
    weights = transform_values(ordered.phi, policy)
    bps = apportion_bps(weights, ordered.row_ids)
    owners: list[str] | None = None
    if contributors is None and table.contributors is not None:
        if any(owner is None for owner in table.contributors):
            raise ManifestError("some rows have no contributor address; assign all or none")
        assigned = [owner for owner in table.contributors if owner is not None]
        contributors = dict(zip(table.row_ids, assigned, strict=True))
    if contributors is not None:
        owners = _owners_for(ordered.row_ids, contributors)

    metadata = ordered.metadata
    run_block = _mapping(run if run is not None else metadata.get("run"), "run")
    if "config_hash" not in run_block:
        run_block["config_hash"] = _sha256_hex(canonical_bytes(run_block))
    data_block = _mapping(data if data is not None else metadata.get("data"), "data")
    data_block["merkle_root"] = root
    data_block["row_count"] = ordered.n
    diagnostics_block = _mapping(
        diagnostics if diagnostics is not None else metadata.get("diagnostics"),
        "diagnostics",
    )

    rows: list[dict[str, object]] = []
    for index in range(ordered.n):
        error = float(ordered.stderr[index])
        row: dict[str, object] = {
            "row_id": ordered.row_ids[index],
            "row_sha256": ordered.row_sha256[index],
            "phi": float(ordered.phi[index]),
            "stderr": error if np.isfinite(error) else None,
            "payout_bps": bps[index],
        }
        if owners is not None:
            row["contributor"] = owners[index]
        rows.append(row)
    payees: list[dict[str, object]] | None = None
    if owners is not None:
        payees = _payees(owners, weights)

    body: dict[str, object] = {
        "schema": SCHEMA,
        "engine": _engine_block(engine if engine is not None else metadata.get("engine")),
        "run": run_block,
        "data": data_block,
        "policy": policy,
        "diagnostics": diagnostics_block,
        "rows": rows,
        "totals": {
            "phi_sum": float(ordered.phi.sum()),
            "value_destroyed": float(np.minimum(ordered.phi, 0.0).sum()),
            "payout_bps": int(sum(bps)),
        },
    }
    if payees is not None:
        body["payees"] = payees
        cast(dict[str, object], body["totals"])["payee_bps"] = sum(
            int(cast(int, entry["payout_bps"])) for entry in payees
        )
    body["self_sha256"] = _sha256_hex(canonical_bytes(body))
    return body


_ADDRESS = re.compile(r"^0x[0-9a-fA-F]{40}$")


def _owners_for(row_ids: Sequence[str], contributors: Mapping[str, str]) -> list[str]:
    owners: list[str] = []
    for row_id in row_ids:
        if row_id not in contributors:
            raise ManifestError(f"row {row_id} has no contributor address")
        address = contributors[row_id]
        if not isinstance(address, str) or not _ADDRESS.match(address):
            raise ManifestError(f"row {row_id}: contributor {address!r} is not a 20-byte address")
        owners.append(address.lower())
    return owners


def _payees(owners: Sequence[str], weights: npt.ArrayLike) -> list[dict[str, object]]:
    """Sum each contributor's payout weight, then apportion 10,000 bps across payees.

    Both the builder and the verifier call this with rows in ``row_id`` order, so
    the floating-point summation order is identical on both sides.
    """
    totals: dict[str, float] = {}
    counts: dict[str, int] = {}
    for owner, weight in zip(owners, np.asarray(weights, dtype=np.float64).tolist(), strict=True):
        totals[owner] = totals.get(owner, 0.0) + weight
        counts[owner] = counts.get(owner, 0) + 1
    addresses = sorted(totals)
    bps = apportion_bps([totals[address] for address in addresses], addresses)
    return [
        {"contributor": address, "payout_bps": share, "rows": counts[address]}
        for address, share in zip(addresses, bps, strict=True)
    ]


def verify_manifest(manifest: Mapping[str, object]) -> ManifestVerification:
    """Verify a manifest's self-hash, Merkle root, rows and payout arithmetic.

    This checks *internal* consistency. It cannot prove that a row hash matches
    the source dataset; use :func:`verify_inclusion` with an independently known
    row hash for that.

    Raises:
        ManifestError: On any divergence.
    """
    body = {str(key): value for key, value in manifest.items()}
    recorded = body.pop("self_sha256", None)
    if not isinstance(recorded, str):
        raise ManifestError("self_sha256 is missing")
    actual = _sha256_hex(canonical_bytes(body))
    if actual != recorded:
        raise ManifestError(
            f"self_sha256 mismatch: recorded {recorded}, canonical body hashes to {actual}"
        )

    if body.get("schema") != SCHEMA:
        raise ManifestError(f"expected schema {SCHEMA!r}, got {body.get('schema')!r}")
    policy = body.get("policy")
    if policy not in POLICIES:
        raise ManifestError(f"unknown payout policy {policy!r}")

    raw_rows = body.get("rows")
    if not isinstance(raw_rows, list):
        raise ManifestError("rows must be a list")
    rows = [cast(dict[str, object], row) for row in raw_rows if isinstance(row, dict)]
    if len(rows) != len(raw_rows):
        raise ManifestError("every row must be an object")

    row_ids: list[str] = []
    hashes: list[str] = []
    phi: list[float] = []
    recorded_bps: list[int] = []
    for position, row in enumerate(rows):
        row_ids.append(_as_str(row.get("row_id"), f"rows[{position}].row_id"))
        hashes.append(_as_str(row.get("row_sha256"), f"rows[{position}].row_sha256"))
        phi.append(_as_float(row.get("phi"), f"rows[{position}].phi"))
        recorded_bps.append(_as_int(row.get("payout_bps"), f"rows[{position}].payout_bps"))
    if row_ids != sorted(row_ids):
        raise ManifestError("rows are not sorted by row_id")
    if len(set(row_ids)) != len(row_ids):
        raise ManifestError("row_ids must be unique")

    data_block = _mapping(body.get("data"), "data")
    root = _as_str(data_block.get("merkle_root"), "data.merkle_root")
    computed_root = merkle_root(hashes)
    if computed_root != root:
        raise ManifestError(f"Merkle root mismatch: recorded {root}, computed {computed_root}")
    if _as_int(data_block.get("row_count"), "data.row_count") != len(rows):
        raise ManifestError("data.row_count does not match the number of rows")

    expected_bps = apportion_bps(transform_values(phi, policy), row_ids)
    if expected_bps != recorded_bps:
        raise ManifestError("payout_bps do not match the recorded policy and values")

    if "payees" in body:
        _verify_payees(body, rows, phi)

    totals = _mapping(body.get("totals"), "totals")
    if not math.isclose(
        _as_float(totals.get("phi_sum"), "totals.phi_sum"),
        float(np.sum(phi)),
        rel_tol=1e-12,
        abs_tol=1e-12,
    ):
        raise ManifestError("totals.phi_sum does not match the rows")
    destroyed = float(np.minimum(np.asarray(phi, dtype=np.float64), 0.0).sum())
    if not math.isclose(
        _as_float(totals.get("value_destroyed"), "totals.value_destroyed"),
        destroyed,
        rel_tol=1e-12,
        abs_tol=1e-12,
    ):
        raise ManifestError("totals.value_destroyed does not match the rows")
    if _as_int(totals.get("payout_bps"), "totals.payout_bps") != BPS_TOTAL:
        raise ManifestError("totals.payout_bps is not 10000")

    return ManifestVerification(merkle_root=root, n_rows=len(rows), self_sha256=recorded)


def _verify_payees(
    body: Mapping[str, object], rows: list[dict[str, object]], phi: list[float]
) -> None:
    raw_payees = body.get("payees")
    if not isinstance(raw_payees, list):
        raise ManifestError("payees must be a list")
    owners: list[str] = []
    for position, row in enumerate(rows):
        owner = row.get("contributor")
        if not isinstance(owner, str) or not _ADDRESS.match(owner) or owner != owner.lower():
            raise ManifestError(
                f"rows[{position}].contributor is missing or not a lowercase address"
            )
        owners.append(owner)
    weights = transform_values(phi, cast(PayoutPolicy, body.get("policy")))
    expected = _payees(owners, weights)
    recorded = [
        {
            "contributor": _as_str(
                _mapping(entry, "payees[]").get("contributor"), "payees.contributor"
            ),
            "payout_bps": _as_int(
                _mapping(entry, "payees[]").get("payout_bps"), "payees.payout_bps"
            ),
            "rows": _as_int(_mapping(entry, "payees[]").get("rows"), "payees.rows"),
        }
        for entry in raw_payees
    ]
    if recorded != expected:
        raise ManifestError("payees do not match the rows grouped by contributor")
    if sum(cast(int, entry["payout_bps"]) for entry in recorded) != BPS_TOTAL:
        raise ManifestError("payees do not sum to 10000 bps")


def load_manifest(path: str | Path) -> dict[str, object]:
    """Read a manifest from disk."""
    source = Path(path)
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ManifestError(f"{source} is not valid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise ManifestError(f"{source} must contain a JSON object")
    return cast(dict[str, object], payload)


def write_manifest(path: str | Path, manifest: Mapping[str, object]) -> None:
    """Write a manifest in canonical form."""
    write_text_atomic(path, canonical_dumps(manifest) + "\n")


def proof_for_row(manifest: Mapping[str, object], row_id: str) -> list[MerkleProofStep]:
    """Return the inclusion proof for ``row_id`` in a manifest."""
    raw_rows = manifest.get("rows")
    if not isinstance(raw_rows, list):
        raise ManifestError("rows must be a list")
    hashes: list[str] = []
    target: int | None = None
    for position, row in enumerate(raw_rows):
        if not isinstance(row, dict):
            raise ManifestError(f"rows[{position}] is not an object")
        record = cast(dict[str, object], row)
        hashes.append(_as_str(record.get("row_sha256"), "row_sha256"))
        if record.get("row_id") == row_id:
            target = position
    if target is None:
        raise ManifestError(f"row_id {row_id!r} is not in the manifest")
    return merkle_proof(hashes, target)


class ProofIndex:
    """Inclusion proofs over one manifest, with shared subtree hashing.

    :func:`merkle_proof` recomputes every sibling subtree from the leaf list: one
    proof costs O(n) hashing and a scan of the whole row list. That is the right
    trade for ``dshap manifest proof`` (one proof, then exit) and the wrong one
    for a server, where every ``/proof/{row}`` request would re-parse a manifest
    that is roughly a hundred megabytes at the documented row cap and then
    re-scan it to find the row.

    This class resolves ``row_id`` to a leaf position once, hashes the tree once,
    and answers each subsequent proof in O(log n). Node hashes are memoised so
    the sibling subtrees shared between proofs are hashed only once.

    Args:
        row_ids: Row identifiers, in committed order (sorted by ``row_id``).
        row_sha256: Row hashes, parallel to ``row_ids``.
        max_cached_leaves: Above this leaf count the memo is disabled and proofs
            fall back to recomputing subtrees, because a full node table for a
            very large tree costs more memory than the API can spare.

    Raises:
        ManifestError: On mismatched lengths, duplicate ids, or malformed hashes.
    """

    def __init__(
        self,
        row_ids: Sequence[str],
        row_sha256: Sequence[str],
        *,
        max_cached_leaves: int = 1 << 18,
    ) -> None:
        if len(row_ids) != len(row_sha256):
            raise ManifestError("row_ids and row_sha256 must have equal lengths")
        self._row_ids = tuple(row_ids)
        self._row_hashes = tuple(row_sha256)
        self._leaves = [_leaf_hash(value) for value in self._row_hashes]
        self._positions: Mapping[str, int] = {
            row_id: position for position, row_id in enumerate(self._row_ids)
        }
        if len(self._positions) != len(self._row_ids):
            raise ManifestError("row_ids must be unique")
        self._cache: dict[tuple[int, int], str] | None = (
            {} if len(self._leaves) <= max_cached_leaves else None
        )

    @classmethod
    def from_manifest(cls, manifest: Mapping[str, object]) -> ProofIndex:
        """Build an index from a loaded manifest body."""
        raw_rows = manifest.get("rows")
        if not isinstance(raw_rows, list):
            raise ManifestError("rows must be a list")
        row_ids: list[str] = []
        hashes: list[str] = []
        for position, row in enumerate(raw_rows):
            if not isinstance(row, Mapping):
                raise ManifestError(f"rows[{position}] is not an object")
            record = cast(Mapping[object, object], row)
            row_ids.append(_as_str(record.get("row_id"), "row_id"))
            hashes.append(_as_str(record.get("row_sha256"), "row_sha256"))
        return cls(row_ids, hashes)

    @property
    def n_rows(self) -> int:
        """Number of committed leaves."""
        return len(self._leaves)

    @property
    def root(self) -> str:
        """The RFC 6962 Merkle root over the committed row hashes."""
        if not self._leaves:
            return _sha256_hex(b"")
        return self._root_range(0, len(self._leaves))

    def row_sha256(self, row_id: str) -> str:
        """Return the committed hash for ``row_id``."""
        try:
            position = self._positions[row_id]
        except KeyError as exc:
            raise ManifestError(f"row_id {row_id!r} is not in the manifest") from exc
        return self._row_hashes[position]

    def proof(self, row_id: str) -> list[MerkleProofStep]:
        """Return the inclusion proof for ``row_id``."""
        try:
            position = self._positions[row_id]
        except KeyError as exc:
            raise ManifestError(f"row_id {row_id!r} is not in the manifest") from exc
        steps: list[MerkleProofStep] = []
        low, high = 0, len(self._leaves)
        while high - low > 1:
            split = low + _split_point(high - low)
            if position < split:
                steps.append(MerkleProofStep("right", self._root_range(split, high)))
                high = split
            else:
                steps.append(MerkleProofStep("left", self._root_range(low, split)))
                low = split
        # Built root-down; verification walks leaf-up, matching merkle_proof().
        steps.reverse()
        return steps

    def _root_range(self, low: int, high: int) -> str:
        if high - low == 1:
            return self._leaves[low]
        if self._cache is not None:
            cached = self._cache.get((low, high))
            if cached is not None:
                return cached
        split = low + _split_point(high - low)
        value = _node_hash(self._root_range(low, split), self._root_range(split, high))
        if self._cache is not None:
            self._cache[(low, high)] = value
        return value


@dataclass(frozen=True)
class DataVerification:
    """Outcome of an independent re-execution. Only returned when every check passed.

    ``max_abs_phi_error`` and ``max_rel_phi_error`` compare the re-computed
    values with the manifest's recorded values. ``max_bps_delta`` is the largest
    per-row difference between re-computed and recorded ``payout_bps``.
    """

    manifest: ManifestVerification
    n_rows: int
    row_hashes_checked: bool
    max_abs_phi_error: float
    max_rel_phi_error: float
    max_bps_delta: int


def verify_manifest_from_data(
    manifest: Mapping[str, object],
    x_train: npt.ArrayLike,
    y_train: npt.ArrayLike,
    x_val: npt.ArrayLike,
    y_val: npt.ArrayLike,
    *,
    train_row_ids: Sequence[str] | None = None,
    train_row_sha256: Sequence[str] | None = None,
    row_bytes: Sequence[bytes] | None = None,
    rtol: float = 1e-6,
    atol: float = 1e-7,
    bps_tolerance: int = 0,
) -> DataVerification:
    """Re-run a kNN-Shapley manifest from its inputs and compare every committed value.

    This is the check that :func:`verify_manifest` cannot make. It re-computes
    the valuation with the parameters recorded in ``manifest["run"]`` and fails
    if any ``phi`` differs beyond ``atol + rtol * |recorded|``, or if the
    re-derived ``payout_bps`` differ by more than ``bps_tolerance`` on any row.

    Args:
        manifest: Manifest mapping. Internal consistency is checked first.
        x_train: Training embeddings, shape ``(N, D)``.
        y_train: Training labels, shape ``(N,)``.
        x_val: Validation embeddings, shape ``(M, D)``.
        y_val: Validation labels, shape ``(M,)``.
        train_row_ids: Row id of each training row. Defaults to ``row-000000``,
            ``row-000001``, ... which matches unsplit data only. A split job keeps
            original ids, so pass them explicitly.
        train_row_sha256: Optional per-row content hashes. When given, the
            Merkle root of these hashes must equal ``data.merkle_root``, and each
            hash must equal the one recorded for its row.
        row_bytes: Optional exact bytes the producer hashed for each training row
            (for embeddings: the label, a NUL byte, then the little-endian float64
            vector). Each row's SHA-256 is derived from these bytes, then checked
            as in ``train_row_sha256``. Pass this to bind the dataset root to the
            raw data rather than to hashes the caller was given. Mutually
            exclusive with ``train_row_sha256``.
        rtol: Relative tolerance for ``phi``. Bit-identical on the same runner
            and library build; the defaults cover cross-platform float differences.
        atol: Absolute tolerance for ``phi``, same scope as ``rtol``.
        bps_tolerance: Allowed per-row difference in ``payout_bps``. Keep 0 on the
            same runner. Rounding at a Hamilton boundary can flip one bps across
            platforms; set 1 only when that is acceptable.

    Raises:
        ManifestError: On any failed check, with the first divergence named.
    """
    from dshap.knn import knn_shapley

    internal = verify_manifest(manifest)
    run = _mapping(manifest.get("run"), "run")
    diagnostics = _mapping(manifest.get("diagnostics"), "diagnostics")
    data_block = _mapping(manifest.get("data"), "data")
    policy = _as_str(manifest.get("policy"), "policy")

    estimator = run.get("estimator")
    if estimator != "knn":
        raise ManifestError(
            f"independent re-execution supports knn manifests only; got estimator {estimator!r}"
        )
    if "k" not in run or "query_batch_size" not in diagnostics:
        raise ManifestError(
            "manifest predates re-execution metadata (run.k / diagnostics.query_batch_size); "
            "re-run the job to produce a verifiable manifest"
        )

    raw_rows = [cast(dict[str, object], row) for row in cast(list[object], manifest["rows"])]
    manifest_ids = [_as_str(row.get("row_id"), "rows.row_id") for row in raw_rows]
    recorded_phi = np.array(
        [_as_float(row.get("phi"), "rows.phi") for row in raw_rows], dtype=np.float64
    )
    recorded_bps = [_as_int(row.get("payout_bps"), "rows.payout_bps") for row in raw_rows]

    train_count = len(np.asarray(y_train))
    if len(np.asarray(x_train)) != train_count:
        raise ManifestError("x_train and y_train have different lengths")
    ids = (
        [f"row-{index:06d}" for index in range(train_count)]
        if train_row_ids is None
        else [str(row_id) for row_id in train_row_ids]
    )
    if len(ids) != train_count or len(set(ids)) != train_count:
        raise ManifestError("train_row_ids must be unique and match the training rows")
    if sorted(ids) != manifest_ids:
        raise ManifestError("training rows do not match the manifest's row ids")
    position = {row_id: index for index, row_id in enumerate(ids)}

    if row_bytes is not None and train_row_sha256 is not None:
        raise ManifestError("pass row_bytes or train_row_sha256, not both")
    if row_bytes is not None:
        train_row_sha256 = [hashlib.sha256(bytes(chunk)).hexdigest() for chunk in row_bytes]
    row_hashes_checked = train_row_sha256 is not None
    if train_row_sha256 is not None:
        hashes = [str(value) for value in train_row_sha256]
        if len(hashes) != train_count:
            raise ManifestError("train_row_sha256 must have one entry per training row")
        by_id = {row_id: hashes[position[row_id]] for row_id in manifest_ids}
        for row, row_id in zip(raw_rows, manifest_ids, strict=True):
            if by_id[row_id] != row.get("row_sha256"):
                raise ManifestError(f"row {row_id}: content hash differs from the manifest")
        root = merkle_root([by_id[row_id] for row_id in manifest_ids])
        if root != data_block.get("merkle_root"):
            raise ManifestError(
                f"dataset root mismatch: manifest {data_block.get('merkle_root')}, "
                f"recomputed from data {root}"
            )

    from dshap.knn.exact import Backend as KNNBackend

    query_batch = _as_int(diagnostics["query_batch_size"], "diagnostics.query_batch_size")
    max_queries = run.get("max_queries")
    result = knn_shapley(
        np.asarray(x_train, dtype=np.float64),
        np.asarray(y_train),
        np.asarray(x_val, dtype=np.float64),
        np.asarray(y_val),
        k=_as_int(run["k"], "run.k"),
        query_batch_size=query_batch,
        max_queries=None if max_queries is None else _as_int(max_queries, "run.max_queries"),
        seed=_as_int(run.get("seed"), "run.seed"),
        precision=cast(
            Literal["float32", "float64"], _as_str(run.get("precision"), "run.precision")
        ),
        backend=cast(KNNBackend, _as_str(run.get("backend"), "run.backend")),
        sybil_epsilon=(
            None
            if run.get("sybil_epsilon") is None
            else float(_as_float(run["sybil_epsilon"], "run.sybil_epsilon"))
        ),
    )
    fresh = np.asarray(result.phi, dtype=np.float64)
    recomputed = np.array([fresh[position[row_id]] for row_id in manifest_ids], dtype=np.float64)

    abs_error = np.abs(recomputed - recorded_phi)
    allowed = atol + rtol * np.abs(recorded_phi)
    bad = np.flatnonzero(abs_error > allowed)
    if bad.size:
        index = int(bad[0])
        raise ManifestError(
            f"phi mismatch at {manifest_ids[index]}: recorded {recorded_phi[index]!r}, "
            f"re-computed {recomputed[index]!r} ({bad.size} rows outside rtol={rtol}, atol={atol})"
        )
    scale = np.maximum(np.abs(recorded_phi), np.finfo(np.float64).tiny)
    max_rel = float(np.max(abs_error / scale)) if abs_error.size else 0.0

    fresh_bps = apportion_bps(transform_values(recomputed, _policy(policy)), manifest_ids)
    deltas = [abs(a - b) for a, b in zip(fresh_bps, recorded_bps, strict=True)]
    max_bps_delta = max(deltas) if deltas else 0
    if max_bps_delta > bps_tolerance:
        index = deltas.index(max_bps_delta)
        raise ManifestError(
            f"payout_bps mismatch at {manifest_ids[index]}: recorded {recorded_bps[index]}, "
            f"re-derived {fresh_bps[index]} (tolerance {bps_tolerance})"
        )

    if "payees" in manifest:
        owners = [_as_str(row.get("contributor"), "rows.contributor") for row in raw_rows]
        fresh_payees = _payees(owners, transform_values(recomputed, _policy(policy)))
        recorded_payees = _mapping_list(manifest["payees"], "payees")
        if [entry["contributor"] for entry in recorded_payees] != [
            entry["contributor"] for entry in fresh_payees
        ]:
            raise ManifestError("payee set differs from the re-derived contributor set")
        for recorded, rederived in zip(recorded_payees, fresh_payees, strict=True):
            drift = abs(
                _as_int(recorded.get("payout_bps"), "payees.payout_bps")
                - int(cast(int, rederived["payout_bps"]))
            )
            if drift > bps_tolerance:
                raise ManifestError(
                    f"payee {recorded['contributor']}: payout_bps differs by {drift} "
                    f"(tolerance {bps_tolerance})"
                )

    return DataVerification(
        manifest=internal,
        n_rows=len(manifest_ids),
        row_hashes_checked=row_hashes_checked,
        max_abs_phi_error=float(np.max(abs_error)) if abs_error.size else 0.0,
        max_rel_phi_error=max_rel,
        max_bps_delta=max_bps_delta,
    )


def _mapping_list(value: object, name: str) -> list[dict[str, object]]:
    if not isinstance(value, list):
        raise ManifestError(f"{name} must be a list")
    return [_mapping(item, name) for item in value]


def _policy(name: str) -> PayoutPolicy:
    if name not in POLICIES:
        raise ManifestError(f"unknown payout policy {name!r}; choose from {POLICIES}")
    return name
