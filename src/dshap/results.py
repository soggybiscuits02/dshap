"""Values-file I/O.

The values file is the portable boundary between a run and everything that
consumes it: the CLI table, the manifest builder, the HTTP API and any downstream
payout system. It therefore carries provenance (row hashes) and run metadata, not
just numbers.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import cast

import numpy as np
import numpy.typing as npt

SCHEMA = "dshap.values/1"


class ValuesError(ValueError):
    """Raised when a values file cannot be read or does not match its schema."""


def _json_number(value: float) -> float | None:
    number = float(value)
    if not np.isfinite(number):
        return None
    # Normalise negative zero so a round-trip cannot change canonical bytes.
    return 0.0 if number == 0.0 else number


@dataclass(frozen=True, slots=True)
class ValuesTable:
    """Per-row Shapley values plus provenance and run metadata."""

    row_ids: tuple[str, ...]
    """Row identifiers, parallel to ``phi``."""

    row_sha256: tuple[str, ...]
    """Canonical record hashes, parallel to ``phi``."""

    phi: npt.NDArray[np.float64]
    """Shapley value per row."""

    stderr: npt.NDArray[np.float64]
    """Standard error per row; ``nan`` where the estimator has none."""

    metadata: dict[str, object]
    """Engine/run/data/diagnostics blocks for the manifest builder."""

    contributors: tuple[str | None, ...] | None = None
    """Payee address per row, parallel to ``phi``, or ``None`` if not yet assigned.

    When every entry is set, :func:`dshap.manifest.build_manifest` aggregates the
    rows by address into a ``payees`` block, and the escrow builder pays that split.
    """

    def __post_init__(self) -> None:
        phi = np.asarray(self.phi, dtype=np.float64)
        stderr = np.asarray(self.stderr, dtype=np.float64)
        if phi.ndim != 1 or stderr.ndim != 1:
            raise ValuesError("phi and stderr must be one-dimensional")
        if not (phi.shape[0] == stderr.shape[0] == len(self.row_ids) == len(self.row_sha256)):
            raise ValuesError("row_ids, row_sha256, phi and stderr must have equal lengths")
        if self.contributors is not None and len(self.contributors) != len(self.row_ids):
            raise ValuesError("contributors must have one entry per row")
        object.__setattr__(self, "phi", phi)
        object.__setattr__(self, "stderr", stderr)

    @property
    def n(self) -> int:
        """Number of rows."""
        return int(self.phi.shape[0])

    def sorted_by_row_id(self) -> ValuesTable:
        """Return a copy ordered by ``row_id``.

        Manifests use this order so completion order and input order cannot
        change the committed bytes.
        """
        order = sorted(range(self.n), key=self.row_ids.__getitem__)
        positions = np.asarray(order, dtype=np.int64)
        return ValuesTable(
            row_ids=tuple(self.row_ids[index] for index in order),
            row_sha256=tuple(self.row_sha256[index] for index in order),
            phi=self.phi[positions],
            stderr=self.stderr[positions],
            metadata=dict(self.metadata),
            contributors=(
                None
                if self.contributors is None
                else tuple(self.contributors[index] for index in order)
            ),
        )

    def to_dict(self) -> dict[str, object]:
        """Serialise to a JSON-compatible mapping."""
        rows: list[dict[str, object]] = []
        for index in range(self.n):
            row: dict[str, object] = {
                "row_id": self.row_ids[index],
                "row_sha256": self.row_sha256[index],
                "phi": _json_number(float(self.phi[index])),
                "stderr": _json_number(float(self.stderr[index])),
            }
            if self.contributors is not None and self.contributors[index] is not None:
                row["contributor"] = self.contributors[index]
            rows.append(row)
        return {"schema": SCHEMA, "rows": rows, "metadata": self.metadata}

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> ValuesTable:
        """Parse a values mapping, rejecting anything ambiguous."""
        if payload.get("schema") != SCHEMA:
            raise ValuesError(f"expected schema {SCHEMA!r}, got {payload.get('schema')!r}")
        raw_rows = payload.get("rows")
        if not isinstance(raw_rows, list):
            raise ValuesError("rows must be a list")
        metadata = payload.get("metadata", {})
        if not isinstance(metadata, dict):
            raise ValuesError("metadata must be an object")

        row_ids: list[str] = []
        hashes: list[str] = []
        phi: list[float] = []
        stderr: list[float] = []
        owners: list[str | None] = []
        for position, raw_row in enumerate(raw_rows):
            if not isinstance(raw_row, dict):
                raise ValuesError(f"row {position} is not an object")
            row = cast(dict[str, object], raw_row)
            try:
                row_ids.append(str(row["row_id"]))
                hashes.append(str(row["row_sha256"]))
                phi.append(float(cast(float, row["phi"])))
                raw_error = row.get("stderr")
                stderr.append(float("nan") if raw_error is None else float(cast(float, raw_error)))
            except (KeyError, TypeError, ValueError) as exc:
                raise ValuesError(f"row {position} is malformed: {exc}") from exc
            raw_owner = row.get("contributor")
            if raw_owner is not None and not isinstance(raw_owner, str):
                raise ValuesError(f"row {position}: contributor must be a string or null")
            owners.append(raw_owner)

        return cls(
            row_ids=tuple(row_ids),
            row_sha256=tuple(hashes),
            phi=np.asarray(phi, dtype=np.float64),
            stderr=np.asarray(stderr, dtype=np.float64),
            metadata=dict(metadata),
            contributors=None if all(owner is None for owner in owners) else tuple(owners),
        )


def read_values(path: str | Path) -> ValuesTable:
    """Read a values file."""
    source = Path(path)
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValuesError(f"{source} is not valid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValuesError(f"{source} must contain a JSON object")
    return ValuesTable.from_dict(cast(dict[str, object], payload))


def write_text_atomic(path: str | Path, text: str) -> None:
    """Write text through a temporary file in the same directory."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        "w",
        encoding="utf-8",
        newline="\n",
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        handle.write(text)
        temporary = Path(handle.name)
    Path(temporary).replace(destination)


def write_values(path: str | Path, table: ValuesTable) -> None:
    """Write a values file with stable key ordering."""
    text = json.dumps(table.to_dict(), indent=2, sort_keys=True, allow_nan=False)
    write_text_atomic(path, text + "\n")
