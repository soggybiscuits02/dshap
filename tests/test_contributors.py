"""Per-row contributor addresses: round-trip, payee derivation, and the CLI flag."""

from __future__ import annotations

import hashlib
from dataclasses import replace

import numpy as np
import pytest

from dshap.cli import main
from dshap.manifest import ManifestError, build_manifest, load_manifest, verify_manifest
from dshap.results import ValuesTable, read_values, write_values

A = "0x" + "aa" * 20
B = "0x" + "bb" * 20
C = "0x" + "cc" * 20


def table_with(contributors, phi=(0.5, 0.25, 0.75, -0.1)):
    ids = [f"row-{i:03d}" for i in range(len(phi))]
    hashes = [hashlib.sha256(f"record-{rid}".encode()).hexdigest() for rid in ids]
    arr = np.asarray(phi, dtype=np.float64)
    return ValuesTable(
        row_ids=tuple(ids),
        row_sha256=tuple(hashes),
        phi=arr,
        stderr=np.zeros_like(arr),
        metadata={
            "run": {"config_hash": "abc", "seed": 0, "estimator": "exact"},
            "data": {"row_count": len(phi)},
            "diagnostics": {"truncation_rate": 0.0},
        },
        contributors=contributors,
    )


def test_contributors_round_trip_through_values_json(tmp_path):
    table = table_with((A, A, B, C))
    path = tmp_path / "values.json"
    write_values(path, table)
    assert read_values(path).contributors == (A, A, B, C)


def test_contributors_absent_round_trip_as_none(tmp_path):
    path = tmp_path / "values.json"
    write_values(path, table_with(None))
    assert read_values(path).contributors is None


def test_contributors_length_mismatch_is_rejected():
    with pytest.raises(ValueError):
        table_with((A, B))


def test_build_manifest_derives_payees_from_table_contributors():
    manifest = build_manifest(table_with((A, A, B, C)))
    payees = manifest["payees"]
    assert [p["contributor"] for p in payees] == sorted([A, B, C])
    rows = {p["contributor"]: p["rows"] for p in payees}
    assert rows == {A: 2, B: 1, C: 1}
    assert sum(p["payout_bps"] for p in payees) == 10_000
    verify_manifest(manifest)


def test_build_manifest_rejects_partially_assigned_contributors():
    with pytest.raises(ManifestError, match="assign all or none"):
        build_manifest(table_with((A, None, B, C)))


def test_build_manifest_without_contributors_has_no_payees():
    manifest = build_manifest(table_with(None))
    assert "payees" not in manifest


def test_contributor_order_follows_row_id_not_input_order():
    shuffled = table_with((C, A, B, A))
    reordered = replace(
        shuffled,
        row_ids=tuple(reversed(shuffled.row_ids)),
        row_sha256=tuple(reversed(shuffled.row_sha256)),
        phi=shuffled.phi[::-1].copy(),
        stderr=shuffled.stderr[::-1].copy(),
        contributors=tuple(reversed(shuffled.contributors or ())),
    )
    assert build_manifest(shuffled)["payees"] == build_manifest(reordered)["payees"]


def _values_file(tmp_path, contributors):
    path = tmp_path / "values.json"
    write_values(path, table_with(contributors))
    return path


def test_cli_manifest_build_with_contributors_writes_payees(tmp_path, capsys):
    values = _values_file(tmp_path, None)
    contributors = tmp_path / "contributors.csv"
    contributors.write_text(
        f"row_id,contributor\nrow-000,{A}\nrow-001,{A}\nrow-002,{B}\nrow-003,{C}\n",
        encoding="utf-8",
    )
    out = tmp_path / "manifest.json"
    code = main(
        [
            "manifest",
            "build",
            "--values",
            str(values),
            "--out",
            str(out),
            "--contributors",
            str(contributors),
        ]
    )
    assert code == 0
    assert len(load_manifest(out)["payees"]) == 3


def test_cli_manifest_build_rejects_a_row_without_a_contributor(tmp_path):
    values = _values_file(tmp_path, None)
    contributors = tmp_path / "contributors.csv"
    contributors.write_text(f"row_id,contributor\nrow-000,{A}\nrow-001,{B}\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="no contributor for 2 row"):
        main(
            [
                "manifest",
                "build",
                "--values",
                str(values),
                "--out",
                str(tmp_path / "m.json"),
                "--contributors",
                str(contributors),
            ]
        )


def test_cli_manifest_build_rejects_a_csv_row_not_in_the_values_file(tmp_path):
    values = _values_file(tmp_path, None)
    contributors = tmp_path / "contributors.csv"
    contributors.write_text(
        f"row_id,contributor\nrow-000,{A}\nrow-001,{A}\nrow-002,{B}\nrow-003,{C}\nrow-999,{B}\n",
        encoding="utf-8",
    )
    with pytest.raises(SystemExit, match="not in the values file"):
        main(
            [
                "manifest",
                "build",
                "--values",
                str(values),
                "--out",
                str(tmp_path / "m.json"),
                "--contributors",
                str(contributors),
            ]
        )
