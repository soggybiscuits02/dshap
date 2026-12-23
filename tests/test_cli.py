"""CLI smoke tests: the command line must reach the same execution path."""

from __future__ import annotations

import json

from dshap.cli import main
from dshap.ingest import read_csv
from dshap.manifest import load_manifest, verify_manifest
from dshap.results import read_values


def test_value_exact_then_manifest_verify(make_csv, tmp_path, capsys):
    csv_path = make_csv(n=12)
    values_path = tmp_path / "values.json"
    manifest_path = tmp_path / "manifest.json"
    code = main(
        [
            "--home",
            str(tmp_path / "state"),
            "value",
            "exact",
            "--data",
            str(csv_path),
            "--label-column",
            "label",
            "--model",
            "centroid",
            "--validation-fraction",
            "0.25",
            "--output",
            str(values_path),
            "--manifest",
            str(manifest_path),
        ]
    )
    assert code == 0
    assert read_values(values_path).n == 9
    assert verify_manifest(load_manifest(manifest_path)).n_rows == 9
    assert "merkle root" in capsys.readouterr().out

    verify_code = main(["manifest", "verify", "--manifest", str(manifest_path)])
    assert verify_code == 0
    assert "OK: 9 rows" in capsys.readouterr().out


def test_manifest_build_from_values(make_csv, tmp_path):
    csv_path = make_csv(n=12)
    values_path = tmp_path / "values.json"
    first_manifest = tmp_path / "first.json"
    second_manifest = tmp_path / "second.json"
    assert (
        main(
            [
                "--home",
                str(tmp_path / "state"),
                "value",
                "exact",
                "--data",
                str(csv_path),
                "--label-column",
                "label",
                "--validation-fraction",
                "0.25",
                "--output",
                str(values_path),
            ]
        )
        == 0
    )
    assert (
        main(
            [
                "manifest",
                "build",
                "--values",
                str(values_path),
                "--out",
                str(first_manifest),
                "--policy",
                "clamp",
            ]
        )
        == 0
    )
    assert (
        main(
            [
                "manifest",
                "build",
                "--values",
                str(values_path),
                "--out",
                str(second_manifest),
                "--policy",
                "clamp",
            ]
        )
        == 0
    )
    assert first_manifest.read_bytes() == second_manifest.read_bytes()


def test_cache_stats_and_demo(tmp_path, capsys):
    assert main(["--home", str(tmp_path / "state"), "cache", "stats"]) == 0
    assert "entries" in capsys.readouterr().out
    assert main(["demo", "--n", "5", "--permutations", "200", "--seed", "1"]) == 0
    assert "max |error|" in capsys.readouterr().out


def test_invalid_input_returns_a_nonzero_code(tmp_path, capsys):
    code = main(
        [
            "value",
            "exact",
            "--data",
            str(tmp_path / "missing.csv"),
            "--label-column",
            "label",
        ]
    )
    assert code == 1
    assert "error:" in capsys.readouterr().err


def test_prune_writes_a_filtered_dataset_and_report(make_csv, tmp_path, capsys):
    csv_path = make_csv(n=12)
    values_path = tmp_path / "values.json"
    assert (
        main(
            [
                "--home",
                str(tmp_path / "state"),
                "value",
                "exact",
                "--data",
                str(csv_path),
                "--label-column",
                "label",
                "--model",
                "centroid",
                "--validation-fraction",
                "0.25",
                "--output",
                str(values_path),
            ]
        )
        == 0
    )
    capsys.readouterr()

    pruned_path = tmp_path / "pruned.csv"
    report_path = tmp_path / "prune-report.json"
    code = main(
        [
            "prune",
            "--values",
            str(values_path),
            "--data",
            str(csv_path),
            "--out-data",
            str(pruned_path),
            "--report",
            str(report_path),
            "--drop-bottom-pct",
            "25",
        ]
    )
    assert code == 0
    # 9 valued rows; 25% is 3 removed, 6 kept.
    assert read_csv(pruned_path, label_column="label").n == 6
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["rows_total"] == 9
    assert report["rows_removed"] == 3
    assert "rows removed" in capsys.readouterr().out

    code = main(
        [
            "prune",
            "--values",
            str(values_path),
            "--data",
            str(csv_path),
            "--labels",
            str(csv_path),
            "--out-data",
            str(tmp_path / "bad.csv"),
        ]
    )
    assert code == 1
    assert "only valid" in capsys.readouterr().err


def _knn_manifest(tmp_path):
    import numpy as np

    rng = np.random.default_rng(11)
    vectors = rng.normal(size=(30, 3))
    labels = (vectors[:, 0] > 0).astype(np.int64)
    vec_path, lab_path = tmp_path / "vectors.npy", tmp_path / "labels.npy"
    np.save(vec_path, vectors)
    np.save(lab_path, labels)
    manifest_path = tmp_path / "manifest.json"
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
            "--manifest",
            str(manifest_path),
        ]
    )
    assert code == 0
    return manifest_path, vec_path, lab_path


def test_manifest_verify_reexecutes_knn_from_raw_files(tmp_path, capsys):
    manifest_path, vec_path, lab_path = _knn_manifest(tmp_path)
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
    out = capsys.readouterr().out
    assert code == 0
    assert "re-execution" in out
    assert "re-executed" in out


def test_manifest_verify_rejects_altered_raw_bytes(tmp_path, capsys):
    import numpy as np

    manifest_path, vec_path, lab_path = _knn_manifest(tmp_path)
    data = np.load(vec_path)
    data[0, 0] += 1.0
    np.save(vec_path, data)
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
    assert code != 0


def test_manifest_verify_requires_both_raw_files(tmp_path, capsys):
    manifest_path, vec_path, _ = _knn_manifest(tmp_path)
    capsys.readouterr()
    code = main(
        [
            "manifest",
            "verify",
            "--manifest",
            str(manifest_path),
            "--embeddings",
            str(vec_path),
        ]
    )
    assert code != 0
