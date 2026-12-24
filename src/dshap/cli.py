"""Command line interface for dshap-engine."""

from __future__ import annotations

import argparse
import csv
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import cast

import numpy as np

from dshap._version import package_version
from dshap.cache import SqliteValueCache
from dshap.exact import exact_shapley
from dshap.games import SyntheticGame
from dshap.ingest import EmbeddingError, IngestError
from dshap.jobs import (
    AdmissionError,
    JobConflictError,
    JobError,
    JobSpec,
    default_home,
    run_job,
)
from dshap.manifest import (
    ManifestError,
    PayoutPolicy,
    build_manifest,
    canonical_dumps,
    load_manifest,
    proof_for_row,
    verify_inclusion,
    verify_manifest,
    write_manifest,
)
from dshap.models import ModelError
from dshap.prune import (
    PruneError,
    plan_prune,
    row_position,
    write_prune_report,
    write_pruned_csv,
    write_pruned_embeddings,
)
from dshap.results import ValuesTable, read_values, write_values
from dshap.tmc import tmc_shapley
from dshap.verify import verify_knn_files


def _add_common(parser: argparse.ArgumentParser, *, tabular: bool) -> None:
    parser.add_argument("--data", required=True, help="CSV file, or .npy embeddings for knn")
    parser.add_argument("--output", type=Path, default=None, help="write values JSON here")
    parser.add_argument("--manifest", type=Path, default=None, help="write manifest JSON here")
    parser.add_argument("--seed", type=int, default=0, help="base seed (default: 0)")
    parser.add_argument(
        "--validation-fraction",
        type=float,
        default=0.2,
        help="fraction of rows held out for scoring (default: 0.2)",
    )
    parser.add_argument(
        "--policy",
        choices=("shift", "clamp"),
        default="clamp",
        help=(
            "how negative values become payout weights (default: clamp). clamp pays only "
            "positive contributions; shift also pays negative ones, see docs/SECURITY.md"
        ),
    )
    if tabular:
        parser.add_argument("--label-column", required=True, help="target column name")
        parser.add_argument(
            "--features",
            default=None,
            help="comma-separated feature columns (default: every other column)",
        )
        parser.add_argument(
            "--model",
            choices=("ridge", "centroid"),
            default="ridge",
            help="whitelisted tabular model (default: ridge)",
        )
        parser.add_argument("--ridge-alpha", type=float, default=1.0, help="L2 penalty")
    else:
        parser.add_argument("--labels", required=True, help="labels .npy or text file")
        parser.add_argument("--k", type=int, default=10, help="neighbourhood size (default: 10)")
        parser.add_argument(
            "--backend",
            choices=("numpy", "rust"),
            default="numpy",
            help=(
                "KNN kernel: 'numpy' (default) or 'rust', which needs the compiled "
                "dshap-python extension"
            ),
        )
        parser.add_argument("--max-queries", type=int, default=None, help="subsample queries")
        parser.add_argument(
            "--query-batch-size",
            type=int,
            default=None,
            help="queries per similarity batch",
        )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dshap",
        description="Data Shapley valuation engine (exact oracle + Monte Carlo estimators).",
    )
    parser.add_argument("--version", action="version", version=f"dshap {package_version()}")
    parser.add_argument(
        "--home",
        type=Path,
        default=None,
        help="state directory (default: $DSHAP_HOME or ./.dshap)",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    demo = commands.add_parser(
        "demo",
        help="run the built-in exact-vs-Monte-Carlo check on a synthetic game",
    )
    demo.add_argument("--n", type=int, default=8, help="number of players (default: 8)")
    demo.add_argument(
        "--permutations",
        type=int,
        default=20_000,
        help="Monte Carlo orderings to sample (default: 20000)",
    )
    demo.add_argument("--seed", type=int, default=0, help="base seed (default: 0)")

    value = commands.add_parser("value", help="value a dataset")
    estimators = value.add_subparsers(dest="estimator", required=True)

    knn = estimators.add_parser("knn", help="exact KNN-Shapley over embeddings")
    _add_common(knn, tabular=False)
    knn.add_argument(
        "--precision",
        choices=("float32", "float64"),
        default="float32",
        help=(
            "similarity dtype (default: float32). Inputs are centred first, which keeps "
            "float32 close to float64 on offset data; float64 is the reference"
        ),
    )
    knn.add_argument(
        "--sybil-epsilon",
        type=float,
        default=None,
        help="first-seen dedup radius; 0 removes exact duplicates only (default: off)",
    )

    tmc = estimators.add_parser("tmc", help="truncated Monte Carlo over a tabular model")
    _add_common(tmc, tabular=True)
    tmc.add_argument("--permutations", type=int, default=2000, help="orderings (default: 2000)")
    tmc.add_argument("--workers", type=int, default=1, help="worker processes (default: 1)")
    tmc.add_argument(
        "--truncation",
        choices=("none", "performance", "marginal"),
        default="none",
        help="early-stop policy (default: none)",
    )
    tmc.add_argument("--eps", type=float, default=1e-3, help="truncation tolerance")
    tmc.add_argument(
        "--no-checkpoint",
        action="store_true",
        help="disable the per-permutation checkpoint log",
    )

    exact = estimators.add_parser("exact", help="exhaustive Shapley values (n <= 16)")
    _add_common(exact, tabular=True)

    manifest = commands.add_parser("manifest", help="build and verify payout manifests")
    manifest_commands = manifest.add_subparsers(dest="manifest_command", required=True)
    build = manifest_commands.add_parser("build", help="build a manifest from a values file")
    build.add_argument("--values", type=Path, required=True)
    build.add_argument("--out", type=Path, required=True)
    build.add_argument("--policy", choices=("shift", "clamp"), default=None)
    build.add_argument(
        "--contributors",
        type=Path,
        default=None,
        help="CSV with columns row_id,contributor; adds the payee split used by escrow",
    )
    verify = manifest_commands.add_parser(
        "verify",
        help="check a manifest; add --embeddings/--labels to re-execute from raw files",
    )
    verify.add_argument("--manifest", type=Path, required=True)
    verify.add_argument(
        "--embeddings",
        type=Path,
        default=None,
        help="raw .npy embedding file the kNN manifest was built from (enables re-execution)",
    )
    verify.add_argument(
        "--labels",
        type=Path,
        default=None,
        help="raw .npy label file for --embeddings (required with it)",
    )
    proof = manifest_commands.add_parser("proof", help="emit an inclusion proof")
    proof.add_argument("--manifest", type=Path, required=True)
    proof.add_argument("--row", required=True, help="row_id")

    prune = commands.add_parser(
        "prune",
        help="drop low-value rows from a completed valuation and write a filtered dataset",
    )
    prune.add_argument("--values", type=Path, required=True, help="completed values.json")
    prune.add_argument(
        "--data", type=Path, required=True, help="original CSV or .npy embedding vectors"
    )
    prune.add_argument("--labels", type=Path, default=None, help="labels file for embeddings")
    prune.add_argument("--out-data", type=Path, required=True, help="filtered dataset to write")
    prune.add_argument("--out-labels", type=Path, default=None, help="filtered labels (embeddings)")
    prune.add_argument("--report", type=Path, default=None, help="write the JSON report here")
    policy = prune.add_mutually_exclusive_group()
    policy.add_argument("--drop-negative", action="store_true", help="drop phi < 0 (default)")
    policy.add_argument(
        "--drop-bottom-pct",
        type=float,
        default=None,
        metavar="PCT",
        help="drop the lowest PCT%% of valued rows",
    )
    policy.add_argument(
        "--threshold", type=float, default=None, help="drop rows with phi below this value"
    )

    cache = commands.add_parser("cache", help="inspect the coalition cache")
    cache_commands = cache.add_subparsers(dest="cache_command", required=True)
    stats = cache_commands.add_parser("stats", help="show cache size and hit rate")
    stats.add_argument("--path", type=Path, default=None, help="cache database path")

    serve = commands.add_parser("serve", help="run the local HTTP API")
    serve.add_argument("--host", default="127.0.0.1", help="bind address (default: 127.0.0.1)")
    serve.add_argument("--port", type=int, default=8787, help="port (default: 8787)")
    serve.add_argument("--token", default=None, help="bearer token")
    serve.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="only files under this directory are readable by the API",
    )
    return parser


def _run_demo(n: int, permutations: int, seed: int) -> int:
    game = SyntheticGame(n, seed=seed)
    exact = exact_shapley(game, n)
    mc = tmc_shapley(game, n, n_permutations=permutations, seed=seed)
    error = np.abs(mc.phi - exact.phi)

    print(f"game: SyntheticGame(n={n}, seed={seed})")
    print(f"permutations: {permutations}")
    print()
    print(f"{'index':>5}  {'exact':>12}  {'tmc':>12}  {'|error|':>12}")
    for index in range(n):
        print(
            f"{index:>5}  {exact.phi[index]:>12.6f}  {mc.phi[index]:>12.6f}  {error[index]:>12.6f}"
        )
    print()
    print(f"max |error|          : {float(error.max()):.6f}")
    print(f"max standard error   : {mc.max_abs_error:.6f}")
    print(
        "efficiency residual  : "
        f"exact={exact.efficiency_residual:.3e}  tmc={mc.efficiency_residual:.3e}"
    )
    return 0


def _value_spec(args: argparse.Namespace) -> JobSpec:
    # `--features` exists only on the tabular estimators; the knn subparser has no such flag.
    raw_features: str | None = getattr(args, "features", None)
    features = tuple(part.strip() for part in raw_features.split(",")) if raw_features else None
    payload: dict[str, object] = {
        "estimator": args.estimator,
        "data": str(args.data),
        "seed": args.seed,
        "validation_fraction": args.validation_fraction,
        "policy": args.policy,
    }
    if args.estimator == "knn":
        payload.update(
            {
                "labels": args.labels,
                "k": args.k,
                "max_queries": args.max_queries,
                "query_batch_size": args.query_batch_size,
                "backend": args.backend,
                "precision": args.precision,
                "sybil_epsilon": args.sybil_epsilon,
            }
        )
    else:
        payload.update(
            {
                "label_column": args.label_column,
                "feature_columns": list(features) if features else None,
                "model": args.model,
                "ridge_alpha": args.ridge_alpha,
            }
        )
    if args.estimator == "tmc":
        payload.update(
            {
                "n_permutations": args.permutations,
                "workers": args.workers,
                "truncation": args.truncation,
                "eps": args.eps,
                "checkpoint": not args.no_checkpoint,
            }
        )
    return JobSpec.from_dict(payload)


def _print_values(table: ValuesTable, limit: int = 12) -> None:
    order = sorted(range(table.n), key=lambda index: -float(table.phi[index]))
    print(f"{'rank':>5}  {'row_id':>16}  {'phi':>14}  {'stderr':>12}")
    for rank, index in enumerate(order[:limit], start=1):
        error = float(table.stderr[index])
        error_text = "n/a" if not np.isfinite(error) else f"{error:.6f}"
        print(
            f"{rank:>5}  {table.row_ids[index]:>16}  "
            f"{float(table.phi[index]):>14.6f}  {error_text:>12}"
        )
    if table.n > limit:
        print(f"... {table.n - limit} more rows")


def _run_value(args: argparse.Namespace, home: Path) -> int:
    spec = _value_spec(args)
    result = run_job(spec, home=home)
    if args.output is not None:
        write_values(args.output, result.table)
    if args.manifest is not None:
        write_manifest(args.manifest, result.manifest)
    _print_values(result.table)
    print()
    print(f"job              : {result.job_id}")
    print(f"rows             : {result.table.n}")
    print(f"values           : {result.values_path}")
    print(f"manifest         : {result.manifest_path}")
    data_block = result.manifest.get("data")
    if not isinstance(data_block, dict):
        raise ManifestError("manifest has no data block")
    print(f"merkle root      : {data_block.get('merkle_root')}")
    print(f"self SHA-256     : {result.manifest['self_sha256']}")
    print(f"reused           : {result.reused}")
    return 0


def _read_contributors(path: Path, row_ids: Sequence[str]) -> tuple[str, ...]:
    """Map each row id to its payee address; every row must be assigned exactly once."""
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or not {"row_id", "contributor"} <= set(reader.fieldnames):
            raise SystemExit(f"{path}: needs columns row_id,contributor")
        mapping: dict[str, str] = {}
        for record in reader:
            row_id = (record["row_id"] or "").strip()
            if row_id in mapping:
                raise SystemExit(f"{path}: row {row_id} listed twice")
            mapping[row_id] = (record["contributor"] or "").strip()
    unknown = sorted(set(mapping) - set(row_ids))
    if unknown:
        raise SystemExit(f"{path}: {len(unknown)} row(s) not in the values file, e.g. {unknown[0]}")
    missing = [row_id for row_id in row_ids if row_id not in mapping]
    if missing:
        raise SystemExit(f"{path}: no contributor for {len(missing)} row(s), e.g. {missing[0]}")
    return tuple(mapping[row_id] for row_id in row_ids)


def _run_manifest(args: argparse.Namespace) -> int:
    if args.manifest_command == "build":
        table = read_values(args.values)
        if args.contributors is not None:
            table = replace(
                table, contributors=_read_contributors(args.contributors, table.row_ids)
            )
        policy = cast(PayoutPolicy, args.policy or "clamp")
        manifest = build_manifest(table, policy=policy)
        verification = verify_manifest(manifest)
        write_manifest(args.out, manifest)
        print(f"manifest         : {args.out}")
        print(f"rows             : {verification.n_rows}")
        print(f"merkle root      : {verification.merkle_root}")
        print(f"self SHA-256     : {verification.self_sha256}")
        return 0

    manifest = load_manifest(args.manifest)
    if args.manifest_command == "verify":
        if args.embeddings is None and args.labels is None:
            verification = verify_manifest(manifest)
            print("checked          : internal consistency only (no raw data)")
            print("note             : this is a structural check. A forged phi with recomputed")
            print("                   hashes passes it. Pass --embeddings and --labels to")
            print("                   re-execute the kNN valuation from the raw files.")
            print(f"OK: {verification.n_rows} rows")
            print(f"merkle root      : {verification.merkle_root}")
            print(f"self SHA-256     : {verification.self_sha256}")
            return 0
        if args.embeddings is None or args.labels is None:
            print("error: --embeddings and --labels must be given together", file=sys.stderr)
            return 2
        report = verify_knn_files(manifest, args.embeddings, args.labels)
        print("checked          : internal consistency + independent re-execution from raw files")
        print(f"OK: {report.n_rows} rows re-executed")
        print(f"max |dphi|       : {report.max_abs_phi_error:.3e}")
        print(f"max payout dbps  : {report.max_bps_delta}")
        print(f"merkle root      : {report.manifest.merkle_root}")
        return 0

    proof = proof_for_row(manifest, args.row)
    rows = manifest.get("rows")
    if not isinstance(rows, list):
        raise ManifestError("rows must be a list")
    row_hash = ""
    for row in rows:
        if isinstance(row, dict) and row.get("row_id") == args.row:
            row_hash = str(row.get("row_sha256", ""))
            break
    root = ""
    data_block = manifest.get("data")
    if isinstance(data_block, dict):
        root = str(data_block.get("merkle_root", ""))
    valid = verify_inclusion(row_hash, proof, root)
    print(
        canonical_dumps(
            {
                "row_id": args.row,
                "row_sha256": row_hash,
                "proof": [{"side": step.side, "hash": step.hash} for step in proof],
                "merkle_root": root,
                "valid": valid,
            }
        )
    )
    return 0 if valid else 1


def _run_prune(args: argparse.Namespace) -> int:
    table = read_values(args.values)
    drop_negative = bool(args.drop_negative)
    if not drop_negative and args.drop_bottom_pct is None and args.threshold is None:
        drop_negative = True
    plan = plan_prune(
        table,
        drop_negative=drop_negative,
        drop_bottom_pct=args.drop_bottom_pct,
        threshold=args.threshold,
    )
    keep = tuple(sorted(row_position(table.row_ids[index]) for index in plan.keep_indices()))
    embeddings = args.labels is not None or args.data.suffix.lower() == ".npy"
    if embeddings:
        if args.data.suffix.lower() != ".npy":
            raise PruneError("--labels is only valid when --data is a .npy vector file")
        if args.labels is None:
            raise PruneError("--labels is required when --data is .npy vectors")
        if args.out_labels is None:
            raise PruneError("--out-labels is required when pruning embeddings")
        write_pruned_embeddings(args.data, args.labels, args.out_data, args.out_labels, keep)
    else:
        if args.out_labels is not None:
            raise PruneError("--out-labels is only valid for embedding data")
        write_pruned_csv(args.data, args.out_data, keep)

    report = dict(plan.report)
    report["values"] = str(args.values)
    outputs: dict[str, str] = {"data": str(args.out_data)}
    if args.out_labels is not None:
        outputs["labels"] = str(args.out_labels)
    report["outputs"] = outputs
    if args.report is not None:
        write_prune_report(args.report, report)

    print(f"policy           : {report['policy']}")
    print(f"threshold        : {report['threshold']}")
    print(f"rows total       : {report['rows_total']}")
    print(f"rows kept        : {report['rows_kept']}")
    print(f"rows removed     : {report['rows_removed']}")
    print(f"removed fraction : {cast(float, report['removed_fraction']):.3f}")
    print(f"value recovered  : {cast(float, report['value_recovered']):.6f}")
    print(f"dataset          : {args.out_data}")
    if args.report is not None:
        print(f"report           : {args.report}")
    return 0


def _run_cache(args: argparse.Namespace, home: Path) -> int:
    path = args.path if args.path is not None else home / "cache.sqlite"
    with SqliteValueCache(path) as cache:
        stats = cache.stats()
    print(f"cache            : {path}")
    print(f"entries          : {int(stats['entries'])}")
    print(f"hits / misses    : {int(stats['hits'])} / {int(stats['misses'])}")
    print(f"hit rate         : {stats['hit_rate']:.3f}")
    return 0


def _is_loopback(host: str) -> bool:
    return host in {"127.0.0.1", "localhost", "::1"}


def _run_serve(args: argparse.Namespace, parser: argparse.ArgumentParser, home: Path) -> int:
    import os

    token = args.token or os.environ.get("DSHAP_AUTH_TOKEN")
    if not _is_loopback(args.host) and not token:
        parser.error("refusing to bind a non-loopback address without DSHAP_AUTH_TOKEN")
    try:
        from dshap.api import create_app
    except ImportError:
        print("the API extra is not installed; run: uv sync --extra api", file=sys.stderr)
        return 1
    app = create_app(
        home=home,
        token=token,
        data_root=args.data_root,
        bind_host=args.host,
    )
    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


def main(argv: Sequence[str] | None = None) -> int:  # noqa: RET503 - argparse.error is NoReturn
    """Entry point for the ``dshap`` console script."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    home = args.home if args.home is not None else default_home()
    home = Path(home)

    try:
        if args.command == "demo":
            n = int(args.n)
            permutations = int(args.permutations)
            seed = int(args.seed)
            if n < 1:
                parser.error("--n must be positive")
            if permutations < 1:
                parser.error("--permutations must be positive")
            if seed < 0:
                parser.error("--seed must be non-negative")
            return _run_demo(n, permutations, seed)
        if args.command == "value":
            return _run_value(args, home)
        if args.command == "manifest":
            return _run_manifest(args)
        if args.command == "prune":
            return _run_prune(args)
        if args.command == "cache":
            return _run_cache(args, home)
        if args.command == "serve":
            return _run_serve(args, parser, home)
    except (
        AdmissionError,
        EmbeddingError,
        FileNotFoundError,
        IngestError,
        JobConflictError,
        JobError,
        ManifestError,
        ModelError,
        PruneError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    parser.error(f"unknown command {args.command!r}")
