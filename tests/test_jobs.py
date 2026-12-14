"""Jobs: one execution path, content-addressed idempotency, admission control."""

from __future__ import annotations

import numpy as np
import pytest

from dshap.jobs import (
    AdmissionError,
    JobConflictError,
    JobError,
    JobSpec,
    JobStore,
    execute,
    run_job,
)
from dshap.manifest import ManifestError, verify_manifest
from dshap.results import read_values


def exact_spec(csv_path, **overrides):
    payload = {
        "estimator": "exact",
        "data": str(csv_path),
        "label_column": "label",
        "model": "ridge",
        "validation_fraction": 0.25,
        "seed": 1,
    }
    payload.update(overrides)
    return JobSpec.from_dict(payload)


def tmc_spec(csv_path, **overrides):
    payload = {
        "estimator": "tmc",
        "data": str(csv_path),
        "label_column": "label",
        "model": "centroid",
        "validation_fraction": 0.25,
        "n_permutations": 40,
        "seed": 2,
        "workers": 1,
        "checkpoint": True,
    }
    payload.update(overrides)
    return JobSpec.from_dict(payload)


def knn_spec(vectors, labels, **overrides):
    payload = {
        "estimator": "knn",
        "data": str(vectors),
        "labels": str(labels),
        "k": 3,
        "validation_fraction": 0.25,
        "seed": 3,
    }
    payload.update(overrides)
    return JobSpec.from_dict(payload)


def test_exact_job_writes_values_and_a_verifiable_manifest(make_csv, tmp_path):
    spec = exact_spec(make_csv(n=12))
    result = run_job(spec, home=tmp_path / "state")
    assert result.table.n == 9
    assert result.values_path.exists()
    assert result.manifest_path.exists()
    assert verify_manifest(result.manifest).n_rows == 9
    record = JobStore(tmp_path / "state").get(result.job_id)
    assert record is not None
    assert record.status == "completed"
    assert record.result is not None
    assert record.result["row_count"] == 9


def test_identical_submission_reuses_the_completed_job(make_csv, tmp_path):
    spec = exact_spec(make_csv(n=12))
    first = run_job(spec, home=tmp_path / "state")
    first_bytes = read_values(first.values_path).phi.tobytes()
    second = run_job(spec, home=tmp_path / "state")
    assert second.reused is True
    assert second.job_id == first.job_id
    assert read_values(second.values_path).phi.tobytes() == first_bytes


def test_reuse_verifies_the_manifest_instead_of_trusting_it(make_csv, tmp_path):
    spec = exact_spec(make_csv(n=12))
    home = tmp_path / "state"
    first = run_job(spec, home=home)
    manifest = first.manifest_path.read_text(encoding="utf-8")
    first.manifest_path.write_text(manifest.replace('"phi":', '"phi": 1', 1), encoding="utf-8")
    with pytest.raises(ManifestError):
        run_job(spec, home=home)


def test_result_carries_the_hash_computed_by_the_registry(make_csv, tmp_path):
    spec = exact_spec(make_csv(n=12))
    home = tmp_path / "state"
    result = run_job(spec, home=home)
    record = JobStore(home).get(result.job_id)
    assert record is not None
    assert result.config_hash == record.config_hash
    assert result.summary()["config_hash"] == result.config_hash


def test_cache_namespace_includes_knn_parameters(make_csv, make_embeddings, tmp_path):
    vectors, labels = make_embeddings(n=12)
    assert (
        knn_spec(vectors, labels, k=3).cache_namespace()
        != knn_spec(vectors, labels, k=5).cache_namespace()
    )
    path = make_csv(n=12)
    assert tmc_spec(path, k=3).cache_namespace() == tmc_spec(path, k=5).cache_namespace()


def test_requested_knn_batch_larger_than_the_query_set_is_clamped(make_embeddings, tmp_path):
    vectors, labels = make_embeddings(n=30)
    spec = knn_spec(vectors, labels, query_batch_size=10_000)
    result = run_job(spec, home=tmp_path / "state")
    assert result.table.n == 22
    assert result.table.metadata["diagnostics"]["query_batch_size"] == 8


def test_running_row_is_reclaimed_after_a_crash(make_csv, tmp_path):
    spec = exact_spec(make_csv(n=12))
    home = tmp_path / "state"
    store = JobStore(home)
    record = store.submit(spec)
    store.mark_running(record.job_id)
    assert store.get(record.job_id).status == "running"

    # A killed process leaves ``running`` behind; rerunning must reclaim it,
    # not refuse it. Checkpoints make the replay safe.
    result = run_job(spec, home=home, store=store)
    assert result.reused is False
    assert result.job_id == record.job_id
    completed = store.get(record.job_id)
    assert completed.status == "completed"
    assert completed.result is not None


def test_editing_the_data_changes_the_job_identity(make_csv, tmp_path):
    path = make_csv(n=12)
    first = exact_spec(path).config_hash()
    path.write_text(path.read_text(encoding="utf-8") + "9,9,9,class1\n", encoding="utf-8")
    assert exact_spec(path).config_hash() != first


def test_tmc_job_is_seed_deterministic_and_verifiable(make_csv, tmp_path):
    spec = tmc_spec(make_csv(n=24))
    first = run_job(spec, home=tmp_path / "a")
    second = run_job(spec, home=tmp_path / "b")
    assert first.table.phi.tobytes() == second.table.phi.tobytes()
    assert verify_manifest(first.manifest).n_rows == 18
    diagnostics = first.table.metadata["diagnostics"]
    assert diagnostics["n_permutations"] == 40
    assert diagnostics["truncation_rate"] == 0.0


def test_worker_count_does_not_change_a_job_result(make_csv, tmp_path):
    path = make_csv(n=16)
    serial = run_job(tmc_spec(path, workers=1), home=tmp_path / "serial")
    parallel = run_job(tmc_spec(path, workers=3, checkpoint=False), home=tmp_path / "parallel")
    assert serial.table.phi.tobytes() == parallel.table.phi.tobytes()
    assert serial.table.stderr.tobytes() == parallel.table.stderr.tobytes()


def test_knn_job_writes_exact_values(make_embeddings, tmp_path):
    vectors, labels = make_embeddings(n=30)
    result = run_job(knn_spec(vectors, labels), home=tmp_path / "state")
    assert result.table.n == 22
    assert np.all(np.isfinite(result.table.phi))
    assert verify_manifest(result.manifest).n_rows == 22
    assert result.table.metadata["diagnostics"]["branch"] == "recurrence"


def test_admission_is_checked_before_compute(make_csv, tmp_path):
    spec = exact_spec(make_csv(n=12))
    with pytest.raises(AdmissionError, match="budget"):
        execute(spec, home=tmp_path / "state", max_memory_bytes=1)


def test_row_cap_is_checked(make_csv, tmp_path):
    spec = exact_spec(make_csv(n=12))
    with pytest.raises(AdmissionError, match="rows"):
        execute(spec, home=tmp_path / "state", max_rows=2)


def test_failed_job_is_recorded_and_can_be_retried(make_csv, tmp_path):
    path = make_csv(n=40)
    spec = exact_spec(path)
    with pytest.raises(ValueError, match="n <="):
        run_job(spec, home=tmp_path / "state")
    store = JobStore(tmp_path / "state")
    record = store.submit(spec)
    assert record.status == "failed"
    assert record.error is not None
    assert record.error.startswith("ValueError")


def test_unknown_fields_are_rejected():
    with pytest.raises(JobError, match="unknown job fields"):
        JobSpec.from_dict(
            {
                "estimator": "exact",
                "data": "x.csv",
                "label_column": "y",
                "import_path": "os.system",
            }
        )


def test_invalid_combinations_are_rejected(make_csv):
    with pytest.raises(JobError, match="label-column"):
        JobSpec.from_dict({"estimator": "exact", "data": "x.csv"})
    with pytest.raises(JobError, match="labels"):
        JobSpec.from_dict({"estimator": "knn", "data": "x.npy"})
    with pytest.raises(JobError, match="unknown model"):
        JobSpec.from_dict(
            {
                "estimator": "exact",
                "data": "x.csv",
                "label_column": "y",
                "model": "pickle",
            }
        )


# ---------------------------------------------------------------------------
# Cross-process exclusion
# ---------------------------------------------------------------------------
#
# Two processes that submit the same spec share one run directory. The values
# file survives that (atomic rename), but the TMC checkpoint is an append-only
# log, so two writers can interleave a torn record. The run-directory lock is
# what makes "one executor per job" true instead of merely likely.


def test_lock_module_refuses_a_second_holder(tmp_path):
    from dshap.lock import LockUnavailableError, exclusive_lock

    path = tmp_path / "job" / ".lock"
    with exclusive_lock(path), pytest.raises(LockUnavailableError), exclusive_lock(path):
        pytest.fail("second acquisition must not succeed")
    # Released on exit, so the next holder gets it.
    with exclusive_lock(path):
        pass


def test_lock_message_is_propagated(tmp_path):
    from dshap.lock import LockUnavailableError, exclusive_lock

    path = tmp_path / ".lock"
    with (
        exclusive_lock(path),
        pytest.raises(LockUnavailableError, match="custom detail"),
        exclusive_lock(path, message="custom detail"),
    ):
        pass


def test_concurrent_run_of_one_job_is_refused(make_csv, tmp_path):
    from dshap.lock import exclusive_lock

    data = make_csv(n=8, dim=2)
    spec = tmc_spec(data)
    home = tmp_path / "home"
    store = JobStore(home)
    record = store.submit(spec)

    lock_path = home / "runs" / record.job_id / ".lock"
    with exclusive_lock(lock_path), pytest.raises(JobConflictError, match="already running"):
        run_job(spec, home=home)

    # The refused attempt must not leave the job stranded as failed.
    assert JobStore(home).get(record.job_id).status in {"queued", "running"}

    # Once the lock is free the same job runs and is recorded as completed.
    result = run_job(spec, home=home)
    assert result.reused is False
    assert JobStore(home).get(record.job_id).status == "completed"


def test_a_crashed_run_is_still_reclaimable(make_csv, tmp_path):
    """A killed process leaves a ``running`` row but no lock, so it can resume."""
    data = make_csv(n=8, dim=2)
    spec = tmc_spec(data, checkpoint=True)
    home = tmp_path / "home"
    store = JobStore(home)
    record = store.submit(spec)
    store.mark_running(record.job_id)  # simulate a crash mid-run

    result = run_job(spec, home=home)
    assert result.table.n >= 1
    assert JobStore(home).get(record.job_id).status == "completed"


def test_two_distinct_jobs_run_fine_in_sequence(make_csv, tmp_path):
    data = make_csv(n=8, dim=2)
    home = tmp_path / "home"
    first = run_job(tmc_spec(data, n_permutations=10), home=home)
    second = run_job(tmc_spec(data, n_permutations=12), home=home)
    assert first.job_id != second.job_id
    assert not (home / "runs" / first.job_id / ".lock").is_dir()


# ---------------------------------------------------------------------------
# Analytical parameter bounds
# ---------------------------------------------------------------------------
#
# Admission control prices memory. It does not price *time*, and n_permutations
# is free in memory terms while costing an unbounded amount of CPU in the single
# execution slot. These knobs are therefore bounded explicitly.


@pytest.mark.parametrize(
    "overrides, field",
    [
        ({"n_permutations": 10**9}, "n_permutations"),
        ({"n_permutations": 0}, "n_permutations"),
        ({"workers": 10_000}, "workers"),
    ],
)
def test_absurd_tmc_parameters_are_rejected(make_csv, overrides, field):
    data = make_csv(n=8, dim=2)
    with pytest.raises(JobError, match=field):
        tmc_spec(data, **overrides)


def test_absurd_knn_parameters_are_rejected(make_embeddings):
    vectors, labels = make_embeddings(n=8, dim=3)
    payload = {
        "estimator": "knn",
        "data": str(vectors),
        "labels": str(labels),
        "max_queries": 10**9,
    }
    with pytest.raises(JobError, match="max_queries"):
        JobSpec.from_dict(payload)

    payload["max_queries"] = None
    payload["k"] = 10**7
    with pytest.raises(JobError, match="k must be"):
        JobSpec.from_dict(payload)


def test_reasonable_parameters_still_validate(make_csv):
    data = make_csv(n=8, dim=2)
    spec = tmc_spec(data, n_permutations=10_000, workers=4)
    assert spec.n_permutations == 10_000
    assert spec.workers == 4


def test_knn_admission_is_decided_before_any_values_are_loaded(
    make_embeddings, tmp_path, monkeypatch
):
    """A kNN job over budget is refused from the .npy header, never read into RAM."""
    import dshap.jobs as jobs

    vectors, labels = make_embeddings(n=40)

    def boom(*args, **kwargs):
        raise AssertionError("values were loaded before admission")

    monkeypatch.setattr(jobs, "read_embeddings", boom)
    with pytest.raises(AdmissionError, match="budget"):
        execute(knn_spec(vectors, labels), home=tmp_path / "state", max_memory_bytes=1)


def test_tabular_admission_is_decided_before_the_csv_is_parsed(make_csv, tmp_path, monkeypatch):
    import dshap.jobs as jobs

    path = make_csv(n=12)

    def boom(*args, **kwargs):
        raise AssertionError("features were parsed before admission")

    monkeypatch.setattr(jobs, "read_csv", boom)
    with pytest.raises(AdmissionError, match="budget"):
        execute(exact_spec(path), home=tmp_path / "state", max_memory_bytes=1)


def test_input_changed_after_submission_is_refused(make_embeddings, tmp_path):
    vectors, labels = make_embeddings(n=24)
    spec = knn_spec(vectors, labels)
    expected = spec.input_sha256()
    data = np.load(vectors)
    data[0, 0] += 1.0
    np.save(vectors, data)
    with pytest.raises(JobError, match="changed after the job was submitted"):
        execute(spec, home=tmp_path / "state", expected_inputs=expected)


def test_unchanged_inputs_pass_the_submission_check(make_embeddings, tmp_path):
    vectors, labels = make_embeddings(n=24)
    spec = knn_spec(vectors, labels)
    result = execute(spec, home=tmp_path / "state", expected_inputs=spec.input_sha256())
    assert result.table.n == 18


def test_engine_version_is_part_of_job_and_cache_identity(make_embeddings, monkeypatch):
    import dshap.jobs as jobs

    vectors, labels = make_embeddings(n=24)
    spec = knn_spec(vectors, labels)
    before = (spec.config_hash(), spec.cache_namespace())
    monkeypatch.setattr(jobs, "__version__", "99.0.0")
    after = (spec.config_hash(), spec.cache_namespace())
    assert before[0] != after[0]
    assert before[1] != after[1]
