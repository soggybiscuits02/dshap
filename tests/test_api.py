"""HTTP transport: auth, containment, idempotency, and real artifacts."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from dshap.api import create_app
from dshap.manifest import verify_manifest

TOKEN = "test-token"
HEADERS = {"Authorization": f"Bearer {TOKEN}"}


def payload_for(csv_path, **overrides):
    payload = {
        "estimator": "exact",
        "data": str(csv_path),
        "label_column": "label",
        "model": "centroid",
        "validation_fraction": 0.25,
        "seed": 0,
    }
    payload.update(overrides)
    return payload


def make_client(
    tmp_path, *, data_root=None, max_memory_bytes=None, token=TOKEN, max_body_bytes=1_048_576
):
    app = create_app(
        home=tmp_path / "state",
        data_root=data_root or (tmp_path / "inputs"),
        token=token,
        max_memory_bytes=max_memory_bytes,
        max_body_bytes=max_body_bytes,
    )
    return TestClient(app)


def test_health_requires_the_bearer_token(tmp_path):
    client = make_client(tmp_path)
    assert client.get("/health").status_code == 401
    response = client.get("/health", headers=HEADERS)
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_submit_reads_values_manifest_and_proof(make_csv, tmp_path):
    data_root = tmp_path / "inputs"
    data_root.mkdir()
    csv_path = make_csv(name="inputs/data.csv", n=12)
    client = make_client(tmp_path, data_root=data_root)

    submitted = client.post("/v1/jobs", json=payload_for(csv_path), headers=HEADERS)
    assert submitted.status_code == 200, submitted.text
    summary = submitted.json()
    assert summary["status"] == "completed"
    job_id = summary["job_id"]

    values = client.get(f"/v1/jobs/{job_id}/values", headers=HEADERS)
    assert values.status_code == 200
    assert len(values.json()["rows"]) == 9

    manifest = client.get(f"/v1/jobs/{job_id}/manifest", headers=HEADERS)
    assert manifest.status_code == 200
    assert verify_manifest(manifest.json()).n_rows == 9

    row_id = manifest.json()["rows"][0]["row_id"]
    proof = client.get(f"/v1/jobs/{job_id}/proof/{row_id}", headers=HEADERS)
    assert proof.status_code == 200
    assert proof.json()["valid"] is True


def test_identical_submission_returns_the_same_job(make_csv, tmp_path):
    data_root = tmp_path / "inputs"
    data_root.mkdir()
    csv_path = make_csv(name="inputs/data.csv", n=12)
    client = make_client(tmp_path, data_root=data_root)
    first = client.post("/v1/jobs", json=payload_for(csv_path), headers=HEADERS).json()
    second = client.post("/v1/jobs", json=payload_for(csv_path), headers=HEADERS).json()
    assert first["job_id"] == second["job_id"]
    assert second["reused"] is True


def test_proof_endpoint_rejects_a_tampered_manifest(make_csv, tmp_path):
    data_root = tmp_path / "inputs"
    data_root.mkdir()
    csv_path = make_csv(name="inputs/data.csv", n=12)
    client = make_client(tmp_path, data_root=data_root)
    summary = client.post("/v1/jobs", json=payload_for(csv_path), headers=HEADERS).json()
    job_id = summary["job_id"]

    manifest_path = tmp_path / "state" / "runs" / job_id / "manifest.json"
    manifest_path.write_text(
        manifest_path.read_text(encoding="utf-8").replace('"phi":', '"phi": 1', 1),
        encoding="utf-8",
    )
    response = client.get(f"/v1/jobs/{job_id}/proof/row-000000", headers=HEADERS)
    assert response.status_code == 404


def test_oversized_request_body_is_rejected_before_parsing(tmp_path):
    client = make_client(tmp_path, max_body_bytes=1_024)
    response = client.post(
        "/v1/jobs",
        content=b"{" + b" " * 2_000 + b"}",
        headers={**HEADERS, "Content-Type": "application/json"},
    )
    assert response.status_code == 413


def test_paths_outside_the_data_root_are_refused(make_csv, tmp_path):
    data_root = tmp_path / "inputs"
    data_root.mkdir()
    outside = make_csv(name="outside.csv", n=12)
    client = make_client(tmp_path, data_root=data_root)
    response = client.post("/v1/jobs", json=payload_for(outside), headers=HEADERS)
    assert response.status_code == 403


def test_memory_budget_is_rejected_with_413(make_csv, tmp_path):
    data_root = tmp_path / "inputs"
    data_root.mkdir()
    csv_path = make_csv(name="inputs/data.csv", n=12)
    client = make_client(tmp_path, data_root=data_root, max_memory_bytes=1)
    response = client.post("/v1/jobs", json=payload_for(csv_path), headers=HEADERS)
    assert response.status_code == 413


def test_unknown_fields_are_rejected(make_csv, tmp_path):
    data_root = tmp_path / "inputs"
    data_root.mkdir()
    csv_path = make_csv(name="inputs/data.csv", n=12)
    client = make_client(tmp_path, data_root=data_root)
    body = payload_for(csv_path)
    body["python_import"] = "os.system"
    response = client.post("/v1/jobs", json=body, headers=HEADERS)
    assert response.status_code == 400


def test_non_loopback_bind_without_a_token_fails_closed(tmp_path):
    with pytest.raises(RuntimeError, match="loopback"):
        create_app(home=tmp_path / "state", bind_host="0.0.0.0", token=None)


def test_listing_jobs_and_missing_jobs(make_csv, tmp_path):
    data_root = tmp_path / "inputs"
    data_root.mkdir()
    csv_path = make_csv(name="inputs/data.csv", n=12)
    client = make_client(tmp_path, data_root=data_root)
    client.post("/v1/jobs", json=payload_for(csv_path), headers=HEADERS)
    listing = client.get("/v1/jobs", headers=HEADERS)
    assert listing.status_code == 200
    assert len(listing.json()["jobs"]) == 1
    assert client.get("/v1/jobs/does-not-exist", headers=HEADERS).status_code == 404


def test_prune_endpoint_writes_a_filtered_dataset(make_csv, tmp_path):
    data_root = tmp_path / "inputs"
    data_root.mkdir()
    csv_path = make_csv(name="inputs/data.csv", n=12)
    client = make_client(tmp_path, data_root=data_root)
    job = client.post("/v1/jobs", json=payload_for(csv_path), headers=HEADERS).json()
    response = client.post(
        f"/v1/jobs/{job['job_id']}/prune",
        json={"policy": "bottom-pct", "drop_bottom_pct": 20},
        headers=HEADERS,
    )
    assert response.status_code == 200
    report = response.json()
    assert report["rows_total"] == 9
    assert report["rows_removed"] == 2
    assert Path(report["outputs"]["data"]).exists()
    assert Path(report["outputs"]["values"]).exists()


def test_prune_endpoint_rejects_an_unknown_policy(make_csv, tmp_path):
    data_root = tmp_path / "inputs"
    data_root.mkdir()
    csv_path = make_csv(name="inputs/data.csv", n=12)
    client = make_client(tmp_path, data_root=data_root)
    job = client.post("/v1/jobs", json=payload_for(csv_path), headers=HEADERS).json()
    response = client.post(
        f"/v1/jobs/{job['job_id']}/prune",
        json={"policy": "delete-everything"},
        headers=HEADERS,
    )
    assert response.status_code == 400


def test_prune_endpoint_rejects_fields_that_do_not_match_the_policy(make_csv, tmp_path):
    data_root = tmp_path / "inputs"
    data_root.mkdir()
    csv_path = make_csv(name="inputs/data.csv", n=12)
    client = make_client(tmp_path, data_root=data_root)
    job = client.post("/v1/jobs", json=payload_for(csv_path), headers=HEADERS).json()
    for body in (
        {"policy": "negative", "threshold": 0.0},
        {"policy": "bottom-pct", "drop_bottom_pct": 20, "threshold": 0.0},
        {"drop_bottom_pct": 20},
    ):
        response = client.post(
            f"/v1/jobs/{job['job_id']}/prune",
            json=body,
            headers=HEADERS,
        )
        assert response.status_code == 400, body


# ---------------------------------------------------------------------------
# Background execution, cancellation, and the proof index
# ---------------------------------------------------------------------------


def _wait_for_status(client, job_id, *, statuses=("completed", "failed"), tries=200):
    import time

    for _ in range(tries):
        response = client.get(f"/v1/jobs/{job_id}", headers=HEADERS)
        assert response.status_code == 200
        body = response.json()
        if body["status"] in statuses:
            return body
        time.sleep(0.02)
    raise AssertionError(f"job {job_id} never reached {statuses}: {body}")


def test_background_submission_returns_202_and_completes(make_csv, tmp_path):
    data_root = tmp_path / "inputs"
    data_root.mkdir()
    data = make_csv(name="inputs/data.csv", n=8, dim=3)
    client = make_client(tmp_path, data_root=data_root)

    response = client.post("/v1/jobs?background=true", json=payload_for(data), headers=HEADERS)
    assert response.status_code == 202
    accepted = response.json()
    assert accepted["status"] in {"queued", "running"}
    assert accepted["poll"] == f"/v1/jobs/{accepted['job_id']}"

    final = _wait_for_status(client, accepted["job_id"])
    assert final["status"] == "completed"
    assert final["result"]["row_count"] >= 1

    # The artifacts are real, exactly as for the synchronous path.
    manifest = client.get(f"/v1/jobs/{accepted['job_id']}/manifest", headers=HEADERS)
    assert manifest.status_code == 200
    verify_manifest(manifest.json())


def test_background_resubmission_of_a_finished_job_is_answered_inline(make_csv, tmp_path):
    data_root = tmp_path / "inputs"
    data_root.mkdir()
    data = make_csv(name="inputs/data.csv", n=8, dim=3)
    client = make_client(tmp_path, data_root=data_root)

    first = client.post("/v1/jobs?background=true", json=payload_for(data), headers=HEADERS)
    _wait_for_status(client, first.json()["job_id"])

    again = client.post("/v1/jobs?background=true", json=payload_for(data), headers=HEADERS)
    # Already computed: no queueing, the summary comes back immediately.
    assert again.status_code == 200
    assert again.json()["reused"] is True


def test_cancelling_a_running_job_is_refused(make_csv, tmp_path):
    data_root = tmp_path / "inputs"
    data_root.mkdir()
    data = make_csv(name="inputs/data.csv", n=8, dim=3)
    client = make_client(tmp_path, data_root=data_root)
    accepted = client.post("/v1/jobs?background=true", json=payload_for(data), headers=HEADERS)
    job_id = accepted.json()["job_id"]
    _wait_for_status(client, job_id)

    response = client.post(f"/v1/jobs/{job_id}/cancel", headers=HEADERS)
    assert response.status_code == 409
    assert "already completed" in response.json()["detail"]


def test_cancel_unknown_job_is_404(tmp_path):
    client = make_client(tmp_path)
    assert client.post("/v1/jobs/nope/cancel", headers=HEADERS).status_code == 404


def test_cancel_marks_a_queued_job_failed(make_csv, tmp_path):
    """A job cancelled before it starts must not run later under the same id."""
    data_root = tmp_path / "inputs"
    data_root.mkdir()
    data = make_csv(name="inputs/data.csv", n=8, dim=3)
    client = make_client(tmp_path, data_root=data_root)
    app = client.app

    # Submit through the store directly so the job is queued but not enqueued.
    from dshap.jobs import JobSpec, JobStore

    store: JobStore = app.state.store
    spec = JobSpec.from_dict(payload_for(data))
    record = store.submit(spec)

    response = client.post(f"/v1/jobs/{record.job_id}/cancel", headers=HEADERS)
    assert response.status_code == 200
    assert response.json()["cancelled"] is True
    assert client.get(f"/v1/jobs/{record.job_id}", headers=HEADERS).json()["status"] == "failed"

    # Resubmitting the same content re-uses the row and re-runs it (a failed row
    # is reclaimable), so cancellation is not a permanent tombstone.
    rerun = client.post("/v1/jobs", json=payload_for(data), headers=HEADERS)
    assert rerun.status_code == 200
    assert rerun.json()["status"] == "completed"


def test_proof_endpoint_reuses_the_index_and_stays_consistent(make_csv, tmp_path):
    data_root = tmp_path / "inputs"
    data_root.mkdir()
    data = make_csv(name="inputs/data.csv", n=10, dim=3)
    client = make_client(tmp_path, data_root=data_root)
    job_id = client.post("/v1/jobs", json=payload_for(data), headers=HEADERS).json()["job_id"]

    manifest = client.get(f"/v1/jobs/{job_id}/manifest", headers=HEADERS).json()
    root = manifest["data"]["merkle_root"]

    proofs = {}
    for row in manifest["rows"]:
        response = client.get(f"/v1/jobs/{job_id}/proof/{row['row_id']}", headers=HEADERS)
        assert response.status_code == 200
        body = response.json()
        assert body["valid"] is True
        assert body["merkle_root"] == root
        assert body["row_sha256"] == row["row_sha256"]
        proofs[row["row_id"]] = body["proof"]

    # A second pass hits the cached index and returns identical bytes.
    for row_id, proof in proofs.items():
        again = client.get(f"/v1/jobs/{job_id}/proof/{row_id}", headers=HEADERS).json()
        assert again["proof"] == proof


def test_proof_for_unknown_row_is_404(make_csv, tmp_path):
    data_root = tmp_path / "inputs"
    data_root.mkdir()
    data = make_csv(name="inputs/data.csv", n=6, dim=2)
    client = make_client(tmp_path, data_root=data_root)
    job_id = client.post("/v1/jobs", json=payload_for(data), headers=HEADERS).json()["job_id"]
    response = client.get(f"/v1/jobs/{job_id}/proof/not-a-row", headers=HEADERS)
    assert response.status_code == 404


# ---------------------------------------------------------------------------
# Bounded, restart-safe background queue
# ---------------------------------------------------------------------------


def _blocking_run_job(monkeypatch):
    """Hold the worker inside its first job until the test releases it."""
    import threading

    import dshap.api as api

    started = threading.Event()
    release = threading.Event()
    real = api.run_job

    def gated(spec, **kwargs):
        started.set()
        release.wait(30)
        return real(spec, **kwargs)

    monkeypatch.setattr(api, "run_job", gated)
    return started, release


def test_full_queue_answers_503_and_records_the_refusal(make_csv, tmp_path, monkeypatch):
    data_root = tmp_path / "inputs"
    data_root.mkdir()
    data = make_csv(name="inputs/data.csv")
    started, release = _blocking_run_job(monkeypatch)
    app = create_app(home=tmp_path / "state", data_root=data_root, token=TOKEN, max_queued=1)
    client = TestClient(app)

    first = client.post("/v1/jobs?background=true", json=payload_for(data, seed=1), headers=HEADERS)
    assert first.status_code == 202
    assert started.wait(10), "worker never picked up the first job"

    second = client.post(
        "/v1/jobs?background=true", json=payload_for(data, seed=2), headers=HEADERS
    )
    assert second.status_code == 202  # fills the single waiting slot

    third_payload = payload_for(data, seed=3)
    refused = client.post("/v1/jobs?background=true", json=third_payload, headers=HEADERS)
    assert refused.status_code == 503
    assert refused.headers["Retry-After"] == "30"

    # The refused job is recorded as failed, not left in `queued` forever.
    refused_id = client.get("/v1/jobs", headers=HEADERS).json()["jobs"][0]["job_id"]
    states = {
        job["job_id"]: job["status"]
        for job in client.get("/v1/jobs", headers=HEADERS).json()["jobs"]
    }
    assert "failed" in states.values()
    release.set()
    assert _wait_for_status(client, first.json()["job_id"])["status"] == "completed"
    assert _wait_for_status(client, second.json()["job_id"])["status"] == "completed"
    del refused_id


def test_duplicate_of_an_in_flight_job_is_not_enqueued_twice(make_csv, tmp_path, monkeypatch):
    data_root = tmp_path / "inputs"
    data_root.mkdir()
    data = make_csv(name="inputs/data.csv")
    started, release = _blocking_run_job(monkeypatch)
    client = TestClient(
        create_app(home=tmp_path / "state", data_root=data_root, token=TOKEN, max_queued=4)
    )

    payload = payload_for(data, seed=9)
    first = client.post("/v1/jobs?background=true", json=payload, headers=HEADERS)
    assert first.status_code == 202
    assert started.wait(10)

    again = client.post("/v1/jobs?background=true", json=payload, headers=HEADERS)
    assert again.status_code == 202
    assert again.json()["duplicate"] is True
    assert again.json()["job_id"] == first.json()["job_id"]

    release.set()
    assert _wait_for_status(client, first.json()["job_id"])["status"] == "completed"


def test_restart_re_enqueues_queued_work_and_fails_interrupted_runs(make_csv, tmp_path):
    from dshap.jobs import JobSpec, JobStore

    data_root = tmp_path / "inputs"
    data_root.mkdir()
    data = make_csv(name="inputs/data.csv")
    home = tmp_path / "state"

    # Simulate a process that died: one job queued but never run, one left `running`.
    store = JobStore(home)
    queued = store.submit(JobSpec.from_dict(payload_for(data, seed=4)))
    interrupted = store.submit(JobSpec.from_dict(payload_for(data, seed=5)))
    store.mark_running(interrupted.job_id)

    client = TestClient(create_app(home=home, data_root=data_root, token=TOKEN))

    assert _wait_for_status(client, queued.job_id)["status"] == "completed"
    body = client.get(f"/v1/jobs/{interrupted.job_id}", headers=HEADERS).json()
    assert body["status"] == "failed"
    assert "server restart" in body["error"]
