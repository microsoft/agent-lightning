# Copyright (c) Microsoft. All rights reserved.

"""Unit tests for controller manifests; no cluster or GPU is required."""

from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from jinja2.exceptions import SecurityError
from omegaconf import OmegaConf

from agentlightning.controller.k8s_reconciler import MANAGED_BY_SELECTOR, K8sReconciler, build_job_spec, k8s_objects
from agentlightning.schemas import Rollout, RolloutConfig, RolloutK8sConfig, RolloutLifecycleStatus


def test_build_job_spec_uses_agentlightning_labels() -> None:
    rollout = Rollout(
        rollout_id="test-id",
        input={"question": "question: 1 + 1"},
        config=RolloutConfig(
            k8s=RolloutK8sConfig(
                job_template="""
apiVersion: batch/v1
kind: Job
metadata:
    annotations:
        question: {{ input.question | yaml_escape }}
spec:
  template:
    spec:
      containers:
        - name: agent
          image: example-agent:latest
"""
            )
        ),
        status=RolloutLifecycleStatus(created_at=1.0, updated_at=1.0),
    )
    config = OmegaConf.create(
        {
            "agl_server": {"url": "http://server:8080", "key": "secret"},
            "k8s_runner": {"namespace": "default", "ttl_after_finished": 60},
        }
    )

    manifest = build_job_spec(rollout, config)
    labels = manifest["metadata"]["labels"]

    assert manifest["metadata"]["annotations"]["question"] == "question: 1 + 1"
    assert MANAGED_BY_SELECTOR == "app.kubernetes.io/managed-by=agentlightning"
    assert labels == {
        "app.kubernetes.io/managed-by": "agentlightning",
        "agentlightning/rollout-id": "test-id",
        "agentlightning/attempt-id": "0",
    }
    env = {item["name"]: item["value"] for item in manifest["spec"]["template"]["spec"]["containers"][0]["env"]}
    assert env["AGL_KEY"] == "secret"
    assert "/rollout/test-id/attempt/0/mode/train/" in env["AGL_OPENAI_BASE_URL"]


def test_build_job_spec_blocks_internal_attributes() -> None:
    rollout = Rollout(
        rollout_id="test-id",
        input={},
        config=RolloutConfig(k8s=RolloutK8sConfig(job_template="kind: Job\nvalue: {{ input.__class__.__name__ }}")),
        status=RolloutLifecycleStatus(created_at=1.0, updated_at=1.0),
    )

    with pytest.raises(SecurityError):
        build_job_spec(rollout, OmegaConf.create({}))


@pytest.fixture
def startup_controller(monkeypatch: pytest.MonkeyPatch) -> tuple[K8sReconciler, dict[str, Any], AsyncMock]:
    controller = K8sReconciler(
        api=MagicMock(),
        config=OmegaConf.create({"k8s_runner": {"namespace": "default", "startup_timeout_seconds": 60}}),
    )
    controller._k8s_api = MagicMock()
    job = {
        "apiVersion": "batch/v1",
        "kind": "Job",
        "metadata": {
            "name": "agl-rollout-test",
            "namespace": "default",
            "uid": "job-uid",
            "resourceVersion": "10",
            "labels": {"agentlightning/rollout-id": "test"},
            "annotations": {"existing": "preserved"},
        },
        "spec": {"activeDeadlineSeconds": 3600, "selector": {"matchLabels": {"job-name": "agl-rollout-test"}}},
        "status": {"startTime": (datetime.now(UTC) - timedelta(seconds=120)).isoformat()},
    }
    patch = AsyncMock()
    monkeypatch.setattr(k8s_objects.Job, "async_patch", patch)
    return controller, job, patch


def mock_pods(monkeypatch: pytest.MonkeyPatch, phases: list[tuple[str, str]]) -> AsyncMock:
    query = AsyncMock()

    async def list_pods(**kwargs: Any):
        await query(**kwargs)
        for phase, owner in phases:
            pod = MagicMock()
            pod.raw = {"metadata": {"ownerReferences": [{"uid": owner}]}, "status": {"phase": phase}}
            yield pod

    monkeypatch.setattr(k8s_objects.Pod, "async_list", list_pods)
    return query


@pytest.mark.asyncio
@pytest.mark.parametrize("phases", [[], [("Pending", "job-uid")], [("Running", "other-job")]])
async def test_startup_timeout_terminates_only_unstarted_owned_job(
    startup_controller: tuple[K8sReconciler, dict[str, Any], AsyncMock],
    monkeypatch: pytest.MonkeyPatch,
    phases: list[tuple[str, str]],
) -> None:
    controller, job, patch = startup_controller
    mock_pods(monkeypatch, phases)

    await controller._enforce_startup_timeout(job)

    assert patch.await_args is not None
    operations = patch.await_args.args[0]
    assert operations[0] == {"op": "test", "path": "/metadata/resourceVersion", "value": "10"}
    assert next(op["value"] for op in operations if op["path"] == "/spec/activeDeadlineSeconds") == 1
    annotations = next(op["value"] for op in operations if op["path"] == "/metadata/annotations")
    assert annotations["existing"] == "preserved"
    assert annotations["agentlightning/startup-timeout-seconds"] == "60"
    assert job["spec"]["activeDeadlineSeconds"] == 3600


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["Running", "Succeeded", "Failed"])
async def test_startup_timeout_preserves_jobs_that_started(
    startup_controller: tuple[K8sReconciler, dict[str, Any], AsyncMock],
    monkeypatch: pytest.MonkeyPatch,
    phase: str,
) -> None:
    controller, job, patch = startup_controller
    query = mock_pods(monkeypatch, [(phase, "job-uid")])

    await controller._enforce_startup_timeout(job)

    assert patch.await_args is not None
    operations = patch.await_args.args[0]
    assert not any(op["path"] == "/spec/activeDeadlineSeconds" for op in operations)
    job["metadata"]["annotations"] = next(op["value"] for op in operations if op["path"] == "/metadata/annotations")
    assert job["metadata"]["annotations"]["agentlightning/startup-complete"] == "true"
    await controller._enforce_startup_timeout(job)
    assert patch.await_count == 1
    assert query.await_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["disabled", "suspended", "not-started", "already-expired"])
async def test_startup_timeout_skips_inapplicable_jobs_without_pod_queries(
    startup_controller: tuple[K8sReconciler, dict[str, Any], AsyncMock],
    monkeypatch: pytest.MonkeyPatch,
    case: str,
) -> None:
    controller, job, patch = startup_controller
    if case == "disabled":
        controller._startup_timeout_seconds = 0
    elif case == "suspended":
        job["spec"]["suspend"] = True
    elif case == "not-started":
        job["status"].clear()
    else:
        job["spec"]["activeDeadlineSeconds"] = 1
    query = mock_pods(monkeypatch, [])

    await controller._enforce_startup_timeout(job)

    patch.assert_not_awaited()
    query.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(("elapsed", "expires"), [(59, False), (60, True)])
async def test_pending_job_expires_at_exact_startup_deadline(
    startup_controller: tuple[K8sReconciler, dict[str, Any], AsyncMock],
    monkeypatch: pytest.MonkeyPatch,
    elapsed: int,
    expires: bool,
) -> None:
    controller, job, patch = startup_controller
    now = datetime(2026, 12, 5, tzinfo=UTC)
    job["status"]["startTime"] = (now - timedelta(seconds=elapsed)).isoformat()
    clock = MagicMock(wraps=datetime)
    clock.now.return_value = now
    monkeypatch.setattr("agentlightning.controller.k8s_reconciler.datetime", clock)
    mock_pods(monkeypatch, [("Pending", "job-uid")])

    await controller._enforce_startup_timeout(job)

    assert patch.await_count == int(expires)


@pytest.mark.asyncio
async def test_startup_timeout_patch_failure_can_be_retried(
    startup_controller: tuple[K8sReconciler, dict[str, Any], AsyncMock], monkeypatch: pytest.MonkeyPatch
) -> None:
    controller, job, patch = startup_controller
    mock_pods(monkeypatch, [("Pending", "job-uid")])
    patch.side_effect = [httpx.ConnectError("API unavailable"), None]

    with pytest.raises(httpx.ConnectError, match="API unavailable"):
        await controller._enforce_startup_timeout(job)
    await controller._enforce_startup_timeout(job)

    assert patch.await_count == 2


@pytest.mark.asyncio
async def test_failed_job_event_preserves_normal_deadline_message(
    startup_controller: tuple[K8sReconciler, dict[str, Any], AsyncMock],
) -> None:
    controller, job, _ = startup_controller
    job["status"]["conditions"] = [
        {"type": "Failed", "status": "True", "reason": "DeadlineExceeded", "message": "Job was active too long"}
    ]
    controller._patch_status = AsyncMock(return_value=True)

    await controller._handle_job_event(job)

    assert controller._patch_status.await_args is not None
    message = controller._patch_status.await_args.kwargs["error_message"]
    assert message == "Job failed: DeadlineExceeded — Job was active too long"


@pytest.mark.parametrize("timeout", [-1, 1.5, True, "invalid"])
def test_startup_timeout_rejects_invalid_configuration(timeout: Any) -> None:
    with pytest.raises(ValueError, match="startup_timeout_seconds"):
        K8sReconciler(
            api=MagicMock(),
            config=OmegaConf.create({"k8s_runner": {"namespace": "default", "startup_timeout_seconds": timeout}}),
        )
