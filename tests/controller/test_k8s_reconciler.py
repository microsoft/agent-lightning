# Copyright (c) Microsoft. All rights reserved.

"""Unit tests for the Kubernetes controller; no cluster or GPU is required."""

import asyncio

import pytest
from jinja2.exceptions import SecurityError
from omegaconf import OmegaConf

from agentlightning.client import AgentLightningAsyncClient
from agentlightning.controller.k8s_reconciler import MANAGED_BY_SELECTOR, K8sReconciler, build_job_spec
from agentlightning.schemas import Rollout, RolloutConfig, RolloutK8sConfig, RolloutLifecycleStatus


@pytest.mark.asyncio
async def test_stop_cancels_idle_job_watch(monkeypatch: pytest.MonkeyPatch) -> None:
    watching = asyncio.Event()
    watch_closed = asyncio.Event()
    release_watch = asyncio.Event()

    async def watch(*args, **kwargs):
        try:
            watching.set()
            await release_watch.wait()
            yield "BOOKMARK", None
        finally:
            watch_closed.set()

    async def reconcile_once() -> None:
        return

    config = OmegaConf.create({"k8s_runner": {"namespace": "default", "poll_interval": 60}})
    async with AgentLightningAsyncClient(base_url="http://localhost:8282") as api:
        reconciler = K8sReconciler(api=api, config=config)
        monkeypatch.setattr(reconciler, "_reconcile_once", reconcile_once)
        monkeypatch.setattr(reconciler, "_k8s_api", object())
        monkeypatch.setattr("kr8s.asyncio.watch", watch)
        task = asyncio.create_task(reconciler.run())
        try:
            await asyncio.wait_for(watching.wait(), timeout=2)
            reconciler.stop()
            await asyncio.wait_for(asyncio.shield(task), timeout=2)
            assert watch_closed.is_set()
        finally:
            reconciler.stop()
            release_watch.set()
            await task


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
