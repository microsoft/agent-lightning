# Copyright (c) Microsoft. All rights reserved.

"""Model registration and routing through the gateway."""

from fastapi import FastAPI
from fastapi.testclient import TestClient
from pytest_httpx import HTTPXMock

from tests.server.conftest import MODEL_NAME


def test_model_update_uses_latest_version_in_triplets(
    client: TestClient, auth_headers: dict[str, str], httpx_mock: HTTPXMock
) -> None:
    endpoint = "http://model.test/v1"
    for version, url in [(1, endpoint), (2, endpoint + "/")]:
        model = {"model": MODEL_NAME, "endpoint": url, "version": version}
        registered = client.post("/api/models", json=[model], headers=auth_headers)
        assert registered.status_code == 201
        assert registered.json() == [model]

    for rid in ("rollout-1", "rollout-2"):
        created = client.post("/api/rollouts", json=[{"rollout_id": rid, "input": "hi"}], headers=auth_headers)
        assert created.status_code == 201
        httpx_mock.add_response(
            url=f"{endpoint}/chat/completions", json={"prompt_token_ids": [1], "choices": [{"token_ids": [2]}]}
        )
        response = client.post(
            f"/proxy/rollout/{rid}/attempt/0/mode/train/openai/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "hi"}]},
            headers=auth_headers,
        )
        assert response.status_code == 200
        events = client.get(f"/api/rollouts/{rid}/events?format=triplet", headers=auth_headers)
        assert events.json()[0]["data"]["server"]["version"] == 2


def test_model_update_preserves_rollout_affinity(
    client: TestClient, app: FastAPI, auth_headers: dict[str, str]
) -> None:
    endpoints = ["http://model.test/v1", "http://model.test/other/v1"]
    models = [{"model": MODEL_NAME, "endpoint": url} for url in endpoints]
    assert client.post("/api/models", json=models, headers=auth_headers).status_code == 201

    def selected_endpoints() -> list[str]:
        router = app.state.proxy_router
        return [router.select_server(MODEL_NAME, f"rollout-{i}").endpoint.rstrip("/") for i in range(16)]

    before = selected_endpoints()
    assert set(before) == set(endpoints)
    update = {"model": MODEL_NAME, "endpoint": endpoints[0] + "//", "version": 2}
    assert client.post("/api/models", json=[update], headers=auth_headers).status_code == 201
    assert selected_endpoints() == before
