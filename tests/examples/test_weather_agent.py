# Copyright (c) Microsoft. All rights reserved.

from __future__ import annotations

import asyncio
import gzip
import json
from datetime import date

import httpx
import pytest

from examples.weather import weather_agent
from examples.weather.weather_agent import WeatherTask, parse_observations, run_agent


def weather_csv(values: list[str], parameter: str = "temp") -> bytes:
    rows = [f"2024,{month},{value}" for month, value in enumerate(values, 1)]
    return gzip.compress((f"year,month,{parameter}\n" + "\n".join(rows)).encode())


def task(parameter: str = "temp", stations: tuple[str, ...] = ("72503",)) -> WeatherTask:
    return WeatherTask(stations, date(2024, 1, 1), date(2024, 3, 1), "temp" if parameter == "temp" else "prcp")


@pytest.mark.asyncio
async def test_feedback_repairs_invalid_operation_and_early_finish() -> None:
    actions = iter(
        [
            {"action": "finish"},
            {"action": "fetch"},
            {"action": "aggregate", "operation": "sum"},
            {"action": "aggregate", "operation": "mean"},
            {"action": "finish"},
        ]
    )
    seen: list[list[dict[str, str]]] = []

    async def model(messages: list[dict[str, str]]) -> str:
        seen.append(messages)
        return json.dumps(next(actions))

    async def download(station: str) -> bytes:
        assert station == "72503"
        return weather_csv(["10", "20", "30"])

    result = await run_agent(task(), model, download)
    assert result.status == "complete"
    assert result.turns == 5
    assert result.results[0]["value"] == 20
    assert result.results[0]["coverage"] == 1
    assert "Cannot finish" in seen[1][-1]["content"]
    assert "requires operation=mean" in seen[3][-1]["content"]


@pytest.mark.asyncio
async def test_missing_precipitation_never_becomes_success() -> None:
    calls = 0

    async def model(messages: list[dict[str, str]]) -> str:
        nonlocal calls
        calls += 1
        return '{"action":"fetch"}' if calls == 1 else '{"action":"aggregate","operation":"sum"}'

    async def download(station: str) -> bytes:
        return weather_csv(["1", "", "2"], "prcp")

    result = await run_agent(task("prcp"), model, download)
    assert result.status == "exhausted"
    assert calls == result.turns == 8
    assert result.results == []
    assert "2024-02" in result.reason
    assert "required=1.0" in result.reason


@pytest.mark.asyncio
async def test_station_boundaries_and_precipitation_conservation() -> None:
    actions = iter(['{"action":"fetch"}', '{"action":"aggregate","operation":"sum"}', '{"action":"finish"}'])

    async def model(messages: list[dict[str, str]]) -> str:
        return next(actions)

    async def download(station: str) -> bytes:
        return weather_csv(["1", "2", "3"] if station == "72503" else ["10", "20", "30"], "prcp")

    result = await run_agent(task("prcp", ("72503", "72295")), model, download)
    assert result.status == "complete"
    assert [(row["station"], row["value"], row["unit"]) for row in result.results] == [
        ("72503", 6, "mm"),
        ("72295", 60, "mm"),
    ]


@pytest.mark.asyncio
async def test_download_error_is_feedback_and_can_retry() -> None:
    attempts = 0
    actions = iter(
        ['{"action":"fetch"}', '{"action":"fetch"}', '{"action":"aggregate","operation":"mean"}', '{"action":"finish"}']
    )

    async def model(messages: list[dict[str, str]]) -> str:
        if len(messages) == 4:
            assert "HTTPStatusError" in messages[-1]["content"]
        return next(actions)

    async def download(station: str) -> bytes:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            response = httpx.Response(503, request=httpx.Request("GET", "https://data.meteostat.net"))
            response.raise_for_status()
        return weather_csv(["10", "20", "30"])

    result = await run_agent(task(), model, download)
    assert result.status == "complete"
    assert attempts == 2


@pytest.mark.asyncio
async def test_invalid_json_and_fabricated_finish_exhaust_exact_budget() -> None:
    calls = 0

    async def model(messages: list[dict[str, str]]) -> str:
        nonlocal calls
        calls += 1
        return "not json" if calls == 1 else '{"action":"finish","value":123}'

    async def download(station: str) -> bytes:
        pytest.fail("Invalid actions must not download data.")

    result = await run_agent(task(), model, download, max_turns=3)
    assert result.status == "exhausted"
    assert result.results == [] and calls == 3
    assert "JSONDecodeError" in result.messages[3]["content"]


@pytest.mark.asyncio
async def test_wall_clock_deadline_cancels_model() -> None:
    cancelled = asyncio.Event()

    async def model(messages: list[dict[str, str]]) -> str:
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()
        return ""

    result = await run_agent(task(), model, timeout_seconds=0.01)
    assert result.status == "timeout"
    assert result.results == []
    assert cancelled.is_set()


@pytest.mark.asyncio
async def test_model_timeout_is_not_misreported_as_agent_deadline() -> None:
    async def model(messages: list[dict[str, str]]) -> str:
        raise TimeoutError("model transport timeout")

    with pytest.raises(TimeoutError, match="model transport timeout"):
        await run_agent(task(), model)


@pytest.mark.parametrize("rows", ["2024,1,10\n2024,1,20", "2024,1,inf", "2024,13,10", "2024,1", "2024,1,10,20"])
def test_invalid_observations_rejected(rows: str) -> None:
    with pytest.raises(ValueError):
        parse_observations(gzip.compress(f"year,month,temp\n{rows}".encode()), task())


@pytest.mark.parametrize("coverage", [0, -1, 1.1, float("nan")])
def test_invalid_task_coverage_rejected(coverage: float) -> None:
    with pytest.raises(ValueError):
        WeatherTask(("72503",), date(2024, 1, 1), date(2024, 3, 1), "temp", coverage)


@pytest.mark.asyncio
@pytest.mark.parametrize("required,expected", [(2 / 3, "complete"), (0.667, "exhausted")])
async def test_exact_coverage_threshold_and_missing_month_report(required: float, expected: str) -> None:
    actions = iter(['{"action":"fetch"}', '{"action":"aggregate","operation":"mean"}', '{"action":"finish"}'])

    async def model(messages: list[dict[str, str]]) -> str:
        return next(actions)

    async def download(station: str) -> bytes:
        return weather_csv(["10", "", "30"])

    request = WeatherTask(("72503",), date(2024, 1, 1), date(2024, 3, 1), "temp", required)
    result = await run_agent(request, model, download, max_turns=3)
    assert result.status == expected
    if expected == "complete":
        assert result.results[0]["missing_months"] == ["2024-02"]
        assert result.results[0]["coverage"] == 2 / 3
        assert result.results[0]["value"] == 20
    else:
        assert result.results == []


@pytest.mark.asyncio
@pytest.mark.parametrize("reward_status", [200, 503])
async def test_local_runner_model_feedback_and_reward_submission(
    monkeypatch: pytest.MonkeyPatch, reward_status: int, capsys: pytest.CaptureFixture[str]
) -> None:
    from openai import AsyncOpenAI

    original_http_client = httpx.AsyncClient
    requests: list[httpx.Request] = []
    actions = iter(['{"action":"fetch"}', '{"action":"aggregate","operation":"mean"}', '{"action":"finish"}'])

    def transport(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path == "/events":
            assert json.loads(request.content)["data"]["value"] == 1.0
            assert request.headers["Authorization"] == "Bearer test-key"
            return httpx.Response(reward_status)
        payload = json.loads(request.content)
        assert payload["model"] == "auto"
        if len(requests) > 1:
            assert json.loads(payload["messages"][-1]["content"])["ok"]
        return httpx.Response(
            200,
            json={"choices": [{"index": 0, "message": {"role": "assistant", "content": next(actions)}}]},
        )

    class MockHTTPClient(original_http_client):
        def __init__(self, **kwargs: object) -> None:
            super().__init__(transport=httpx.MockTransport(transport))

    def model_client(**kwargs: object) -> AsyncOpenAI:
        return AsyncOpenAI(
            base_url="http://model.test/v1", api_key="test-key", max_retries=0, http_client=MockHTTPClient()
        )

    async def download(station: str) -> bytes:
        return weather_csv(["10", "20", "30"])

    async def controlled_run(
        request: WeatherTask, model: weather_agent.Model, **kwargs: int
    ) -> weather_agent.AgentResult:
        return await run_agent(request, model, download, **kwargs)

    monkeypatch.setattr("openai.AsyncOpenAI", model_client)
    monkeypatch.setattr(weather_agent.httpx, "AsyncClient", MockHTTPClient)
    monkeypatch.setattr(weather_agent, "run_agent", controlled_run)
    for key, value in {
        "WEATHER_STATIONS": "72503",
        "WEATHER_START": "2024-01-01",
        "WEATHER_END": "2024-03-01",
        "WEATHER_PARAMETER": "temp",
        "AGL_OPENAI_BASE_URL": "http://model.test/v1",
        "AGL_KEY": "test-key",
        "AGL_EVENT_URL": "http://event.test/events",
    }.items():
        monkeypatch.setenv(key, value)
    if reward_status == 503:
        with pytest.raises(httpx.HTTPStatusError):
            await weather_agent.WeatherAgent().run()
    else:
        assert (await weather_agent.WeatherAgent().run()).status == "complete"
    assert len(requests) == 4
    assert json.loads(capsys.readouterr().out)["turns"] == 3
