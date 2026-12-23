# Copyright (c) Microsoft. All rights reserved.

"""Bounded model/tool feedback loop for monthly weather aggregates."""

from __future__ import annotations

import argparse
import asyncio
import csv
import gzip
import hashlib
import io
import json
import logging
import math
import os
import re
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass
from datetime import date
from typing import Literal, TypedDict

import httpx

log = logging.getLogger(__name__)
ENDPOINT = "https://data.meteostat.net/monthly/{station}.csv.gz"
MAX_DOWNLOAD_BYTES = 8 * 1024 * 1024
MAX_CSV_BYTES = 16 * 1024 * 1024
Model = Callable[[list[dict[str, str]]], Awaitable[str]]
Download = Callable[[str], Awaitable[bytes]]


@dataclass(frozen=True)
class WeatherTask:
    stations: tuple[str, ...]
    start: date
    end: date
    parameter: Literal["temp", "prcp"]
    min_coverage: float = 0.9

    def __post_init__(self) -> None:
        if not 1 <= len(self.stations) <= 5 or len(set(self.stations)) != len(self.stations):
            raise ValueError("Provide one to five distinct stations.")
        if any(re.fullmatch(r"[0-9]{5}", station) is None for station in self.stations):
            raise ValueError("Station IDs must contain five ASCII digits.")
        if self.parameter not in ("temp", "prcp"):
            raise ValueError("Only temperature and precipitation are supported.")
        if not math.isfinite(self.min_coverage) or not 0 < self.min_coverage <= 1:
            raise ValueError("min_coverage must be finite and in (0, 1].")
        if self.start.day != 1 or self.end.day != 1 or self.end < self.start:
            raise ValueError("Use inclusive month-start dates with start <= end.")
        if len(self.months) > 120:
            raise ValueError("The sample supports at most 120 months.")

    @property
    def months(self) -> tuple[str, ...]:
        first = self.start.year * 12 + self.start.month - 1
        last = self.end.year * 12 + self.end.month - 1
        return tuple(f"{index // 12:04d}-{index % 12 + 1:02d}" for index in range(first, last + 1))

    @property
    def operation(self) -> str:
        return "mean" if self.parameter == "temp" else "sum"


class StationResult(TypedDict):
    station: str
    value: float
    unit: str
    operation: str
    observed: int
    expected: int
    coverage: float
    missing_months: list[str]
    url: str
    sha256: str


@dataclass
class AgentResult:
    status: Literal["complete", "exhausted", "timeout"]
    turns: int
    reason: str
    results: list[StationResult]
    messages: list[dict[str, str]]


async def download_station(station: str) -> bytes:
    async with (
        httpx.AsyncClient(timeout=30.0) as client,
        client.stream("GET", ENDPOINT.format(station=station)) as response,
    ):
        response.raise_for_status()
        payload = bytearray()
        async for chunk in response.aiter_bytes():
            payload.extend(chunk)
            if len(payload) > MAX_DOWNLOAD_BYTES:
                raise ValueError("Weather download exceeds the sample's size limit.")
    return bytes(payload)


def parse_observations(payload: bytes, task: WeatherTask) -> dict[str, float]:
    if len(payload) > MAX_DOWNLOAD_BYTES:
        raise ValueError("Weather download exceeds the sample's size limit.")
    with gzip.GzipFile(fileobj=io.BytesIO(payload)) as stream:
        raw = stream.read(MAX_CSV_BYTES + 1)
    if len(raw) > MAX_CSV_BYTES:
        raise ValueError("Decompressed weather CSV exceeds the sample's size limit.")
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")), strict=True)
    if not {"year", "month", task.parameter}.issubset(reader.fieldnames or []):
        raise ValueError(f"CSV must contain year, month and {task.parameter}.")
    wanted = set(task.months)
    seen: set[str] = set()
    observations: dict[str, float] = {}
    for row in reader:
        if None in row or any(row[field] is None for field in ("year", "month", task.parameter)):
            raise ValueError("Malformed weather CSV row.")
        year, month = int(row["year"]), int(row["month"])
        time = date(year, month, 1).strftime("%Y-%m")
        if time not in wanted:
            continue
        if time in seen:
            raise ValueError(f"Duplicate weather observation for {time}.")
        seen.add(time)
        raw_value = row[task.parameter]
        if raw_value is None:
            raise ValueError(f"Malformed CSV row for {time}.")
        if raw_value.strip().lower() in ("", "nan", "na"):
            continue
        value = float(raw_value)
        if not math.isfinite(value) or (task.parameter == "prcp" and value < 0):
            raise ValueError(f"Invalid {task.parameter} observation for {time}.")
        observations[time] = value
    return observations


class WeatherTools:
    def __init__(self, task: WeatherTask, download: Download) -> None:
        self.task = task
        self.download = download
        self.observations: dict[str, dict[str, float]] = {}
        self.hashes: dict[str, str] = {}
        self.results: list[StationResult] = []

    async def fetch(self) -> dict[str, object]:
        for station in self.task.stations:
            if station not in self.observations:
                payload = await self.download(station)
                observations = parse_observations(payload, self.task)
                self.observations[station] = observations
                self.hashes[station] = hashlib.sha256(payload).hexdigest()
        return {
            "observed": {station: len(values) for station, values in self.observations.items()},
            "expected_per_station": len(self.task.months),
            "next": f"aggregate with operation={self.task.operation}; missing months cannot be invented",
        }

    def aggregate(self, operation: object) -> list[StationResult]:
        if operation != self.task.operation:
            raise ValueError(f"{self.task.parameter} requires operation={self.task.operation}.")
        if set(self.observations) != set(self.task.stations):
            raise ValueError("Fetch all requested stations before aggregating.")
        results: list[StationResult] = []
        for station in self.task.stations:
            values = self.observations[station]
            missing = [month for month in self.task.months if month not in values]
            coverage = len(values) / len(self.task.months)
            required = 1.0 if self.task.parameter == "prcp" else self.task.min_coverage
            if coverage < required:
                raise ValueError(
                    f"Station {station}: coverage={coverage:.6f}, required={required}; "
                    f"missing={missing}. Do not change the task or fabricate observations."
                )
            total = math.fsum(values.values())
            value = total / len(values) if self.task.parameter == "temp" else total
            if not math.isfinite(value):
                raise ValueError("Non-finite aggregate.")
            results.append(
                {
                    "station": station,
                    "value": value,
                    "unit": "degC" if self.task.parameter == "temp" else "mm",
                    "operation": self.task.operation,
                    "observed": len(values),
                    "expected": len(self.task.months),
                    "coverage": coverage,
                    "missing_months": missing,
                    "url": ENDPOINT.format(station=station),
                    "sha256": self.hashes[station],
                }
            )
        self.results = results
        return results


async def run_agent(
    task: WeatherTask,
    model: Model,
    download: Download = download_station,
    *,
    max_turns: int = 8,
    timeout_seconds: float = 300.0,
) -> AgentResult:
    if not 1 <= max_turns <= 8:
        raise ValueError("max_turns must be between one and eight.")
    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive and finite.")
    tools = WeatherTools(task, download)
    messages = [
        {
            "role": "system",
            "content": (
                "Complete the fixed weather task using tool feedback. Return only one JSON action per turn: "
                '{"action":"fetch"}, {"action":"aggregate","operation":"mean" or "sum"}, or {"action":"finish"}. '
                "First fetch, then aggregate, then finish. Temperature is an unweighted mean of observed monthly "
                "means in degC; precipitation is a sum in mm requiring all months. Never invent missing data, "
                "change stations/dates, or supply your own numeric result. Errors are feedback; correct your action. "
                f"You have at most {max_turns} turns."
            ),
        },
        {"role": "user", "content": json.dumps(asdict(task), default=str)},
    ]
    turns = 0
    reason = "No verified finish within the turn budget."
    deadline = asyncio.timeout(timeout_seconds)
    try:
        async with deadline:
            for turns in range(1, max_turns + 1):
                response = await model([message.copy() for message in messages])
                messages.append({"role": "assistant", "content": response})
                try:
                    action = json.loads(response)
                    if not isinstance(action, dict):
                        raise ValueError("Return a JSON object with a supported action.")
                    name = action.get("action")
                    if name == "fetch" and set(action) == {"action"}:
                        feedback: object = await tools.fetch()
                    elif name == "aggregate" and set(action) == {"action", "operation"}:
                        feedback = tools.aggregate(action["operation"])
                    elif name == "finish" and set(action) == {"action"}:
                        if not tools.results:
                            raise ValueError("Cannot finish without a verified aggregate.")
                        return AgentResult("complete", turns, "Verified aggregate and finish.", tools.results, messages)
                    else:
                        raise ValueError("Unsupported action or arguments; follow the JSON schema.")
                    reason = "Tool succeeded, but a verified finish is still required."
                    feedback_message = json.dumps({"ok": True, "result": feedback}, allow_nan=False)
                except (ValueError, httpx.HTTPError, EOFError, gzip.BadGzipFile, OverflowError, csv.Error) as error:
                    reason = f"{type(error).__name__}: {error}"
                    log.warning("weather turn=%d tool feedback=%s", turns, reason)
                    feedback_message = json.dumps({"ok": False, "error": reason})
                messages.append({"role": "user", "content": feedback_message})
    except TimeoutError:
        if not deadline.expired():
            raise
        reason = "Weather agent exceeded its wall-clock deadline."
        log.warning(reason)
        return AgentResult("timeout", turns, reason, [], messages)
    log.warning("weather agent exhausted: %s", reason)
    return AgentResult("exhausted", turns, reason, [], messages)


class WeatherAgent:
    """Agent Lightning local-runner entry point; also usable with a local model."""

    async def run(self) -> AgentResult:
        from openai import AsyncOpenAI

        parameter = os.environ["WEATHER_PARAMETER"]
        if parameter not in ("temp", "prcp"):
            raise ValueError("WEATHER_PARAMETER must be temp or prcp.")
        task = WeatherTask(
            stations=tuple(os.environ["WEATHER_STATIONS"].split(",")),
            start=date.fromisoformat(os.environ["WEATHER_START"]),
            end=date.fromisoformat(os.environ["WEATHER_END"]),
            parameter="temp" if parameter == "temp" else "prcp",
            min_coverage=float(os.environ.get("WEATHER_MIN_COVERAGE", "0.9")),
        )
        max_turns = int(os.environ.get("WEATHER_MAX_TURNS", "8"))
        event_url = os.environ.get("AGL_EVENT_URL")
        if event_url:
            base_url, api_key = os.environ["AGL_OPENAI_BASE_URL"], os.environ["AGL_KEY"]
            model_name = "auto"
        else:
            base_url, api_key = os.environ["OPENAI_BASE_URL"], os.environ["OPENAI_API_KEY"]
            model_name = os.environ["WEATHER_MODEL"]
        async with AsyncOpenAI(base_url=base_url, api_key=api_key, max_retries=0, timeout=60.0) as client:

            async def model(messages: list[dict[str, str]]) -> str:
                from openai.types.chat import ChatCompletionMessageParam

                typed_messages: list[ChatCompletionMessageParam] = []
                for message in messages:
                    if message["role"] == "system":
                        typed_messages.append({"role": "system", "content": message["content"]})
                    elif message["role"] == "assistant":
                        typed_messages.append({"role": "assistant", "content": message["content"]})
                    else:
                        typed_messages.append({"role": "user", "content": message["content"]})
                response = await client.chat.completions.create(
                    model=model_name, messages=typed_messages, temperature=0, max_tokens=256
                )
                return response.choices[0].message.content or ""

            result = await run_agent(task, model, max_turns=max_turns)
        print(json.dumps(asdict(result), allow_nan=False))
        if event_url:
            async with httpx.AsyncClient(timeout=10) as event_client:
                response = await event_client.post(
                    event_url,
                    headers={"Authorization": f"Bearer {api_key}"},
                    json={
                        "event_type": "reward",
                        "data": {"value": float(result.status == "complete"), "reason": result.reason},
                    },
                )
                response.raise_for_status()
        return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    result = asyncio.run(WeatherAgent().run())
    if result.status != "complete":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
