# Copyright (c) Microsoft. All rights reserved.

"""Event API routes."""

from __future__ import annotations

import math
import time
from typing import Any

from fastapi import APIRouter, Query
from fastapi.exceptions import HTTPException

from agentlightning._model_requests import prompt_key, request_image_urls, request_token_ids, superseded_indices
from agentlightning.schemas import DEFAULT_ATTEMPT_ID, Event, EventCreate
from agentlightning.server.store import _events, _rollouts

router = APIRouter(tags=["events"])


def _not_found(rollout_id: str) -> HTTPException:
    return HTTPException(status_code=404, detail=f"Rollout not found: {rollout_id}")


def _drop_superseded_routed_experts(events: list[Event], data: dict[str, Any], *, trajectory: bool) -> None:
    """Release routes only for a true retry or an adjacent merged trajectory turn."""
    prompt_ids, _ = request_token_ids(data)
    images = request_image_urls(data)
    key = prompt_key(prompt_ids, images)
    if key is None:
        return

    for index in range(len(events) - 1, -1, -1):
        previous = events[index]
        if previous.event_type != "model_request":
            continue
        if previous.data.get("routed_experts") is not None:
            previous_ids, response_ids = request_token_ids(previous.data)
            if images and previous_ids != prompt_ids:
                continue  # Avoid parsing serialized images on unrelated turns.
            previous_images = request_image_urls(previous.data)
            previous_key = prompt_key(previous_ids, previous_images)
            if previous_key == key:
                events[index] = _without_routed_experts(previous)
                return
            if (
                trajectory
                and not images
                and not previous_images
                and previous_key is not None
                and isinstance(response_ids, list)
            ):
                previous_context = previous_ids + response_ids
                if prompt_ids[: len(previous_context)] == previous_context:
                    events[index] = _without_routed_experts(previous)
        # Image retries can interleave. Text context compaction is adjacent-only.
        if not images:
            return


def record_event(rollout_id: str, attempt_id: str, event_type: str, data: dict[str, Any]) -> Event:
    """Append a single event for an existing rollout."""
    if rollout_id not in _rollouts:
        raise _not_found(rollout_id)

    rid_events = _events[rollout_id]
    if attempt_id not in rid_events:
        rid_events[attempt_id] = []
    attempt_events = rid_events[attempt_id]
    if event_type == "model_request" and data.get("routed_experts") is not None:
        # A text-only prefix can precede an image. Never infer the aggregation level from it.
        metadata = _rollouts[rollout_id].metadata.model_extra or {}
        _drop_superseded_routed_experts(
            attempt_events, data, trajectory=metadata.get("trace_aggregator_level") == "trajectory"
        )

    event = Event(
        event_type=event_type,
        rollout_id=rollout_id,
        attempt_id=attempt_id,
        timestamp=time.time(),
        data=data,
    )

    attempt_events.append(event)
    return event


def _query_events(
    rollout_id: str,
    *,
    event_type: str | None = None,
) -> list[Event]:
    if rollout_id not in _rollouts:
        raise _not_found(rollout_id)

    rollout = _rollouts[rollout_id]
    attempt_id = rollout.status.last_attempt_id or DEFAULT_ATTEMPT_ID
    rid_events = _events.get(rollout_id, {})
    events = rid_events.get(attempt_id, [])
    if event_type is not None:
        events = [event for event in events if event.event_type == event_type]

    return events


def _extract_choice_log_probs(choice: dict[str, Any]) -> list[float] | None:
    """Extract chosen-token logprobs from a single choice.

    Returns the per-token logprobs, or None when they are missing or unusable
    (no logprobs field, unrecognized schema, or any non-finite/non-float value).
    Never raises: a malformed response yields None so the triplet query stays a
    successful HTTP response and the training bridge drops the sample.
    """
    lp = choice.get("logprobs")
    if not isinstance(lp, dict):
        return None

    raw: list[Any]
    if isinstance(lp.get("content"), list):
        # OpenAI chat schema: logprobs.content -> [{"logprob": float, ...}, ...]
        raw = []
        for item in lp["content"]:
            if not isinstance(item, dict) or "logprob" not in item:
                return None
            raw.append(item["logprob"])
    elif isinstance(lp.get("token_logprobs"), list):
        # Completions schema: logprobs.token_logprobs -> [float, ...]
        raw = list(lp["token_logprobs"])
    else:
        return None

    out: list[float] = []
    for v in raw:
        try:
            f = float(v)
        except (TypeError, ValueError, OverflowError):
            return None
        if not math.isfinite(f):
            return None
        out.append(f)
    return out


def _trim_model_request(data: dict[str, Any]) -> dict[str, Any]:
    """Extract prompt_token_ids and response_token_ids from a model_request event.

    Non-streaming gateway responses use a dict shape with prompt_token_ids at
    top level for chat completions or per choice for completions, and token_ids
    per choice. Legacy raw-chunk format (list) is also supported for backward
    compatibility.
    """
    prompt_token_ids, response_token_ids = request_token_ids(data)
    resp = data.get("response")
    choices = resp.get("choices") if isinstance(resp, dict) else None
    response_log_probs = _extract_choice_log_probs(choices[0]) if choices else None
    routed_experts = data.get("routed_experts")
    srv = data.get("server", {})
    trimmed = {
        "prompt_token_ids": prompt_token_ids,
        "response_token_ids": response_token_ids,
        "response_log_probs": response_log_probs,
        "server": {"model": srv.get("model"), "version": srv.get("version")},
    }
    if routed_experts is not None:
        trimmed["routed_experts"] = routed_experts
    if isinstance(resp, dict) and resp.get("choices"):
        for key in ("score_centering_token_ids", "score_centering_log_probs"):
            if key in resp["choices"][0]:
                trimmed[key] = resp["choices"][0][key]
    for key in ("http_status", "status"):
        if key in data:
            trimmed[key] = data[key]
    if isinstance(resp, dict) and "error" in resp:
        trimmed["error"] = resp["error"]
    return trimmed


def _trim_reward(data: dict[str, Any]) -> dict[str, Any]:
    """Keep only the scalar value from a reward event."""
    trimmed = {"value": data.get("value")}
    for key in ("source", "reason"):
        if key in data:
            trimmed[key] = data[key]
    return trimmed


def _to_triplet_format(event: Event) -> Event:
    """Trim event data for triplet consumption.

    - model_request: extract prompt_token_ids + response_token_ids only
    - reward: keep only the scalar value
    - other event types: pass through unchanged
    """
    if event.event_type == "model_request":
        trimmed = _trim_model_request(event.data)
        return event.model_copy(update={"data": trimmed})
    elif event.event_type == "reward":
        trimmed = _trim_reward(event.data)
        return event.model_copy(update={"data": trimmed})
    return event


def _without_routed_experts(event: Event) -> Event:
    if event.event_type != "model_request" or "routed_experts" not in event.data:
        return event
    data = dict(event.data)
    data.pop("routed_experts")
    return event.model_copy(update={"data": data})


def _triplet_events(events: list[Event]) -> list[Event]:
    """Use raw image URLs for retry detection without including them in the triplet view."""
    trimmed = [_to_triplet_format(event) for event in events]
    superseded = superseded_indices(
        prompt_key(triplet.data["prompt_token_ids"], request_image_urls(raw.data))
        if raw.event_type == "model_request"
        else None
        for raw, triplet in zip(events, trimmed, strict=True)
    )
    return [event for index, event in enumerate(trimmed) if index not in superseded]


@router.post("/rollouts/{rollout_id}/attempt/{attempt_id}/events", response_model=Event)
async def post_event(rollout_id: str, body: EventCreate, attempt_id: str) -> Event:
    """Post an event for one rollout attempt."""
    return record_event(rollout_id, attempt_id, body.event_type, body.data)


@router.get("/rollouts/{rollout_id}/events", response_model=list[Event])
async def query_events(
    rollout_id: str,
    event_type: str | None = None,
    format: str | None = Query(None, description="Set to 'triplet' to trim events for RL training"),
    include_routed_experts: bool = True,
) -> list[Event]:
    """Query events for the default rollout attempt."""
    events = _query_events(
        rollout_id=rollout_id,
        event_type=event_type,
    )
    if format == "triplet":
        events = _triplet_events(events)
    if not include_routed_experts:
        events = [_without_routed_experts(event) for event in events]
    return events
