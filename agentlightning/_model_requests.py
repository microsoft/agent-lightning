# Copyright (c) Microsoft. All rights reserved.

"""Request identity shared by the triplet view and the VERL rollout manager."""

from __future__ import annotations

import json
from collections.abc import Iterable
from typing import Any

PromptKey = tuple[tuple[int, ...], tuple[str, ...]]


def image_urls_from_messages(messages: Any) -> list[str]:
    if not isinstance(messages, list):
        return []
    image_urls: list[str] = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        if isinstance(content, str) and content.lstrip().startswith("["):
            try:
                content = json.loads(content)  # Some clients serialize content parts as JSON text.
            except (ValueError, RecursionError):
                continue
        if isinstance(content, list):
            for content_part in content:
                if not isinstance(content_part, dict) or content_part.get("type") != "image_url":
                    continue
                image_url = content_part.get("image_url")
                if isinstance(image_url, dict) and isinstance(image_url.get("url"), str):
                    image_urls.append(image_url["url"])
    return image_urls


def request_image_urls(data: dict[str, Any]) -> list[str]:
    request = data.get("request")
    return image_urls_from_messages(request.get("messages")) if isinstance(request, dict) else []


def request_token_ids(data: dict[str, Any]) -> tuple[list[int], list[int]]:
    """Handle chat completions, per-choice prompt IDs and legacy streaming chunks."""
    resp = data.get("response")
    prompt_token_ids: list[int] = []
    response_token_ids: list[int] = []

    if isinstance(resp, dict):
        prompt_token_ids = resp.get("prompt_token_ids", [])
        choices = resp.get("choices", [])
        if choices:
            if not prompt_token_ids:
                prompt_token_ids = choices[0].get("prompt_token_ids", [])
            response_token_ids = choices[0].get("token_ids", [])
    elif isinstance(resp, list):
        # Legacy: raw SSE chunks (pre-assembly format, backward compat).
        for chunk in resp:
            if not prompt_token_ids and chunk.get("prompt_token_ids"):
                prompt_token_ids = chunk["prompt_token_ids"]
            choices = chunk.get("choices", [])
            if choices:
                tids = choices[0].get("token_ids")
                if tids:
                    response_token_ids.extend(tids)
    return prompt_token_ids, response_token_ids


def prompt_key(prompt_ids: Any, image_urls: list[str]) -> PromptKey | None:
    """Image placeholders alone cannot distinguish different pixels or image order."""
    if not isinstance(prompt_ids, list) or not prompt_ids or any(type(token) is not int for token in prompt_ids):
        return None
    return tuple(prompt_ids), tuple(image_urls)


def superseded_indices(keys: Iterable[PromptKey | None]) -> set[int]:
    """Keep the last occurrence of each valid key and every unkeyed entry."""
    latest: dict[PromptKey, int] = {}
    superseded: set[int] = set()
    for index, key in enumerate(keys):
        if key is None:
            continue
        if key in latest:
            superseded.add(latest[key])
        latest[key] = index
    return superseded
