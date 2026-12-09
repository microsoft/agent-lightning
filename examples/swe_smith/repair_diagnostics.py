# Copyright (c) Microsoft. All rights reserved.

"""Bounded, source-only compiler feedback (no model or compiler dependencies)."""

from __future__ import annotations

import argparse
import re
import sys

_ERROR = re.compile(
    r"^(?:(?:.*?:\d+(?::\d+)?|[\w.+-]+):\s*)?"
    r"(?P<message>(?:fatal\s+)?error(?:\[[^\]\r\n]+\])?\s*:.*)$"
)
_SUMMARY = re.compile(r"^error:\s*(?:aborting due to|could not compile)\b")
_LOCATION = re.compile(r"^\s*(?:-->|:::)\s+\S+:\d+(?::\d+)?")
_ADVICE = re.compile(r"^(?:\s*(?:=\s*)?|.*?:\d+(?::\d+)?:\s*)(?:help|note):")
_CONTEXT = re.compile(r"^(?:\s+\S|\s*\d+\s*\||\s*\|)")
_MARKER = "\n[... truncated ...]"


def _bounded(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    if limit <= len(_MARKER):
        return _MARKER[-limit:] if limit else ""
    return text[: limit - len(_MARKER)] + _MARKER


def compact_diagnostics(output: str, *, limit: int = 2000) -> str:
    """Select original diagnostic lines in order, within ``limit`` characters.

    Distinct primary messages take precedence over repeated messages, then source
    locations, advice, and source/caret context. Repeated primary messages retain
    their first occurrence. Unrecognized output is returned as a bounded prefix,
    never interpreted as success. A truncation marker counts toward the bound.
    Negative limits raise ``ValueError``; zero yields an empty string.
    """
    if limit < 0:
        raise ValueError("limit must be non-negative")
    if not limit or not output:
        return ""

    lines = output.splitlines()
    primaries: list[tuple[int, str]] = []
    for index, line in enumerate(lines):
        match = _ERROR.match(line)
        if match and not _SUMMARY.match(line):
            primaries.append((index, match["message"]))
    if not primaries:
        return _bounded(output, limit)

    # Store indices, not rewritten messages, so locations and code remain evidence.
    priorities: dict[int, int] = {}
    seen: set[str] = set()
    for position, (start, message) in enumerate(primaries):
        if message in seen:
            continue
        seen.add(message)
        priorities[start] = 0
        end = primaries[position + 1][0] if position + 1 < len(primaries) else len(lines)
        for index in range(start + 1, end):
            line = lines[index]
            if _LOCATION.match(line):
                priorities[index] = 1
            elif _ADVICE.match(line):
                priorities[index] = 2
            elif _CONTEXT.match(line) or (index == start + 1 and ".java:" in lines[start]):
                priorities[index] = 3

    # Some wrappers emit the Rust source location before the first error.
    first = primaries[0][0]
    preceding = [index for index in range(first) if _LOCATION.match(lines[index])]
    if preceding:
        for index in range(preceding[-1], first):
            if _LOCATION.match(lines[index]):
                priorities[index] = 1
            elif _CONTEXT.match(lines[index]):
                priorities[index] = 3

    complete = "\n".join(lines[index] for index in sorted(priorities))
    if len(output) <= limit and (complete == output or complete + "\n" == output):
        return output
    if len(complete) + len(_MARKER) <= limit:
        return complete + _MARKER
    if limit <= len(_MARKER):
        return _bounded(output, limit)

    budget = limit - len(_MARKER)
    chosen: dict[int, str] = {}
    for priority in range(4):
        candidates = [index for index in sorted(priorities) if priorities[index] == priority]
        for offset, index in enumerate(candidates):
            remaining = budget - sum(len(line) for line in chosen.values()) - len(chosen)
            if remaining <= 0:
                break
            line = lines[index]
            # Share a tight budget across primaries instead of letting one huge
            # diagnostic hide every later error. Other evidence uses whole lines.
            if priority == 0:
                share = max(0, (remaining + 1) // (len(candidates) - offset) - 1)
                needed = sum(len(lines[item]) + 1 for item in candidates[offset:]) - 1
                chosen[index] = line[:share] if needed > remaining and len(line) > share else line
            elif len(line) <= remaining:
                chosen[index] = line
    return "\n".join(chosen[index] for index in sorted(chosen)) + _MARKER


def main() -> None:
    """Read compiler output from stdin and write bounded feedback to stdout."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=2000, help="maximum output characters (default: 2000)")
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit must be non-negative")
    sys.stdout.write(compact_diagnostics(sys.stdin.read(), limit=args.limit))


if __name__ == "__main__":
    main()
