#!/usr/bin/env python3
# Copyright (c) Microsoft. All rights reserved.

"""Matched local-model experiment with feedback ablation and reserved token budgets."""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import math
import os
import platform
import re
import stat
import subprocess
import time
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Protocol, TypedDict, cast
from urllib.parse import urlsplit

from .repair_tasks import TASKS, RepairTask

Arm = Literal["no_feedback", "raw", "compact"]
ARMS: tuple[Arm, ...] = ("no_feedback", "raw", "compact")
CONTROLLER_POLICY = "symbolic-repair-v2-legacy-compact"


@dataclass(frozen=True)
class Check:
    phase: str
    returncode: int
    output: str

    @property
    def passed(self) -> bool:
        return self.phase == "test" and self.returncode == 0


class Checker(Protocol):
    def check(self, task: RepairTask, source: str, *, heldout: bool = False) -> Check: ...


@dataclass(frozen=True)
class Generation:
    source: str
    prompt_tokens: int
    completion_tokens: int


class Attempt(TypedDict):
    prompt: str
    source: str
    prompt_tokens: int
    completion_tokens: int
    check: dict[str, object]


class RepairRun(TypedDict):
    task: str
    language: str
    arm: Arm
    seed: int
    attempts: list[Attempt]
    prompt_tokens: int
    completion_tokens: int
    public_passed: bool
    heldout: dict[str, object]
    solved: bool
    elapsed_seconds: float
    stop_reason: str
    token_budget: int | None


class Model(Protocol):
    prompt_token_limit: int

    def generate(self, prompt: str, *, seed: int, max_output_tokens: int) -> Generation: ...


class DockerChecker:
    def __init__(self, image: str) -> None:
        if not image or image.startswith("-"):
            raise ValueError("image must be a nonempty Docker image reference")
        self.image = image

    def run(self, language: str, source: str = "") -> object:
        name = "agl-symbolic-" + uuid.uuid4().hex
        command = [
            "docker",
            "run",
            "--rm",
            "--pull=never",
            "--name",
            name,
            "--network",
            "none",
            "--read-only",
            "--tmpfs",
            "/work:rw,exec,nosuid,nodev,size=128m,mode=1777",
            "--tmpfs",
            "/tmp:rw,noexec,nosuid,nodev,size=16m,mode=1777",
            "--workdir",
            "/work",
            "--user",
            "65534:65534",
            "--memory",
            "512m",
            "--memory-swap",
            "512m",
            "--cpus",
            "1",
            "--pids-limit",
            "64",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "-i",
            self.image,
            language,
        ]
        try:
            result = subprocess.run(
                command, input=source, capture_output=True, text=True, encoding="utf-8", timeout=60, check=True
            )
        except subprocess.TimeoutExpired:
            # Killing docker's client does not guarantee that its container stops.
            subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=30, check=True)
            raise
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"Docker checker failed (exit {exc.returncode}): {exc.stderr}") from exc
        return json.loads(result.stdout)

    def check(self, task: RepairTask, source: str, *, heldout: bool = False) -> Check:
        program = task.program(source, heldout=heldout)
        if len(program.encode("utf-8")) > 64_000:
            raise ValueError("candidate plus harness exceeds the checker's 64000-byte input limit")
        data = self.run(task.language, program)
        if (
            not isinstance(data, dict)
            or data.get("phase") not in {"compile", "test"}
            or type(data.get("returncode")) is not int
            or not isinstance(data.get("output"), str)
        ):
            raise ValueError(f"invalid checker response: {data!r}")
        return Check(data["phase"], data["returncode"], data["output"])


class OllamaModel:
    prompt_token_limit = 4096

    def __init__(self, endpoint: str, model: str) -> None:
        url = urlsplit(endpoint)
        if (
            url.scheme != "http"
            or url.hostname not in {"localhost", "127.0.0.1", "::1"}
            or url.username
            or url.password
            or url.path not in {"", "/"}
            or url.query
            or url.fragment
        ):
            raise ValueError("endpoint must be a loopback HTTP Ollama origin without credentials or a path")
        self.host = url.hostname
        self.port = url.port or 11434
        self.model = model
        self.last_response: dict[str, object] | None = None

    def request(self, path: str, payload: dict[str, object] | None = None) -> dict[str, object]:
        connection = http.client.HTTPConnection(self.host, self.port, timeout=600)
        try:
            connection.request(
                "GET" if payload is None else "POST",
                path,
                body=None if payload is None else json.dumps(payload),
                headers={"Content-Type": "application/json"},
            )
            response = connection.getresponse()
            body = response.read()
            if response.status != 200:
                raise RuntimeError(f"Ollama {path}: HTTP {response.status}: {body[:1000]!r}")
            data = json.loads(body)
            if not isinstance(data, dict) or "error" in data:
                raise ValueError(f"invalid Ollama response: {data!r}")
            return data
        finally:
            connection.close()

    def generate(self, prompt: str, *, seed: int, max_output_tokens: int) -> Generation:
        self.last_response = None
        data = self.request(
            "/api/chat",
            {
                "model": self.model,
                "stream": False,
                "messages": [
                    {
                        "role": "system",
                        "content": "Repair the source. Return JSON with only a source string. "
                        "Do not include tests, main, Main, process control, file access, or network access.",
                    },
                    {"role": "user", "content": prompt},
                ],
                "format": {
                    "type": "object",
                    "properties": {"source": {"type": "string"}},
                    "required": ["source"],
                    "additionalProperties": False,
                },
                "options": {
                    "seed": seed,
                    "temperature": 0,
                    "num_predict": max_output_tokens,
                    "num_ctx": 4096,
                    "num_thread": 4,
                },
            },
        )
        self.last_response = data
        if data.get("done") is not True:
            raise ValueError("Ollama returned an incomplete generation")
        prompt_tokens, completion_tokens = data.get("prompt_eval_count"), data.get("eval_count")
        if (
            not isinstance(prompt_tokens, int)
            or isinstance(prompt_tokens, bool)
            or prompt_tokens <= 0
            or not isinstance(completion_tokens, int)
            or isinstance(completion_tokens, bool)
            or completion_tokens <= 0
        ):
            raise ValueError(
                "Ollama must report positive prompt_eval_count and eval_count; no token estimates are used"
            )
        message = data.get("message")
        if not isinstance(message, dict) or not isinstance(message.get("content"), str):
            raise ValueError("Ollama response has no message content")
        # Invalid/truncated structured output is an explicit experiment failure, not a free retry.
        content = json.loads(message["content"])
        if not isinstance(content, dict) or not isinstance(content.get("source"), str) or not content["source"].strip():
            raise ValueError("model response must contain a nonempty source string")
        return Generation(content["source"], prompt_tokens, completion_tokens)


def feedback(check: Check, arm: Arm) -> str:
    if arm == "no_feedback":
        return "No checker feedback is available. Review the implementation against the task."
    if arm not in {"raw", "compact"}:
        raise ValueError(f"unknown experiment arm: {arm}")
    header = f"{check.phase} exit={check.returncode}\n"
    if arm == "raw" or check.phase != "compile":
        return header + check.output
    lines = check.output.splitlines()
    keep: set[int] = set()
    for index, line in enumerate(lines):
        if re.search(r"\berror(?:\[[A-Z0-9]+\])?:|\bexpected\b|\bfound\b|\bhelp:", line):
            keep.update(range(index, min(index + 3, len(lines))))
    text = "\n".join(lines[index] for index in sorted(keep)) if keep else check.output
    if len(text) > 2000:
        text = text[:2000] + "\n[compact diagnostic truncated]"
    return header + text


def repair(
    task: RepairTask,
    model: Model,
    checker: Checker,
    initial: Check,
    *,
    arm: Arm,
    seed: int,
    max_attempts: int,
    max_output_tokens: int,
    max_total_tokens: int | None = None,
    on_attempt: Callable[[Attempt], None] | None = None,
) -> RepairRun:
    if max_attempts < 1 or max_output_tokens < 1:
        raise ValueError("attempt and output-token budgets must be positive")
    if initial.passed:
        raise ValueError("the broken source must fail before repair")
    if arm not in ARMS:
        raise ValueError(f"unknown experiment arm: {arm}")
    if max_total_tokens is not None and (max_total_tokens < 1 or model.prompt_token_limit < 1):
        raise ValueError("total-token budget and model prompt-token bound must be positive")
    source, check = task.broken_source, initial
    attempts: list[Attempt] = []
    started = time.monotonic()
    spent = 0
    stop_reason = "attempt_budget"
    for attempt in range(max_attempts):
        output_limit = max_output_tokens
        if max_total_tokens is not None:
            output_limit = min(output_limit, max_total_tokens - spent - model.prompt_token_limit)
            if output_limit < 1:
                stop_reason = "token_budget"
                break
        diagnostic = feedback(check, arm)
        prompt = (
            f"Language: {task.language}\nTask: {task.instruction}\n"
            f"Current source:\n{source}\nChecker feedback:\n{diagnostic}\n"
            "Return the complete repaired implementation, including required headers/imports."
        )
        generation = model.generate(prompt, seed=seed + attempt, max_output_tokens=output_limit)
        if generation.prompt_tokens <= 0 or generation.completion_tokens <= 0:
            raise ValueError("model must return positive measured usage")
        source = generation.source
        attempts.append(
            {
                "prompt": prompt,
                "source": generation.source,
                "prompt_tokens": generation.prompt_tokens,
                "completion_tokens": generation.completion_tokens,
                "check": {"phase": "pending"},
            }
        )
        if on_attempt is not None:
            on_attempt(attempts[-1])
        spent += generation.prompt_tokens + generation.completion_tokens
        if max_total_tokens is not None and (
            generation.prompt_tokens > model.prompt_token_limit
            or generation.completion_tokens > output_limit
            or spent > max_total_tokens
        ):
            raise ValueError("provider usage exceeded the reserved token bound; experiment cannot enforce its budget")
        check = checker.check(task, source)
        attempts[-1]["check"] = asdict(check)
        if check.passed and arm != "no_feedback":
            stop_reason = "public_passed"
            break
    # Never feed held-out verdicts back into the repair loop.
    heldout = checker.check(task, source, heldout=True)
    return {
        "task": task.name,
        "language": task.language,
        "arm": arm,
        "seed": seed,
        "attempts": attempts,
        "prompt_tokens": sum(item["prompt_tokens"] for item in attempts),
        "completion_tokens": sum(item["completion_tokens"] for item in attempts),
        "public_passed": check.passed,
        "heldout": asdict(heldout),
        "solved": check.passed and heldout.passed,
        "elapsed_seconds": time.monotonic() - started,
        "stop_reason": stop_reason,
        "token_budget": max_total_tokens,
    }


def summarize(runs: list[RepairRun]) -> dict[str, object]:
    arms = {}
    pairs: dict[tuple[str, int], dict[str, bool]] = {}
    for run in runs:
        key = (run["task"], run["seed"])
        pair = pairs.setdefault(key, {})
        if run["arm"] in pair:
            raise ValueError("duplicate task/seed/arm result")
        pair[run["arm"]] = run["solved"]
    expected = set(ARMS) if any(run["arm"] == "no_feedback" for run in runs) else {"raw", "compact"}
    if not pairs or any(set(pair) != expected for pair in pairs.values()):
        raise ValueError("summary requires complete matched task/seed/arm results")
    for arm in ARMS:
        if arm not in expected:
            continue
        selected = [run for run in runs if run["arm"] == arm]
        prompt = sum(run["prompt_tokens"] for run in selected)
        completion = sum(run["completion_tokens"] for run in selected)
        arms[arm] = {
            "runs": len(selected),
            "solved": sum(bool(run["solved"]) for run in selected),
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": prompt + completion,
        }
    raw, compact = arms["raw"]["total_tokens"], arms["compact"]["total_tokens"]
    regressions = sum(bool(pair["raw"]) and not pair["compact"] for pair in pairs.values())
    return {
        "arms": arms,
        "paired_regressions": regressions,
        "token_reduction_fraction": (raw - compact) / raw if raw else None,
        "lower_tokens_without_observed_regression": compact < raw
        and regressions == 0
        and arms["compact"]["solved"] > 0,
        "matched_groups": len(pairs),
        "unique_tasks": len({task for task, _ in pairs}),
        "feedback_vs_no_feedback": {
            arm: {
                "gains": sum(not pair["no_feedback"] and pair[arm] for pair in pairs.values()),
                "regressions": sum(pair["no_feedback"] and not pair[arm] for pair in pairs.values()),
            }
            for arm in ("raw", "compact")
            if "no_feedback" in expected
        },
    }


def digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode("utf-8")).hexdigest()


class AtomicReport:
    """Create new evidence exclusively, then atomically checkpoint only our own file."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.identity: tuple[int, int] | None = None

    def save(self, report: dict[str, object]) -> None:
        temporary = self.path.with_name(f".{self.path.name}.{uuid.uuid4().hex}.tmp")
        try:
            with temporary.open("x", encoding="utf-8", newline="\n") as stream:
                stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            temporary_stat = temporary.lstat()
            if self.identity is None:
                # link, unlike replace, cannot clobber a concurrently created output.
                os.link(temporary, self.path)
            else:
                try:
                    existing = self.path.lstat()
                except FileNotFoundError as exc:
                    raise ValueError("report missing or unresolved symlink; refusing checkpoint") from exc
                if stat.S_ISLNK(existing.st_mode) or getattr(existing, "st_reparse_tag", 0):
                    raise ValueError("refusing to replace report symlink")
                if (existing.st_dev, existing.st_ino) != self.identity:
                    raise ValueError("report was replaced externally")
                os.replace(temporary, self.path)
            self.identity = (temporary_stat.st_dev, temporary_stat.st_ino)
        finally:
            temporary.unlink(missing_ok=True)


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate snapshot field: {key}")
        result[key] = value
    return result


def _positive_integer(value: object) -> bool:
    return type(value) is int and cast(int, value) > 0


def _check_passed(value: object) -> bool:
    if (
        not isinstance(value, dict)
        or value.get("phase") not in {"compile", "test"}
        or type(value.get("returncode")) is not int
        or not isinstance(value.get("output"), str)
    ):
        raise ValueError("invalid snapshot checker result")
    return value["phase"] == "test" and value["returncode"] == 0


def _model_identity(report: dict[str, Any]) -> dict[str, Any]:
    inventory = report.get("model_inventory")
    if not isinstance(inventory, dict) or not isinstance(inventory.get("models"), list):
        raise ValueError("invalid model inventory")
    models = inventory["models"]
    if any(
        not isinstance(item, dict) or not isinstance(item.get("digest"), str) or not item["digest"] for item in models
    ):
        raise ValueError("model inventory requires measured digests")
    selected = [item for item in models if report.get("model") in (item.get("name"), item.get("model"))]
    if len(selected) != 1:
        raise ValueError("selected model identity must be unique in inventory")
    return selected[0]


def _validate_failed_arm(marker: object, budget: dict[str, int]) -> tuple[str, int, str]:
    if not isinstance(marker, dict):
        raise ValueError("invalid failed-arm marker")
    task, trial, arm = marker.get("task"), marker.get("trial"), marker.get("arm")
    if (
        not isinstance(task, str)
        or task not in {task.name for task in TASKS}
        or type(trial) is not int
        or trial not in range(budget["trials"])
        or not isinstance(arm, str)
        or arm not in ARMS
    ):
        raise ValueError("unexpected failed-arm task/trial/arm")
    error, attempts, provenance = marker.get("error"), marker.get("attempts"), marker.get("provenance")
    if (
        not isinstance(error, dict)
        or any(error.get(key) != marker[key] for key in ("task", "trial", "arm"))
        or not isinstance(error.get("type"), str)
        or not isinstance(error.get("message"), str)
        or "last_model_response" not in error
        or not isinstance(attempts, list)
        or len(attempts) > budget["max_attempts"]
        or not isinstance(provenance, dict)
        or provenance.get("origin") not in {"resume", "current_invocation"}
        or (
            provenance["origin"] == "resume"
            and (
                not isinstance(provenance.get("source_sha256"), str)
                or re.fullmatch(r"[a-f0-9]{64}", provenance["source_sha256"]) is None
            )
        )
        or marker.get("interrupted_call_usage")
        != {
            "status": "unknown",
            "prompt_tokens": None,
            "completion_tokens": None,
        }
    ):
        raise ValueError("invalid failed-arm error/accounting/provenance")
    spent = 0
    for attempt in attempts:
        if (
            not isinstance(attempt, dict)
            or not _positive_integer(attempt.get("prompt_tokens"))
            or not _positive_integer(attempt.get("completion_tokens"))
            or attempt["prompt_tokens"] > budget["reserved_prompt_tokens_per_call"]
            or attempt["completion_tokens"]
            > min(
                budget["max_output_tokens_per_call"],
                budget["max_total_tokens_per_arm"] - spent - budget["reserved_prompt_tokens_per_call"],
            )
            or not isinstance(attempt.get("prompt"), str)
            or not attempt["prompt"].strip()
            or not isinstance(attempt.get("source"), str)
            or not attempt["source"].strip()
        ):
            raise ValueError("invalid failed-arm attempt accounting")
        if attempt.get("check") != {"phase": "pending"}:
            _check_passed(attempt.get("check"))
        spent += attempt["prompt_tokens"] + attempt["completion_tokens"]
    return task, 1729 + trial, arm


def _failed_arm(error: object, partial: dict[str, Any], provenance: dict[str, object]) -> dict[str, Any]:
    return {
        "task": partial["task"],
        "trial": partial["trial"],
        "arm": partial["arm"],
        "attempts": partial["attempts"],
        "error": error,
        "provenance": provenance,
        "interrupted_call_usage": {"status": "unknown", "prompt_tokens": None, "completion_tokens": None},
    }


def resume_report(
    path: Path,
    current: dict[str, object],
    *,
    keep_going: bool = False,
) -> tuple[list[RepairRun], dict[str, object]]:
    """Validate all evidence and identities before permitting any new inference."""
    source = path.read_bytes()
    previous = json.loads(source, object_pairs_hook=_unique_object)
    if not isinstance(previous, dict):
        raise ValueError("snapshot must be an object")
    for key in (
        "schema_version",
        "model",
        "ollama",
        "image",
        "image_id",
        "compilers",
        "budget",
        "arms",
        "task_manifest_sha256",
    ):
        if key not in previous or digest(previous[key]) != digest(current[key]):
            raise ValueError(f"snapshot identity/budget mismatch: {key}")
    # Schema 2 predates explicit policy metadata and used this exact legacy controller.
    if previous.get("controller_policy", CONTROLLER_POLICY) != current.get("controller_policy", CONTROLLER_POLICY):
        raise ValueError("snapshot controller policy mismatch")
    if previous["schema_version"] != 2 or not isinstance(previous.get("runs"), list):
        raise ValueError("unsupported snapshot schema or runs")
    if (
        not isinstance(previous["ollama"], dict)
        or not isinstance(previous["ollama"].get("version"), str)
        or not previous["ollama"]["version"]
        or not isinstance(previous["image_id"], str)
        or not previous["image_id"].startswith("sha256:")
        or not isinstance(previous["compilers"], dict)
        or any(not previous["compilers"].get(language) for language in {task.language for task in TASKS})
    ):
        raise ValueError("snapshot requires Ollama, image and compiler identities")
    identity = _model_identity(previous)
    if identity != _model_identity(current):
        raise ValueError("selected model identity mismatch")
    inventory_digest = digest(previous["model_inventory"])
    if inventory_digest != digest(current["model_inventory"]):
        raise ValueError("model inventory digest mismatch")
    if previous.get("model_inventory_sha256", inventory_digest) != inventory_digest:
        raise ValueError("invalid recorded model inventory digest")
    budget = cast(dict[str, int], current["budget"])
    tasks = {task.name: task for task in TASKS}
    seen: set[tuple[str, int, str]] = set()
    for run in previous["runs"]:
        if not isinstance(run, dict):
            raise ValueError("invalid snapshot run")
        task, seed, arm = run.get("task"), run.get("seed"), run.get("arm")
        if (
            not isinstance(task, str)
            or task not in tasks
            or type(seed) is not int
            or seed not in range(1729, 1729 + budget["trials"])
            or not isinstance(arm, str)
            or arm not in ARMS
            or run.get("language") != tasks[task].language
        ):
            raise ValueError("unexpected snapshot task/seed/arm")
        key = (task, seed, arm)
        if key in seen:
            raise ValueError("duplicate task/seed/arm result")
        seen.add(key)
        attempts = run.get("attempts")
        if not isinstance(attempts, list) or len(attempts) > budget["max_attempts"]:
            raise ValueError("invalid attempt accounting")
        spent = 0
        public_passed = False
        for index, attempt in enumerate(attempts):
            if not isinstance(attempt, dict):
                raise ValueError("invalid snapshot attempt")
            output_limit = min(
                budget["max_output_tokens_per_call"],
                budget["max_total_tokens_per_arm"] - spent - budget["reserved_prompt_tokens_per_call"],
            )
            if (
                not _positive_integer(attempt.get("prompt_tokens"))
                or not _positive_integer(attempt.get("completion_tokens"))
                or attempt["prompt_tokens"] > budget["reserved_prompt_tokens_per_call"]
                or attempt["completion_tokens"] > output_limit
                or not isinstance(attempt.get("prompt"), str)
                or not attempt["prompt"].strip()
                or not isinstance(attempt.get("source"), str)
                or not attempt["source"].strip()
            ):
                raise ValueError("attempt accounting exceeds reserved token bounds or has invalid source/prompt")
            spent += attempt["prompt_tokens"] + attempt["completion_tokens"]
            public_passed = _check_passed(attempt.get("check"))
            if public_passed and arm != "no_feedback" and index != len(attempts) - 1:
                raise ValueError("feedback arm continued after public success")
        for field in ("prompt_tokens", "completion_tokens"):
            if type(run.get(field)) is not int or run[field] != sum(attempt[field] for attempt in attempts):
                raise ValueError("run token accounting does not match attempts")
        heldout_passed = _check_passed(run.get("heldout"))
        if (
            type(run.get("public_passed")) is not bool
            or run["public_passed"] != public_passed
            or type(run.get("solved")) is not bool
            or run["solved"] != (public_passed and heldout_passed)
            or run.get("token_budget") != budget["max_total_tokens_per_arm"]
            or type(run.get("elapsed_seconds")) not in (int, float)
            or not math.isfinite(run["elapsed_seconds"])
            or run["elapsed_seconds"] < 0
        ):
            raise ValueError("inconsistent snapshot verdict, budget or elapsed time")
        reason = run.get("stop_reason")
        remaining = budget["max_total_tokens_per_arm"] - spent - budget["reserved_prompt_tokens_per_call"]
        if (
            reason not in {"public_passed", "attempt_budget", "token_budget"}
            or (reason == "public_passed") != (public_passed and arm != "no_feedback")
            or (reason == "attempt_budget" and len(attempts) != budget["max_attempts"])
            or (reason == "token_budget" and (remaining >= 1 or len(attempts) >= budget["max_attempts"]))
        ):
            raise ValueError("inconsistent snapshot stopping/accounting")
    failed_arms = previous.get("failed_arms", [])
    if not isinstance(failed_arms, list):
        raise ValueError("invalid failed-arms collection")
    for marker in failed_arms:
        key = _validate_failed_arm(marker, budget)
        if key in seen:
            raise ValueError("duplicate completed/failed task/seed/arm")
        seen.add(key)
    if failed_arms and not keep_going:
        raise ValueError("snapshot has unresolved failed arms; use --keep-going to preserve and skip them")
    partial = previous.get("in_progress")
    error = previous.get("error")
    if partial is not None:
        if (
            not isinstance(partial, dict)
            or partial.get("task") not in tasks
            or type(partial.get("trial")) is not int
            or partial["trial"] not in range(budget["trials"])
            or partial.get("arm") not in ARMS
            or not isinstance(partial.get("attempts"), list)
        ):
            raise ValueError("invalid in-progress snapshot")
        if (partial["task"], 1729 + partial["trial"], partial["arm"]) in seen:
            raise ValueError("duplicate completed/in-progress arm")
        if partial["attempts"] and not (keep_going and error is not None):
            raise ValueError("cannot resume partial arm with completed calls; refusing to redo/double spend")
    if error is not None:
        if (
            not isinstance(error, dict)
            or partial is None
            or any(error.get(key) != partial[key] for key in ("task", "trial", "arm"))
            or not isinstance(error.get("type"), str)
            or not isinstance(error.get("message"), str)
            or "last_model_response" not in error
        ):
            raise ValueError("invalid prior error provenance")
        if error["last_model_response"] is not None and not keep_going:
            raise ValueError("cannot retry an interrupted arm with a model response; usage may already be spent")
        if keep_going:
            _validate_failed_arm(
                _failed_arm(error, partial, {"origin": "resume", "source_sha256": hashlib.sha256(source).hexdigest()}),
                budget,
            )
    runs = cast(list[RepairRun], previous["runs"])
    if "summary" in previous and previous["summary"] != summarize(runs):
        raise ValueError("invalid snapshot summary")
    recovery: dict[str, object] = {
        "source": str(path),
        "source_sha256": hashlib.sha256(source).hexdigest(),
        "source_lf_sha256": hashlib.sha256(source.replace(b"\r\n", b"\n")).hexdigest(),
        "intervention": "Explicit recovery of an interrupted study; not an independent clean run.",
        "prior_error": error,
        "prior_in_progress": partial,
        "prior_recovery": previous.get("recovery"),
        "prior_failed_arms": failed_arms,
        "controller_policy": previous.get("controller_policy", CONTROLLER_POLICY),
        "interrupted_call_usage": {
            "status": "unknown" if partial is not None else "no_in_progress_call_recorded",
            "prompt_tokens": None,
            "completion_tokens": None,
            "note": "Completed-run totals exclude any interrupted call; unknown usage is not zero.",
        },
    }
    return runs, recovery


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default="http://127.0.0.1:11434")
    parser.add_argument("--model", default="qwen2.5-coder:1.5b")
    parser.add_argument("--image", default="agl-symbolic-repair:ubuntu24")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--max-output-tokens", type=int, default=1024)
    parser.add_argument("--max-total-tokens", type=int, default=16384, help="Prompt plus completion cap per arm")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume-from", type=Path, help="Recover ORIGINAL evidence into a distinct new --output")
    parser.add_argument(
        "--keep-going",
        action="store_true",
        help="Record failed arms without retrying them, continue other arms, and exit nonzero if incomplete",
    )
    args = parser.parse_args()
    if min(args.trials, args.max_attempts, args.max_output_tokens, args.max_total_tokens) < 1:
        parser.error("trials and all budgets must be positive")
    if args.output.exists() or args.output.is_symlink():
        parser.error("output already exists; choose a new report path to preserve prior evidence")
    model = OllamaModel(args.endpoint, args.model)
    image_id = subprocess.run(
        ["docker", "image", "inspect", "--format", "{{.Id}}", args.image],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    checker = DockerChecker(image_id)
    report: dict[str, object] = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "model": args.model,
        "ollama": model.request("/api/version"),
        "model_inventory": model.request("/api/tags"),
        "image": args.image,
        "image_id": image_id,
        "compilers": checker.run("versions"),
        "budget": {
            "trials": args.trials,
            "max_attempts": args.max_attempts,
            "max_output_tokens_per_call": args.max_output_tokens,
            "context_window": 4096,
            "cpu_threads": 4,
            "request_timeout_seconds": 600,
            "max_total_tokens_per_arm": args.max_total_tokens,
            "reserved_prompt_tokens_per_call": model.prompt_token_limit,
        },
        "schema_version": 2,
        "controller_policy": CONTROLLER_POLICY,
        "arms": ARMS,
        "task_manifest_sha256": hashlib.sha256(
            json.dumps([asdict(task) for task in TASKS], sort_keys=True).encode("utf-8")
        ).hexdigest(),
        "limitations": "Original synthetic compiler-error repairs, not a representative benchmark. "
        "No-feedback uses fixed attempts without verdict-dependent stopping; raw/compact stop on public success. "
        "This compares bounded policies, not isolated diagnostic wording. Server-reported tokens are not billed cost. "
        "Repeated temperature-zero trials are not independent samples. Behavioral checks are not proofs; "
        "generated code can subvert a harness. Docker is defense in depth, not a hostile-code security boundary. "
        "Held-out checks are public repository fixtures, not a contamination-free dataset.",
    }
    runs: list[RepairRun] = []
    failed_arms: list[dict[str, Any]] = []
    if args.resume_from is not None:
        try:
            runs, recovery = resume_report(args.resume_from, report, keep_going=args.keep_going)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            parser.error(f"cannot resume snapshot: {exc}")
        report["recovery"] = recovery
        failed_arms = list(cast(list[dict[str, Any]], recovery["prior_failed_arms"]))
        if args.keep_going and recovery["prior_error"] is not None:
            failed_arms.append(
                _failed_arm(
                    recovery["prior_error"],
                    cast(dict[str, Any], recovery["prior_in_progress"]),
                    {"origin": "resume", "source_sha256": recovery["source_sha256"]},
                )
            )
    if args.keep_going:
        report["failed_arms"] = failed_arms
    report["model_inventory_sha256"] = digest(report["model_inventory"])
    report["runs"] = runs

    # Persist each completed arm so interruption never silently erases paid/model work.
    writer = AtomicReport(args.output)

    def save() -> None:
        writer.save(report)

    save()
    completed = {(run["task"], run["seed"], run["arm"]) for run in runs}
    failed = {(marker["task"], 1729 + marker["trial"], marker["arm"]) for marker in failed_arms}
    for task in TASKS:
        if all((task.name, 1729 + trial, arm) in completed | failed for trial in range(args.trials) for arm in ARMS):
            continue
        initial = checker.check(task, task.broken_source)
        if initial.phase != "compile" or initial.returncode in {0, 124}:
            raise ValueError(f"{task.name}: fixture must fail compilation without a timeout: {initial}")
        for trial in range(args.trials):
            offset = (TASKS.index(task) + trial) % len(ARMS)
            order = ARMS[offset:] + ARMS[:offset]
            for arm in order:
                if (task.name, 1729 + trial, arm) in completed | failed:
                    continue
                print(f"{task.name} trial={trial} {arm}: starting", flush=True)
                partial_attempts: list[Attempt] = []
                report["in_progress"] = {
                    "task": task.name,
                    "trial": trial,
                    "arm": arm,
                    "attempts": partial_attempts,
                }

                def save_attempt(attempt: Attempt, destination: list[Attempt] = partial_attempts) -> None:
                    destination.append(attempt)
                    save()

                save()
                try:
                    result = repair(
                        task,
                        model,
                        checker,
                        initial,
                        arm=arm,
                        seed=1729 + trial,
                        max_attempts=args.max_attempts,
                        max_output_tokens=args.max_output_tokens,
                        max_total_tokens=args.max_total_tokens,
                        on_attempt=save_attempt,
                    )
                except (
                    OSError,
                    ValueError,
                    RuntimeError,
                    subprocess.SubprocessError,
                    http.client.HTTPException,
                    KeyboardInterrupt,
                ) as exc:
                    report["error"] = {
                        "task": task.name,
                        "trial": trial,
                        "arm": arm,
                        "type": type(exc).__name__,
                        "message": str(exc),
                        "last_model_response": model.last_response,
                    }
                    if args.keep_going:
                        failed_arms.append(
                            _failed_arm(
                                report.pop("error"),
                                cast(dict[str, Any], report.pop("in_progress")),
                                {"origin": "current_invocation"},
                            )
                        )
                        failed.add((task.name, 1729 + trial, arm))
                        save()
                        continue
                    save()
                    raise
                runs.append(result)
                del report["in_progress"]
                save()
                print(f"{task.name} trial={trial} {arm}: solved={result['solved']}", flush=True)
    expected_runs = len(TASKS) * args.trials * len(ARMS)
    if len(runs) != expected_runs:
        report["status"] = "incomplete"
        report["completion_error"] = (
            f"experiment incomplete: {len(runs)}/{expected_runs} completed arms; "
            f"{len(failed_arms)} unresolved failed arms; no comparative summary"
        )
        save()
        raise RuntimeError(report["completion_error"])
    report["summary"] = summarize(runs)
    save()
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
