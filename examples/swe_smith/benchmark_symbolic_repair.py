#!/usr/bin/env python3
# Copyright (c) Microsoft. All rights reserved.

"""Matched local-model experiment with feedback ablation and reserved token budgets."""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import platform
import re
import subprocess
import time
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal, Protocol, TypedDict
from urllib.parse import urlsplit

from .repair_tasks import TASKS, RepairTask

Arm = Literal["no_feedback", "raw", "compact"]
ARMS: tuple[Arm, ...] = ("no_feedback", "raw", "compact")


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
    args = parser.parse_args()
    if min(args.trials, args.max_attempts, args.max_output_tokens, args.max_total_tokens) < 1:
        parser.error("trials and all budgets must be positive")
    if args.output.exists():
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
    report["runs"] = runs

    # Persist each completed arm so interruption never silently erases paid/model work.
    def save() -> None:
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    save()
    for task in TASKS:
        initial = checker.check(task, task.broken_source)
        if initial.phase != "compile" or initial.returncode in {0, 124}:
            raise ValueError(f"{task.name}: fixture must fail compilation without a timeout: {initial}")
        for trial in range(args.trials):
            offset = (TASKS.index(task) + trial) % len(ARMS)
            order = ARMS[offset:] + ARMS[:offset]
            for arm in order:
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
                ) as exc:
                    report["error"] = {
                        "task": task.name,
                        "trial": trial,
                        "arm": arm,
                        "type": type(exc).__name__,
                        "message": str(exc),
                        "last_model_response": model.last_response,
                    }
                    save()
                    raise
                runs.append(result)
                del report["in_progress"]
                save()
                print(f"{task.name} trial={trial} {arm}: solved={result['solved']}", flush=True)
    report["summary"] = summarize(runs)
    save()
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
