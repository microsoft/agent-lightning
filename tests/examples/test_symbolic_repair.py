# Copyright (c) Microsoft. All rights reserved.

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from examples.swe_smith import benchmark_symbolic_repair as benchmark
from examples.swe_smith import compiler_check
from examples.swe_smith.repair_tasks import TASKS, RepairTask

FAILURE = benchmark.Check("compile", 1, "solution.cpp:1: error: unknown name\n source\n ^\nexplanation\n" * 10)
PASS = benchmark.Check("test", 0, "")


class ScriptedModel:
    prompt_token_limit = 100

    def __init__(self) -> None:
        self.prompts: list[str] = []
        self.seeds: list[int] = []

    def generate(self, prompt: str, *, seed: int, max_output_tokens: int) -> benchmark.Generation:
        self.prompts.append(prompt)
        self.seeds.append(seed)
        return benchmark.Generation(f"candidate {len(self.prompts)}", 100, max_output_tokens)


class ScriptedChecker:
    def __init__(self, checks: list[benchmark.Check], heldout: benchmark.Check = PASS) -> None:
        self.checks = iter(checks)
        self.heldout = heldout
        self.calls: list[tuple[str, bool]] = []

    def check(self, task: RepairTask, source: str, *, heldout: bool = False) -> benchmark.Check:
        self.calls.append((source, heldout))
        return self.heldout if heldout else next(self.checks)


def test_repair_rechecks_candidates_stops_on_success_and_accounts_all_calls() -> None:
    model, checker = ScriptedModel(), ScriptedChecker([FAILURE, PASS])
    result = benchmark.repair(
        TASKS[0], model, checker, FAILURE, arm="compact", seed=7, max_attempts=3, max_output_tokens=20
    )
    assert result["solved"]
    assert result["prompt_tokens"] == 200
    assert result["completion_tokens"] == 40
    assert model.seeds == [7, 8]
    assert "candidate 1" in model.prompts[1]
    assert checker.calls == [("candidate 1", False), ("candidate 2", False), ("candidate 2", True)]


def test_budget_exhaustion_and_heldout_failure_are_not_success() -> None:
    model, checker = ScriptedModel(), ScriptedChecker([FAILURE, FAILURE])
    result = benchmark.repair(
        TASKS[2], model, checker, FAILURE, arm="raw", seed=1, max_attempts=2, max_output_tokens=10
    )
    assert not result["solved"]
    assert len(result["attempts"]) == 2
    secret = benchmark.Check("test", 1, "HELDOUT_SENTINEL")
    model = ScriptedModel()
    result = benchmark.repair(
        TASKS[2],
        model,
        ScriptedChecker([PASS], secret),
        FAILURE,
        arm="compact",
        seed=1,
        max_attempts=3,
        max_output_tokens=10,
    )
    assert result["public_passed"] and not result["solved"]
    assert all("HELDOUT_SENTINEL" not in prompt for prompt in model.prompts)
    assert len(model.prompts) == 1


def test_no_feedback_does_not_leak_verdicts_or_stop_on_public_success() -> None:
    model = ScriptedModel()
    result = benchmark.repair(
        TASKS[0],
        model,
        ScriptedChecker([PASS, FAILURE]),
        benchmark.Check("compile", 1, "PUBLIC_SENTINEL"),
        arm="no_feedback",
        seed=7,
        max_attempts=2,
        max_output_tokens=10,
    )
    assert len(model.prompts) == 2
    assert all("PUBLIC_SENTINEL" not in prompt and "exit=" not in prompt for prompt in model.prompts)
    assert not result["solved"]
    assert result["stop_reason"] == "attempt_budget"


def test_total_budget_reserves_prompt_and_reduces_output_before_each_call() -> None:
    model = ScriptedModel()
    result = benchmark.repair(
        TASKS[0],
        model,
        ScriptedChecker([FAILURE, FAILURE]),
        FAILURE,
        arm="raw",
        seed=1,
        max_attempts=3,
        max_output_tokens=20,
        max_total_tokens=225,
    )
    assert [attempt["completion_tokens"] for attempt in result["attempts"]] == [20, 5]
    assert result["prompt_tokens"] + result["completion_tokens"] == 225
    assert result["stop_reason"] == "token_budget"
    model = ScriptedModel()
    result = benchmark.repair(
        TASKS[0],
        model,
        ScriptedChecker([]),
        FAILURE,
        arm="raw",
        seed=1,
        max_attempts=3,
        max_output_tokens=20,
        max_total_tokens=100,
    )
    assert not model.prompts and not result["solved"]
    assert result["stop_reason"] == "token_budget"


def test_provider_exceeding_reserved_usage_is_an_explicit_failure() -> None:
    model = ScriptedModel()
    model.prompt_token_limit = 99
    with pytest.raises(ValueError, match="reserved token bound"):
        benchmark.repair(
            TASKS[0],
            model,
            ScriptedChecker([PASS]),
            FAILURE,
            arm="raw",
            seed=1,
            max_attempts=1,
            max_output_tokens=10,
            max_total_tokens=200,
        )


def test_attempt_checkpoint_retains_calls_before_later_generation_failure() -> None:
    class FailingModel(ScriptedModel):
        def generate(self, prompt: str, *, seed: int, max_output_tokens: int) -> benchmark.Generation:
            if self.prompts:
                raise RuntimeError("later request failed")
            return super().generate(prompt, seed=seed, max_output_tokens=max_output_tokens)

    saved: list[benchmark.Attempt] = []
    with pytest.raises(RuntimeError, match="later request failed"):
        benchmark.repair(
            TASKS[0],
            FailingModel(),
            ScriptedChecker([FAILURE]),
            FAILURE,
            arm="raw",
            seed=1,
            max_attempts=2,
            max_output_tokens=10,
            on_attempt=saved.append,
        )
    assert len(saved) == 1
    assert saved[0]["prompt_tokens"] == 100
    assert saved[0]["source"] == "candidate 1"


@pytest.mark.parametrize("attempts,tokens", [(0, 10), (1, 0), (-1, 10)])
def test_invalid_budgets_fail_before_model_calls(attempts: int, tokens: int) -> None:
    model = ScriptedModel()
    with pytest.raises(ValueError, match="budgets"):
        benchmark.repair(
            TASKS[0],
            model,
            ScriptedChecker([]),
            FAILURE,
            arm="raw",
            seed=1,
            max_attempts=attempts,
            max_output_tokens=tokens,
        )
    assert not model.prompts


def test_compaction_preserves_error_and_bounds_unknown_diagnostics() -> None:
    compact = benchmark.feedback(FAILURE, "compact")
    assert "unknown name" in compact
    assert len(compact) < len(benchmark.feedback(FAILURE, "raw"))
    assert "truncated" in benchmark.feedback(benchmark.Check("compile", 1, "x" * 4000), "compact")
    check = benchmark.Check("test", 1, "check 0 failed")
    assert benchmark.feedback(check, "raw") == benchmark.feedback(check, "compact")


def test_summary_uses_paired_success_not_equal_aggregate_success() -> None:
    runs = []
    cases: list[tuple[str, benchmark.Arm, bool]] = [
        ("a", "raw", True),
        ("a", "compact", False),
        ("b", "raw", False),
        ("b", "compact", True),
    ]
    for task, arm, solved in cases:
        run = benchmark.repair(
            TASKS[0],
            ScriptedModel(),
            ScriptedChecker([PASS]),
            FAILURE,
            arm=arm,
            seed=1,
            max_attempts=1,
            max_output_tokens=10,
        )
        run["task"], run["solved"] = task, solved
        run["prompt_tokens"] = 100 if arm == "raw" else 50
        runs.append(run)
    summary = benchmark.summarize(runs)
    assert summary["paired_regressions"] == 1
    assert not summary["lower_tokens_without_observed_regression"]
    assert summary["token_reduction_fraction"] == pytest.approx(100 / 220)
    with pytest.raises(ValueError, match="complete"):
        benchmark.summarize(runs[:1])
    with pytest.raises(ValueError, match="duplicate"):
        benchmark.summarize(runs + runs)
    baseline = runs[0].copy()
    baseline["arm"], baseline["solved"] = "no_feedback", False
    with pytest.raises(ValueError, match="complete"):
        benchmark.summarize([*runs, baseline])
    summary = benchmark.summarize([runs[0], runs[1], baseline])
    assert summary["matched_groups"] == 1
    assert summary["unique_tasks"] == 1
    assert summary["feedback_vs_no_feedback"] == {
        "raw": {"gains": 1, "regressions": 0},
        "compact": {"gains": 0, "regressions": 0},
    }


def test_ollama_requires_actual_usage_and_structured_source(monkeypatch: pytest.MonkeyPatch) -> None:
    model = benchmark.OllamaModel("http://127.0.0.1:11434", "test")
    response: dict[str, object] = {
        "done": True,
        "message": {"content": json.dumps({"source": "int f() { return 0; }"})},
        "prompt_eval_count": 123,
        "eval_count": 21,
    }
    monkeypatch.setattr(model, "request", lambda *args: response)
    generated = model.generate("repair", seed=1, max_output_tokens=100)
    assert (generated.prompt_tokens, generated.completion_tokens) == (123, 21)
    del response["eval_count"]
    with pytest.raises(ValueError, match="no token estimates"):
        model.generate("repair", seed=1, max_output_tokens=100)
    response["eval_count"] = 21
    response["message"] = {"content": '{"source":'}
    with pytest.raises(json.JSONDecodeError):
        model.generate("repair", seed=1, max_output_tokens=100)


@pytest.mark.parametrize(
    "endpoint",
    [
        "https://example.com",
        "http://example.com",
        "http://localhost/api",
        "http://user:password@localhost",
        "http://localhost/?redirect=remote",
    ],
)
def test_remote_or_credentialed_model_endpoint_is_rejected(endpoint: str) -> None:
    with pytest.raises(ValueError, match="loopback"):
        benchmark.OllamaModel(endpoint, "test")


def test_worker_limits_output_and_times_out(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    code, output = compiler_check.run_command([sys.executable, "-c", "print('x' * 30000)"], 5)
    assert code == 0 and len(output) < 25_000 and "truncated" in output
    code, output = compiler_check.run_command([sys.executable, "-c", "import time; time.sleep(10)"], 0.1)
    assert code == 124 and "timeout" in output


def test_docker_timeout_removes_only_its_named_container(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[str]] = []

    def run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append(command)
        if len(calls) == 1:
            raise subprocess.TimeoutExpired(command, 60)
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(subprocess.TimeoutExpired):
        benchmark.DockerChecker("test:local").run("cpp", "source")
    name = calls[0][calls[0].index("--name") + 1]
    assert calls[1] == ["docker", "rm", "-f", name]
    assert "--network" in calls[0] and calls[0][calls[0].index("--network") + 1] == "none"
    assert "--read-only" in calls[0] and "--cap-drop" in calls[0]
    assert not any(arg in {"-v", "--mount", "--privileged"} for arg in calls[0])


def test_cli_pins_image_and_persists_experiment_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    output = tmp_path / "report.json"
    monkeypatch.setattr(sys, "argv", ["benchmark", "--output", str(output)])
    monkeypatch.setattr(
        subprocess, "run", lambda *args, **kwargs: subprocess.CompletedProcess(args, 0, "sha256:fixed\n", "")
    )
    monkeypatch.setattr(benchmark.OllamaModel, "request", lambda *args: {})

    def run_container(self: benchmark.DockerChecker, language: str, source: str = "") -> object:
        assert self.image == "sha256:fixed"
        return {} if language == "versions" else {"phase": "compile", "returncode": 1, "output": "error"}

    def fail_repair(*args: object, **kwargs: object) -> benchmark.RepairRun:
        raise RuntimeError("model unavailable")

    monkeypatch.setattr(benchmark.DockerChecker, "run", run_container)
    monkeypatch.setattr(benchmark, "repair", fail_repair)
    with pytest.raises(RuntimeError, match="model unavailable"):
        benchmark.main()
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["error"]["task"] == TASKS[0].name
    assert report["error"]["type"] == "RuntimeError"
    assert report["runs"] == [] and "summary" not in report


def test_cli_refuses_to_overwrite_previous_evidence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    output = tmp_path / "report.json"
    output.write_text("original evidence", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["benchmark", "--output", str(output)])
    with pytest.raises(SystemExit) as exc:
        benchmark.main()
    assert exc.value.code == 2
    assert output.read_text(encoding="utf-8") == "original evidence"


def test_docker_startup_failure_includes_daemon_diagnostic(monkeypatch: pytest.MonkeyPatch) -> None:
    def run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        raise subprocess.CalledProcessError(125, command, stderr="No such image: sha256:missing")

    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(RuntimeError, match="No such image: sha256:missing"):
        benchmark.DockerChecker("sha256:missing").run("cpp", "source")


FIXED_SOURCES = {
    "cpp-clamp": "#include <algorithm>\n" + TASKS[0].broken_source,
    "cpp-distinct": "#include <set>\n" + TASKS[1].broken_source,
    "rust-first": TASKS[2].broken_source.replace("values.first()", "*values.first()"),
    "rust-owned": TASKS[3].broken_source.replace("let mut result = value;", "let mut result = value.to_owned();"),
    "java-wide-sum": TASKS[4].broken_source.replace("int total = 0;", "long total = 0;"),
    "java-sorted-copy": "import java.util.Arrays;\n" + TASKS[5].broken_source,
    "cpp-wide-total": "#include <numeric>\n" + TASKS[6].broken_source.replace("end(), 0)", "end(), 0LL)"),
    "rust-absolute": TASKS[7].broken_source.replace("value.abs()", "value.unsigned_abs()"),
    "java-wide-product": TASKS[8].broken_source.replace("(double) a", "(long) a"),
}


@pytest.mark.skipif(not os.environ.get("AGL_SYMBOLIC_IMAGE"), reason="set AGL_SYMBOLIC_IMAGE for Docker integration")
@pytest.mark.parametrize("task", TASKS, ids=lambda task: task.name)
def test_real_compilers_reject_seed_and_accept_reference_repairs(task: RepairTask) -> None:
    checker = benchmark.DockerChecker(os.environ["AGL_SYMBOLIC_IMAGE"])
    broken = checker.check(task, task.broken_source)
    assert broken.phase == "compile" and broken.returncode not in {0, 124}, broken
    for heldout in (False, True):
        fixed = checker.check(task, FIXED_SOURCES[task.name], heldout=heldout)
        assert fixed.passed, fixed
