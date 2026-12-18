# Copyright (c) Microsoft. All rights reserved.

from __future__ import annotations

import copy
import hashlib
import json
import os
import stat
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from examples.swe_smith import benchmark_symbolic_repair as benchmark


@pytest.fixture
def study(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, dict[str, Any], list[str]]:
    calls: list[str] = []
    monkeypatch.setattr(benchmark, "TASKS", benchmark.TASKS[:1])
    monkeypatch.setattr(
        subprocess, "run", lambda *args, **kwargs: subprocess.CompletedProcess(args, 0, "sha256:fixed\n", "")
    )
    inventory = {"models": [{"name": "test:local", "model": "test:local", "digest": "abc123"}]}
    monkeypatch.setattr(
        benchmark.OllamaModel,
        "request",
        lambda self, path: {"version": "test"} if path == "/api/version" else inventory,
    )
    monkeypatch.setattr(
        benchmark.DockerChecker,
        "run",
        lambda *args: {"cpp": "g++ test", "rust": "rustc test", "java": "javac test"},
    )
    monkeypatch.setattr(
        benchmark.DockerChecker,
        "check",
        lambda self, task, source, **kwargs: benchmark.Check(
            "compile" if source == task.broken_source else "test",
            1 if source == task.broken_source else 0,
            "",
        ),
    )

    def generate(self: benchmark.OllamaModel, prompt: str, **kwargs: object) -> benchmark.Generation:
        calls.append(prompt)
        return benchmark.Generation("fixed source", 100, 5)

    monkeypatch.setattr(benchmark.OllamaModel, "generate", generate)
    original = tmp_path / "original.json"
    monkeypatch.setattr(sys, "argv", command(original))
    benchmark.main()
    report = json.loads(original.read_bytes())
    interrupted = report["runs"].pop()
    report.pop("summary")
    report["in_progress"] = {
        "task": interrupted["task"],
        "trial": 0,
        "arm": interrupted["arm"],
        "attempts": [],
    }
    report["error"] = {
        "task": interrupted["task"],
        "trial": 0,
        "arm": interrupted["arm"],
        "type": "TimeoutError",
        "message": "timed out",
        "last_model_response": None,
    }
    original.write_text(json.dumps(report), encoding="utf-8")
    calls.clear()
    return original, report, calls


def command(output: Path, source: Path | None = None) -> list[str]:
    args = [
        "benchmark",
        "--model",
        "test:local",
        "--trials",
        "1",
        "--max-attempts",
        "1",
        "--max-output-tokens",
        "10",
        "--max-total-tokens",
        "8192",
        "--output",
        str(output),
    ]
    return args if source is None else [*args, "--resume-from", str(source)]


def test_recovery_reuses_completed_arms_and_preserves_unknown_usage(
    study: tuple[Path, dict[str, Any], list[str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, prior, calls = study
    before = source.read_bytes()
    output = source.with_name("recovered.json")
    monkeypatch.setattr(sys, "argv", command(output, source))
    benchmark.main()
    result = json.loads(output.read_bytes())
    assert len(calls) == 1
    assert result["runs"][:2] == prior["runs"]
    assert source.read_bytes() == before
    recovery = result["recovery"]
    assert recovery["source_sha256"] == hashlib.sha256(before).hexdigest()
    assert recovery["prior_error"] == prior["error"]
    assert recovery["prior_in_progress"] == prior["in_progress"]
    assert recovery["interrupted_call_usage"]["status"] == "unknown"
    assert recovery["interrupted_call_usage"]["prompt_tokens"] is None
    assert "not an independent clean run" in recovery["intervention"]
    assert len(result["runs"]) == 3 and result["summary"]["matched_groups"] == 1
    assert not list(output.parent.glob(".*.tmp"))


def test_recovery_records_distinct_raw_but_equivalent_normalized_newline_hashes(
    study: tuple[Path, dict[str, Any], list[str]],
) -> None:
    source, prior, _ = study
    lf = (json.dumps(prior, indent=2) + "\n").encode("utf-8")
    crlf = lf.replace(b"\n", b"\r\n")
    source.write_bytes(lf)
    _, lf_recovery = benchmark.resume_report(source, prior)
    assert source.read_bytes() == lf
    source.write_bytes(crlf)
    _, crlf_recovery = benchmark.resume_report(source, prior)
    assert source.read_bytes() == crlf
    assert lf_recovery["source_sha256"] == hashlib.sha256(lf).hexdigest()
    assert crlf_recovery["source_sha256"] == hashlib.sha256(crlf).hexdigest()
    assert lf_recovery["source_sha256"] != crlf_recovery["source_sha256"]
    assert lf_recovery["source_lf_sha256"] == crlf_recovery["source_lf_sha256"] == hashlib.sha256(lf).hexdigest()


@pytest.mark.parametrize(
    "field",
    ["model", "ollama", "image", "image_id", "compilers", "budget", "task_manifest_sha256", "arms"],
)
def test_recovery_rejects_identity_changes(
    study: tuple[Path, dict[str, Any], list[str]],
    field: str,
) -> None:
    source, prior, calls = study
    current = copy.deepcopy(prior)
    current[field] = "changed"
    with pytest.raises(ValueError, match="identity/budget mismatch"):
        benchmark.resume_report(source, current)
    assert not calls


@pytest.mark.parametrize("selected", [True, False])
def test_recovery_rejects_model_and_inventory_digest_changes(
    study: tuple[Path, dict[str, Any], list[str]],
    selected: bool,
) -> None:
    source, prior, _ = study
    current = copy.deepcopy(prior)
    if selected:
        current["model_inventory"]["models"][0]["digest"] = "changed"
    else:
        current["model_inventory"]["models"].append({"name": "other", "digest": "other"})
    with pytest.raises(ValueError, match=r"model identity|inventory digest"):
        benchmark.resume_report(source, current)


@pytest.mark.parametrize(
    "damage",
    ["duplicate", "total", "negative", "output_limit", "public", "heldout", "solved", "stop", "partial", "seed"],
)
def test_recovery_rejects_malformed_and_partially_spent_snapshots(
    study: tuple[Path, dict[str, Any], list[str]],
    damage: str,
) -> None:
    source, prior, _ = study
    broken = copy.deepcopy(prior)
    run = broken["runs"][0]
    if damage == "duplicate":
        broken["runs"].append(copy.deepcopy(run))
    elif damage == "total":
        run["prompt_tokens"] += 1
    elif damage == "negative":
        run["attempts"][0]["prompt_tokens"] = -1
    elif damage == "output_limit":
        run["attempts"][0]["completion_tokens"] = 11
        run["completion_tokens"] = 11
    elif damage == "public":
        run["public_passed"] = False
    elif damage == "heldout":
        run["heldout"]["returncode"] = 1
    elif damage == "solved":
        run["solved"] = False
    elif damage == "stop":
        run["stop_reason"] = "token_budget"
    elif damage == "partial":
        broken["in_progress"]["attempts"] = copy.deepcopy(run["attempts"])
    else:
        run["seed"] = 9999
    source.write_text(json.dumps(broken), encoding="utf-8")
    with pytest.raises(ValueError):
        benchmark.resume_report(source, prior)


def test_legacy_policy_is_explicit_and_changed_policy_is_rejected(
    study: tuple[Path, dict[str, Any], list[str]],
) -> None:
    source, prior, _ = study
    legacy = copy.deepcopy(prior)
    legacy.pop("controller_policy")
    source.write_text(json.dumps(legacy), encoding="utf-8")
    _, recovery = benchmark.resume_report(source, prior)
    assert recovery["controller_policy"] == benchmark.CONTROLLER_POLICY
    legacy["controller_policy"] = "improved-diagnostics"
    source.write_text(json.dumps(legacy), encoding="utf-8")
    with pytest.raises(ValueError, match="controller policy"):
        benchmark.resume_report(source, prior)


def test_model_response_without_attempt_cannot_be_retried(
    study: tuple[Path, dict[str, Any], list[str]],
) -> None:
    source, prior, _ = study
    broken = copy.deepcopy(prior)
    broken["error"]["last_model_response"] = {"prompt_eval_count": 100, "eval_count": 10}
    source.write_text(json.dumps(broken), encoding="utf-8")
    with pytest.raises(ValueError, match="usage may already be spent"):
        benchmark.resume_report(source, prior)


def test_duplicate_json_fields_are_not_silently_discarded(
    study: tuple[Path, dict[str, Any], list[str]],
) -> None:
    source, prior, _ = study
    source.write_text('{"runs": [], "runs": []}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate snapshot field"):
        benchmark.resume_report(source, prior)


def test_cli_rejects_mismatch_before_inference_or_output_creation(
    study: tuple[Path, dict[str, Any], list[str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, prior, calls = study
    prior["budget"]["max_attempts"] = 2
    source.write_text(json.dumps(prior), encoding="utf-8")
    output = source.with_name("recovered.json")
    monkeypatch.setattr(sys, "argv", command(output, source))
    with pytest.raises(SystemExit):
        benchmark.main()
    assert not calls and not output.exists()


def test_recovery_cannot_overwrite_source_or_other_output(
    study: tuple[Path, dict[str, Any], list[str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, _, calls = study
    before = source.read_bytes()
    monkeypatch.setattr(sys, "argv", command(source, source))
    with pytest.raises(SystemExit):
        benchmark.main()
    assert source.read_bytes() == before and not calls
    writer = benchmark.AtomicReport(source)
    with pytest.raises(FileExistsError):
        writer.save({"replacement": True})
    assert source.read_bytes() == before


def test_atomic_checkpoint_does_not_follow_replaced_report_symlink(tmp_path: Path) -> None:
    evidence = tmp_path / "evidence.json"
    evidence.write_text("original", encoding="utf-8")
    output = tmp_path / "new.json"
    writer = benchmark.AtomicReport(output)
    writer.save({"checkpoint": 1})
    output.unlink()
    try:
        output.symlink_to(evidence)
    except OSError:
        pytest.skip("symlink creation unavailable")
    with pytest.raises(ValueError, match="symlink"):
        writer.save({"checkpoint": 2})
    assert evidence.read_text(encoding="utf-8") == "original"


def test_atomic_checkpoint_checks_link_metadata_without_resolving_target(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output = tmp_path / "report.json"
    writer = benchmark.AtomicReport(output)
    writer.save({"checkpoint": 1})
    output.unlink()
    original_lstat = Path.lstat

    def lstat(path: Path) -> os.stat_result:
        if path == output:
            return os.stat_result((stat.S_IFLNK, 0, 0, 0, 0, 0, 0, 0, 0, 0))
        return original_lstat(path)

    monkeypatch.setattr(Path, "lstat", lstat)
    monkeypatch.setattr(Path, "is_symlink", lambda self: False)
    with pytest.raises(ValueError, match="symlink"):
        writer.save({"checkpoint": 2})
    assert not output.exists()


def test_atomic_checkpoint_rejects_missing_or_unresolvable_output(tmp_path: Path) -> None:
    output = tmp_path / "report.json"
    writer = benchmark.AtomicReport(output)
    writer.save({"checkpoint": 1})
    output.unlink()
    with pytest.raises(ValueError, match="missing or unresolved symlink"):
        writer.save({"checkpoint": 2})
    assert not output.exists()
    assert not list(tmp_path.glob(".*.tmp"))


def isolate_failed_baseline(source: Path, prior: dict[str, Any]) -> None:
    compact = copy.deepcopy(prior["runs"][1])
    compact["arm"] = "compact"
    prior["runs"] = [compact]
    prior["in_progress"]["arm"] = "no_feedback"
    prior["error"]["arm"] = "no_feedback"
    source.write_text(json.dumps(prior), encoding="utf-8")


def test_keep_going_skips_prior_failed_arm_and_only_attempts_remaining_raw(
    study: tuple[Path, dict[str, Any], list[str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, prior, calls = study
    isolate_failed_baseline(source, prior)
    before = source.read_bytes()
    output = source.with_name("isolated.json")
    monkeypatch.setattr(sys, "argv", [*command(output, source), "--keep-going"])
    with pytest.raises(RuntimeError, match="experiment incomplete"):
        benchmark.main()
    result = json.loads(output.read_bytes())
    assert len(calls) == 1
    assert [run["arm"] for run in result["runs"]] == ["compact", "raw"]
    assert result["runs"][0] == prior["runs"][0]
    assert result["status"] == "incomplete" and "summary" not in result
    (marker,) = result["failed_arms"]
    assert marker["arm"] == "no_feedback" and marker["error"] == prior["error"]
    assert marker["provenance"]["source_sha256"] == hashlib.sha256(before).hexdigest()
    assert marker["interrupted_call_usage"]["status"] == "unknown"
    assert marker["interrupted_call_usage"]["prompt_tokens"] is None
    assert result["recovery"]["prior_error"] == prior["error"]
    assert source.read_bytes() == before
    calls.clear()
    again = source.with_name("isolated-again.json")
    monkeypatch.setattr(sys, "argv", [*command(again, output), "--keep-going"])
    with pytest.raises(RuntimeError, match="experiment incomplete"):
        benchmark.main()
    assert not calls
    assert json.loads(again.read_bytes())["failed_arms"] == result["failed_arms"]


def test_keep_going_records_new_failure_without_fake_result_or_retry(
    study: tuple[Path, dict[str, Any], list[str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, prior, calls = study
    isolate_failed_baseline(source, prior)

    def fail(self: benchmark.OllamaModel, prompt: str, **kwargs: object) -> benchmark.Generation:
        calls.append(prompt)
        raise TimeoutError("timed out again")

    monkeypatch.setattr(benchmark.OllamaModel, "generate", fail)
    output = source.with_name("failed-isolation.json")
    monkeypatch.setattr(sys, "argv", [*command(output, source), "--keep-going"])
    with pytest.raises(RuntimeError, match="experiment incomplete"):
        benchmark.main()
    result = json.loads(output.read_bytes())
    assert len(calls) == 1 and result["runs"] == prior["runs"]
    assert {marker["arm"] for marker in result["failed_arms"]} == {"raw", "no_feedback"}
    assert "summary" not in result and "in_progress" not in result and "error" not in result
    assert result["failed_arms"][1]["error"]["message"] == "timed out again"
    calls.clear()
    again = source.with_name("failed-isolation-again.json")
    monkeypatch.setattr(sys, "argv", [*command(again, output), "--keep-going"])
    with pytest.raises(RuntimeError, match="experiment incomplete"):
        benchmark.main()
    assert not calls


def test_keep_going_continues_later_arms_after_new_failure(
    study: tuple[Path, dict[str, Any], list[str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, _, calls = study
    generate = benchmark.OllamaModel.generate
    first = True

    def fail_first(self: benchmark.OllamaModel, prompt: str, **kwargs: Any) -> benchmark.Generation:
        nonlocal first
        if first:
            first = False
            calls.append(prompt)
            raise TimeoutError("first arm timed out")
        return generate(self, prompt, **kwargs)

    monkeypatch.setattr(benchmark.OllamaModel, "generate", fail_first)
    output = source.with_name("fresh-isolation.json")
    monkeypatch.setattr(sys, "argv", [*command(output), "--keep-going"])
    with pytest.raises(RuntimeError, match="experiment incomplete"):
        benchmark.main()
    result = json.loads(output.read_bytes())
    assert len(calls) == 3
    assert [run["arm"] for run in result["runs"]] == ["raw", "compact"]
    assert [marker["arm"] for marker in result["failed_arms"]] == ["no_feedback"]
    assert result["status"] == "incomplete" and "summary" not in result


@pytest.mark.parametrize("damage", ["duplicate", "overlap", "trial", "unknown_task", "accounting"])
def test_failed_arm_markers_are_validated_against_plan_and_accounting(
    study: tuple[Path, dict[str, Any], list[str]],
    damage: str,
) -> None:
    source, prior, _ = study
    broken = copy.deepcopy(prior)
    marker = benchmark._failed_arm(
        broken.pop("error"),
        broken.pop("in_progress"),
        {"origin": "current_invocation"},
    )
    broken["failed_arms"] = [marker]
    if damage == "duplicate":
        broken["failed_arms"].append(copy.deepcopy(marker))
    elif damage == "overlap":
        marker["arm"] = marker["error"]["arm"] = broken["runs"][0]["arm"]
    elif damage == "trial":
        marker["trial"] = marker["error"]["trial"] = 99
    elif damage == "unknown_task":
        marker["task"] = marker["error"]["task"] = "unknown"
    else:
        marker["attempts"] = copy.deepcopy(broken["runs"][0]["attempts"])
        marker["attempts"][0]["completion_tokens"] = 99999
    source.write_text(json.dumps(broken), encoding="utf-8")
    with pytest.raises(ValueError):
        benchmark.resume_report(source, prior, keep_going=True)


def test_keep_going_preserves_spent_partial_instead_of_redoing_it(
    study: tuple[Path, dict[str, Any], list[str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, prior, calls = study
    prior["in_progress"]["attempts"] = copy.deepcopy(prior["runs"][0]["attempts"])
    prior["error"]["last_model_response"] = {"prompt_eval_count": 100, "eval_count": 5}
    source.write_text(json.dumps(prior), encoding="utf-8")
    output = source.with_name("spent-partial.json")
    monkeypatch.setattr(sys, "argv", [*command(output, source), "--keep-going"])
    with pytest.raises(RuntimeError, match="experiment incomplete"):
        benchmark.main()
    result = json.loads(output.read_bytes())
    assert not calls
    assert result["failed_arms"][0]["attempts"] == prior["in_progress"]["attempts"]
    assert result["failed_arms"][0]["error"] == prior["error"]
    assert result["runs"] == prior["runs"] and "summary" not in result
