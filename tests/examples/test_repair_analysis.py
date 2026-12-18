# Copyright (c) Microsoft. All rights reserved.

from __future__ import annotations

import pytest

from examples.swe_smith.analyze_repair_results import analyze
from examples.swe_smith.benchmark_symbolic_repair import ARMS, RepairRun


def _runs(seeds: tuple[int, ...] = (1,)) -> list[RepairRun]:
    return [
        {
            "task": task,
            "language": "cpp",
            "arm": arm,
            "seed": seed,
            "attempts": [],
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "public_passed": arm == "compact",
            "heldout": {"phase": "test", "returncode": 0},
            "solved": arm == "compact",
            "elapsed_seconds": 0,
            "stop_reason": "token_budget",
            "token_budget": 1,
        }
        for task in ("a", "b")
        for seed in seeds
        for arm in ARMS
    ]


def test_cluster_bootstrap_averages_seeds_within_tasks() -> None:
    single = analyze(_runs(), tasks=["a", "b"], seeds=[1], resamples=100)
    repeated = analyze(_runs((1, 2, 3)), tasks=["a", "b"], seeds=[1, 2, 3], resamples=100)
    assert single["task_cluster_bootstrap"] == repeated["task_cluster_bootstrap"]
    assert single["task_cluster_bootstrap"] == {
        "raw_minus_no_feedback": {"mean_task_success_difference": 0, "percentile_95_interval": [0, 0]},
        "compact_minus_no_feedback": {"mean_task_success_difference": 1, "percentile_95_interval": [1, 1]},
        "compact_minus_raw": {"mean_task_success_difference": 1, "percentile_95_interval": [1, 1]},
    }


def test_incomplete_design_reports_attrition_without_comparison() -> None:
    result = analyze(_runs()[:-1], tasks=["a", "b"], seeds=[1], resamples=100)
    assert not result["complete"]
    assert result["missing"] == [{"task": "b", "seed": 1, "arm": "compact"}]
    assert result["task_cluster_bootstrap"] == {}
    assert result["arms"]["compact"]["expected"] == 2
    assert result["arms"]["compact"]["completed"] == 1
    assert result["arms"]["compact"]["planned_success_bounds"] == [0.5, 1]
    assert result["arms"]["raw"]["planned_success_bounds"] == [0, 0]


def test_duplicate_or_unplanned_results_are_rejected() -> None:
    runs = _runs()
    with pytest.raises(ValueError, match="duplicate"):
        analyze([*runs, runs[0]], tasks=["a", "b"], seeds=[1])
    with pytest.raises(ValueError, match="unexpected"):
        analyze(runs, tasks=["a"], seeds=[1])


def test_claimed_success_requires_public_and_heldout_success() -> None:
    runs = _runs()
    runs[0]["solved"] = True
    with pytest.raises(ValueError, match="verdict"):
        analyze(runs, tasks=["a", "b"], seeds=[1])


def test_token_accounting_is_verified_before_reporting() -> None:
    runs = _runs()
    runs[0]["prompt_tokens"] = 10
    with pytest.raises(ValueError, match="accounting"):
        analyze(runs, tasks=["a", "b"], seeds=[1])


def test_boolean_exit_status_cannot_masquerade_as_a_pass() -> None:
    runs = _runs()
    runs[0]["heldout"]["returncode"] = False
    with pytest.raises(ValueError, match="integer exit"):
        analyze(runs, tasks=["a", "b"], seeds=[1])


def test_intervals_are_reproducible_for_mixed_task_effects() -> None:
    runs = _runs()
    runs[-1]["solved"] = runs[-1]["public_passed"] = False
    first = analyze(runs, tasks=["a", "b"], seeds=[1], resamples=100)
    second = analyze(runs, tasks=["a", "b"], seeds=[1], resamples=100)
    assert first == second
    assert first["task_cluster_bootstrap"]["compact_minus_raw"] == {
        "mean_task_success_difference": 0.5,
        "percentile_95_interval": [0, 1],
    }
