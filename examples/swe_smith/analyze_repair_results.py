# Copyright (c) Microsoft. All rights reserved.

"""Task-clustered uncertainty and attrition accounting for repair experiments."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import TypedDict

from .benchmark_symbolic_repair import ARMS, Arm, RepairRun
from .repair_tasks import TASKS


class Comparison(TypedDict):
    mean_task_success_difference: float
    percentile_95_interval: list[float]


class ArmAnalysis(TypedDict):
    completed: int
    expected: int
    observed_solved: int
    known_tokens: int
    planned_success_bounds: list[float]


class Analysis(TypedDict):
    complete: bool
    unique_tasks: int
    seeds_per_task: int
    missing: list[dict[str, str | int]]
    arms: dict[Arm, ArmAnalysis]
    task_cluster_bootstrap: dict[str, Comparison]
    bootstrap_resamples: int
    bootstrap_seed: int
    limitations: str


def _integer(value: object, name: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


def analyze(
    runs: Sequence[RepairRun],
    *,
    tasks: Sequence[str],
    seeds: Sequence[int],
    resamples: int = 2000,
    bootstrap_seed: int = 1729,
) -> Analysis:
    if not tasks or len(set(tasks)) != len(tasks) or not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("expected tasks and seeds must be nonempty and unique")
    if resamples < 100:
        raise ValueError("use at least 100 bootstrap resamples")
    expected = {(task, seed, arm) for task in tasks for seed in seeds for arm in ARMS}
    observed: dict[tuple[str, int, Arm], RepairRun] = {}
    for run in runs:
        key = (run["task"], run["seed"], run["arm"])
        if key not in expected or key in observed:
            raise ValueError(f"unexpected or duplicate task/seed/arm: {key}")
        if type(run["solved"]) is not bool or type(run["public_passed"]) is not bool:
            raise ValueError("success flags must be booleans")
        heldout = run["heldout"]
        if heldout.get("phase") not in {"compile", "test"} or type(heldout.get("returncode")) is not int:
            raise ValueError("held-out verdict must have a valid phase and integer exit code")
        if run["solved"] != (
            run["public_passed"] and heldout.get("phase") == "test" and heldout.get("returncode") == 0
        ):
            raise ValueError("success must agree with public and held-out verdicts")
        for field in ("prompt_tokens", "completion_tokens"):
            total = _integer(run[field], field)
            if total != sum(_integer(attempt[field], field) for attempt in run["attempts"]):
                raise ValueError(f"{field} does not match attempt accounting")
        budget = run["token_budget"]
        if budget is not None and run["prompt_tokens"] + run["completion_tokens"] > _integer(budget, "budget"):
            raise ValueError("run exceeded its total-token budget")
        observed[key] = run
    missing = sorted(expected - observed.keys())
    counts: dict[Arm, ArmAnalysis] = {
        arm: {
            "completed": sum(key[2] == arm for key in observed),
            "expected": len(tasks) * len(seeds),
            "observed_solved": sum(run["solved"] for key, run in observed.items() if key[2] == arm),
            "known_tokens": sum(
                run["prompt_tokens"] + run["completion_tokens"] for key, run in observed.items() if key[2] == arm
            ),
            "planned_success_bounds": [],
        }
        for arm in ARMS
    }
    for arm_counts in counts.values():
        solved, total = arm_counts["observed_solved"], arm_counts["expected"]
        missing_count = total - arm_counts["completed"]
        arm_counts["planned_success_bounds"] = [solved / total, (solved + missing_count) / total]
    complete = not missing
    comparisons: dict[str, Comparison] = {}
    if complete and len(tasks) >= 2:
        contrasts: tuple[tuple[Arm, Arm], ...] = (
            ("no_feedback", "raw"),
            ("no_feedback", "compact"),
            ("raw", "compact"),
        )
        for baseline, candidate in contrasts:
            effects: list[float] = []
            for task in tasks:
                differences = [
                    int(observed[(task, seed, candidate)]["solved"]) - int(observed[(task, seed, baseline)]["solved"])
                    for seed in seeds
                ]
                effects.append(sum(differences) / len(differences))
            rng = random.Random(bootstrap_seed)
            samples = sorted(sum(rng.choice(effects) for _ in tasks) / len(tasks) for _ in range(resamples))
            comparisons[f"{candidate}_minus_{baseline}"] = {
                "mean_task_success_difference": sum(effects) / len(effects),
                "percentile_95_interval": [
                    samples[int((resamples - 1) * 0.025)],
                    samples[int((resamples - 1) * 0.975)],
                ],
            }
    return {
        "complete": complete,
        "unique_tasks": len(tasks),
        "seeds_per_task": len(seeds),
        "missing": [{"task": task, "seed": seed, "arm": arm} for task, seed, arm in missing],
        "arms": counts,
        "task_cluster_bootstrap": comparisons,
        "bootstrap_resamples": resamples,
        "bootstrap_seed": bootstrap_seed,
        "limitations": "Descriptive synthetic-task evidence, not proof of generalization or statistical significance. "
        "Seeds are averaged within tasks, not counted as independent samples. Percentile intervals are exploratory "
        "and unstable for small task sets. Incomplete studies receive no comparative interval. Known tokens exclude "
        "unreturned usage; no billed-cost or efficiency claim is computed. Planned success bounds assign all "
        "missing arms failure versus success; they are not confidence intervals.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--resamples", type=int, default=2000)
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    manifest = hashlib.sha256(json.dumps([asdict(task) for task in TASKS], sort_keys=True).encode()).hexdigest()
    if report.get("schema_version") != 2 or report.get("task_manifest_sha256") != manifest:
        raise ValueError("report schema/task manifest differs from the current evaluator")
    if report.get("arms") != list(ARMS):
        raise ValueError("analysis requires the declared three-arm design")
    trials = _integer(report["budget"]["trials"], "trials")
    result = analyze(
        report["runs"],
        tasks=[task.name for task in TASKS],
        seeds=list(range(1729, 1729 + trials)),
        resamples=args.resamples,
    )
    print(
        json.dumps(
            {
                **result,
                "reported_error": report.get("error"),
                "failed_arms": report.get("failed_arms", []),
                "recovery_provenance": report.get("recovery"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
