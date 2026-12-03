# Copyright (c) Microsoft. All rights reserved.

from __future__ import annotations

import os
from dataclasses import replace

import pytest

from examples.swe_smith.benchmark_symbolic_repair import DockerChecker
from examples.swe_smith.repair_tasks import TASKS, RepairTask

ORACLE_TASKS = tuple(
    task
    for task in TASKS
    if task.name
    in {"cpp-clamp", "cpp-distinct", "rust-owned", "java-wide-sum", "java-sorted-copy", "java-wide-product"}
)
TASK_BY_NAME = {task.name: task for task in ORACLE_TASKS}
REFERENCE_SOURCES = {
    "cpp-clamp": "#include <algorithm>\n" + TASK_BY_NAME["cpp-clamp"].broken_source,
    "cpp-distinct": "#include <set>\n" + TASK_BY_NAME["cpp-distinct"].broken_source,
    "rust-owned": TASK_BY_NAME["rust-owned"].broken_source.replace(
        "let mut result = value;", "let mut result = value.to_owned();"
    ),
    "java-wide-sum": TASK_BY_NAME["java-wide-sum"].broken_source.replace("int total = 0;", "long total = 0;"),
    "java-sorted-copy": "import java.util.Arrays;\n" + TASK_BY_NAME["java-sorted-copy"].broken_source,
    "java-wide-product": TASK_BY_NAME["java-wide-product"].broken_source.replace("(double) a", "(long) a"),
}
FAULTY_SOURCES = (
    pytest.param(
        "cpp-clamp",
        REFERENCE_SOURCES["cpp-clamp"].replace(
            "return std::max", "if (value == lower && lower < upper) return lower + 1;\n    return std::max"
        ),
        id="clamp-exclusive-lower-bound",
    ),
    pytest.param(
        "cpp-distinct",
        REFERENCE_SOURCES["cpp-distinct"].replace(
            "values.end()", "values.begin() + (values.size() < 4 ? values.size() : 4)"
        ),
        id="distinct-truncated-prefix",
    ),
    pytest.param(
        "cpp-distinct",
        "#include <algorithm>\n"
        + REFERENCE_SOURCES["cpp-distinct"].replace(
            "std::set<int> seen",
            "auto& input = const_cast<std::vector<int>&>(values);\n"
            "    std::sort(input.begin(), input.end());\n"
            "    std::set<int> seen",
        ),
        id="distinct-mutates-input",
    ),
    pytest.param(
        "rust-owned",
        r"""fn append_suffix(value: &str) -> String {
            let prefix = value.split('\0').next().unwrap_or("");
            format!("{}!", prefix)
        }""",
        id="suffix-truncates-embedded-nul",
    ),
    pytest.param(
        "java-wide-sum",
        REFERENCE_SOURCES["java-wide-sum"].replace("(long) i * i", "i * i"),
        id="sum-widens-after-overflow",
    ),
    pytest.param(
        "java-sorted-copy",
        REFERENCE_SOURCES["java-sorted-copy"].replace(
            "int[] result = values.clone();",
            "if (values.length == 0) return values;\n        int[] result = values.clone();",
        ),
        id="sort-aliases-empty-input",
    ),
    pytest.param(
        "java-wide-product",
        REFERENCE_SOURCES["java-wide-product"].replace("(long) a * b", "(long) (a * b)"),
        id="product-widens-after-overflow",
    ),
)
docker_integration = pytest.mark.skipif(
    not os.environ.get("AGL_SYMBOLIC_IMAGE"), reason="set AGL_SYMBOLIC_IMAGE for Docker integration"
)


@pytest.mark.parametrize("task", ORACLE_TASKS, ids=lambda task: task.name)
def test_oracle_support_is_only_appended_to_heldout_programs(task: RepairTask) -> None:
    source = REFERENCE_SOURCES[task.name]
    public = task.program(source)
    heldout = task.program(source, heldout=True)
    assert task.heldout_support not in public
    assert task.heldout_support in heldout
    assert task.heldout_checks[-1] not in public
    assert task.heldout_checks[-1] in heldout


@docker_integration
@pytest.mark.parametrize("task", ORACLE_TASKS, ids=lambda task: task.name)
def test_bounded_oracles_accept_reference_repairs(task: RepairTask) -> None:
    checker = DockerChecker(os.environ["AGL_SYMBOLIC_IMAGE"])
    result = checker.check(task, REFERENCE_SOURCES[task.name], heldout=True)
    assert result.passed, result


@docker_integration
@pytest.mark.parametrize("name,source", FAULTY_SOURCES)
def test_added_oracles_reject_wrong_repairs_that_pass_public_checks(name: str, source: str) -> None:
    checker = DockerChecker(os.environ["AGL_SYMBOLIC_IMAGE"])
    task = TASK_BY_NAME[name]
    public = checker.check(task, source)
    assert public.passed, public
    # Isolate the new oracle so an older example assertion cannot mask a broken oracle.
    oracle_only = replace(task, heldout_checks=(task.heldout_checks[-1],))
    result = checker.check(oracle_only, source, heldout=True)
    assert result.phase == "test" and result.returncode not in {0, 124}, result
