# Copyright (c) Microsoft. All rights reserved.

from __future__ import annotations

import subprocess
import sys

import pytest

from examples.swe_smith.repair_diagnostics import compact_diagnostics

GCC = """Building project with a very chatty build system...
main.cpp: In function 'int main()':
main.cpp:4:10: error: 'vector' is not a member of 'std'
    4 |     std::vector<int> values;
      |          ^~~~~~
main.cpp:1:1: note: 'std::vector' is defined in header '<vector>'; did you forget to '#include <vector>'?
  +++ |+#include <vector>
main.cpp:5:12: error: expected primary-expression before 'int'
    5 |     missing<int>();
      |             ^~~
"""
RUST = """Compiling demo v0.1.0
error[E0308]: mismatched types
 --> src/main.rs:3:5
  |
3 |     value
  |     ^^^^^ expected `String`, found `&str`
  |
help: try using a conversion method
  |
3 |     value.to_string()
  |          ++++++++++++

error: aborting due to 1 previous error
"""
JAVAC = """Starting Java compiler
Main.java:7: error: cannot find symbol
return Arrays.copyOf(values, values.length);
       ^
  symbol:   variable Arrays
  location: class Main
Main.java:11: error: incompatible types: possible lossy conversion from long to int
return total;
       ^
2 errors
"""


@pytest.mark.parametrize(
    ("raw", "evidence"),
    [
        (GCC, ["main.cpp:4:10: error:", "main.cpp:5:12: error:", "#include <vector>", "^~~~~~"]),
        (RUST, ["error[E0308]", "--> src/main.rs:3:5", "value.to_string()", "expected `String`"]),
        (JAVAC, ["Main.java:7: error:", "Main.java:11: error:", "return Arrays.copyOf", "variable Arrays", "       ^"]),
    ],
)
def test_compiler_evidence(raw: str, evidence: list[str]) -> None:
    compact = compact_diagnostics(raw)
    assert len(compact) <= 2000
    assert compact == compact_diagnostics(raw)
    assert raw.splitlines()[0] not in compact
    for text in evidence:
        assert text in compact
    assert all(line in raw.splitlines() for line in compact.splitlines() if line != "[... truncated ...]")


def test_distinct_errors_take_priority_over_duplicates_and_context() -> None:
    duplicate = "main.cpp:4:10: error: missing declaration\n    4 | missing();\n      | ^~~~~~~\n"
    raw = duplicate * 100 + "main.cpp:8:2: error: invalid conversion\n    8 | convert();\n"
    compact = compact_diagnostics(raw, limit=180)
    assert len(compact) <= 180
    assert compact.count("error: missing declaration") == 1
    assert "main.cpp:8:2: error: invalid conversion" in compact
    assert compact.index("missing declaration") < compact.index("invalid conversion")
    assert "[... truncated ...]" in compact


def test_rust_location_before_error() -> None:
    raw = "wrapper banner\n --> src/lib.rs:8:3\n  |\n8 | broken()\nerror[E0425]: cannot find function `broken`\n"
    compact = compact_diagnostics(raw)
    assert "--> src/lib.rs:8:3" in compact
    assert "8 | broken()" in compact
    assert compact.index("-->") < compact.index("error[E0425]")


def test_huge_primary_and_context_do_not_hide_later_distinct_error() -> None:
    raw = (
        "main.c:1:1: error: invalid type " + "x" * 10000 + "\n"
        "    1 | " + "x" * 10000 + "\n"
        "main.c:2:3: error: undeclared identifier\n"
    )
    compact = compact_diagnostics(raw, limit=200)
    assert len(compact) <= 200
    assert "main.c:1:1: error: invalid type" in compact
    assert "main.c:2:3: error: undeclared identifier" in compact


@pytest.mark.parametrize("limit", [0, 1, 5, 19, 20, 21, 64, 2000])
def test_huge_line_and_exact_bound(limit: int) -> None:
    raw = "main.cpp:1:1: error: " + "x" * 10000
    compact = compact_diagnostics(raw, limit=limit)
    assert len(compact) <= limit
    assert compact == compact_diagnostics(raw, limit=limit)
    if limit >= 64:
        assert "main.cpp:1:1: error:" in compact
        assert len(compact) == limit
        assert compact.endswith("[... truncated ...]")


@pytest.mark.parametrize("raw", ["", "compiler failed without diagnostics", "error: aborting due to 1 previous error"])
def test_unrecognized_output_is_not_interpreted_as_success(raw: str) -> None:
    assert compact_diagnostics(raw) == raw
    assert len(compact_diagnostics(raw * 100, limit=32)) <= 32


def test_exact_fit_and_negative_limit() -> None:
    raw = "main.c:1:2: error: missing semicolon\n"
    assert compact_diagnostics(raw, limit=len(raw)) == raw
    with pytest.raises(ValueError, match="non-negative"):
        compact_diagnostics(raw, limit=-1)


def test_stdin_cli_respects_limit_without_appending_newline() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "examples.swe_smith.repair_diagnostics", "--limit", "180"],
        input=GCC,
        capture_output=True,
        text=True,
        check=True,
    )
    assert not result.stderr
    assert result.stdout == compact_diagnostics(GCC, limit=180)
    assert len(result.stdout) <= 180
