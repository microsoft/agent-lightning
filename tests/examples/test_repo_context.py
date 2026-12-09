# Copyright (c) Microsoft. All rights reserved.

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from examples.swe_smith import repo_context


def _repository(root: Path, files: dict[str, str]) -> Path:
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    for name, content in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    subprocess.run(["git", "-C", str(root), "add", "."], check=True)
    return root


def test_context_expands_dependencies_and_callers_without_reading_tests(tmp_path: Path) -> None:
    root = _repository(
        tmp_path,
        {
            "src/pkg/__init__.py": "",
            "src/pkg/core.py": "from .helper import normalize\nclass Parser:\n    def parse(self): pass\n",
            "src/pkg/helper.py": "from .core import Parser\ndef normalize(): pass\n",
            "src/pkg/client.py": "from pkg.core import Parser\ndef execute(): pass\n",
            "src/pkg/unrelated.py": "def unrelated(): pass\n",
            "tests/test_core.py": "invalid syntax deliberately excluded",
            "src/pkg/helper_test.py": "invalid syntax deliberately excluded",
            ".hidden/private.py": "invalid syntax deliberately excluded",
        },
    )
    (root / "untracked.py").write_text("invalid syntax deliberately excluded", encoding="utf-8")

    selected = repo_context.select_context(root, "Fix Parser.parse", hops=2)
    by_path = {module.path: (module, reason) for module, reason in selected}

    assert selected[0][0].path == "src/pkg/core.py"
    assert set(by_path) == {"src/pkg/core.py", "src/pkg/helper.py", "src/pkg/client.py", "src/pkg/__init__.py"}
    assert by_path["src/pkg/helper.py"][1] == "dependency of src/pkg/core.py"
    assert by_path["src/pkg/client.py"][1] == "dependent of src/pkg/core.py"
    assert [(s.name, s.line) for s in selected[0][0].symbols] == [("Parser", 2), ("Parser.parse", 3)]
    assert len(repo_context.select_context(root, "Parser", hops=0)) == 1
    assert len(repo_context.select_context(root, "Parser", hops=10, max_files=2)) == 2


def test_relative_package_imports_and_cli_output(tmp_path: Path) -> None:
    root = _repository(
        tmp_path,
        {
            "pkg/__init__.py": "from . import core\n",
            "pkg/core.py": "async def repair(): pass\n",
            "pkg/sub/__init__.py": "",
            "pkg/sub/client.py": "from .. import core\n",
        },
    )
    result = subprocess.run(
        [sys.executable, str(Path(repo_context.__file__)), "--root", str(root), "--query", "repair", "--hops", "2"],
        check=True,
        capture_output=True,
        text=True,
    )
    records = json.loads(result.stdout)
    assert records[0]["path"] == "pkg/core.py"
    assert {record["path"] for record in records} == {"pkg/core.py", "pkg/__init__.py", "pkg/sub/client.py"}
    assert records[0]["symbols"] == [{"name": "repair", "line": 1, "kind": "function"}]


def test_no_matches_and_invalid_sources_fail_explicitly(tmp_path: Path) -> None:
    root = _repository(tmp_path, {"core.py": "def repair(): pass\n"})
    with pytest.raises(ValueError, match="no tracked Python"):
        repo_context.select_context(root, "nonexistent_symbol")
    with pytest.raises(ValueError, match="nonnegative"):
        repo_context.select_context(root, "repair", hops=-1)
    with pytest.raises(ValueError, match="positive"):
        repo_context.select_context(root, "repair", max_files=0)
    with pytest.raises(ValueError, match="empty"):
        repo_context.select_context(root, " ")
    (root / "core.py").write_text("def broken(", encoding="utf-8")
    with pytest.raises(SyntaxError):
        repo_context.select_context(root, "repair")


def test_ambiguous_source_layout_is_not_silently_overwritten(tmp_path: Path) -> None:
    root = _repository(tmp_path, {"pkg.py": "def repair(): pass\n", "src/pkg.py": "def other(): pass\n"})
    with pytest.raises(ValueError, match="ambiguous module"):
        repo_context.select_context(root, "repair")


def test_symlinks_are_excluded_and_top_level_src_module_is_resolved(tmp_path: Path) -> None:
    root = _repository(
        tmp_path,
        {"src.py": "def repair(): pass\n", "client.py": "import src\n"},
    )
    link = root / "linked.py"
    try:
        link.symlink_to(root / "src.py")
    except OSError:
        pytest.skip("symlink creation is not permitted")
    if not link.is_symlink():
        pytest.skip("filesystem does not retain symbolic links")
    subprocess.run(["git", "-C", str(root), "add", "linked.py"], check=True)
    selected = repo_context.select_context(root, "repair", hops=1)
    assert [module.path for module, _ in selected] == ["src.py", "client.py"]


def test_unicode_repository_root_and_paths_are_decoded_as_utf8(tmp_path: Path) -> None:
    root = _repository(
        tmp_path / "caf\u00e9",
        {"m\u00f3dulo/core.py": "def repair(): pass\n"},
    )
    selected = repo_context.select_context(root, "repair")
    assert selected[0][0].path == "m\u00f3dulo/core.py"


def test_recursive_expansion_respects_each_hop_and_terminates_cycles(tmp_path: Path) -> None:
    root = _repository(
        tmp_path,
        {
            "entry.py": "from middle import normalize\ndef repair(): pass\n",
            "middle.py": "from leaf import clean\ndef normalize(): pass\n",
            "leaf.py": "from middle import normalize\ndef clean(): pass\n",
            "unrelated.py": "def untouched(): pass\n",
        },
    )
    assert [m.path for m, _ in repo_context.select_context(root, "repair", hops=0)] == ["entry.py"]
    assert [m.path for m, _ in repo_context.select_context(root, "repair", hops=1)] == ["entry.py", "middle.py"]
    assert [m.path for m, _ in repo_context.select_context(root, "repair", hops=2)] == [
        "entry.py",
        "middle.py",
        "leaf.py",
    ]
    assert len(repo_context.select_context(root, "repair", hops=100)) == 3


def test_index_reuses_unchanged_syntax_but_invalidates_same_size_same_mtime_edits(tmp_path: Path) -> None:
    root = _repository(
        tmp_path, {"entry.py": "import helper\ndef repair(): pass\n", "helper.py": "def helper(): pass\n"}
    )
    index = repo_context.ContextIndex(root)
    with patch.object(repo_context.ast, "parse", wraps=repo_context.ast.parse) as parse:
        original = repo_context.select_context(root, "repair", index=index)
        assert parse.call_count == 2
        assert repo_context.select_context(root, "repair", index=index) == original
        assert parse.call_count == 2
        source = root / "entry.py"
        timestamp = source.stat()
        source.write_text("import helper\ndef adjust(): pass\n", encoding="utf-8")
        os.utime(source, ns=(timestamp.st_atime_ns, timestamp.st_mtime_ns))
        updated = repo_context.select_context(root, "adjust", index=index)
        assert parse.call_count == 3
    assert updated == repo_context.select_context(root, "adjust")
    assert updated[0][0].symbols[0].name == "adjust"
    with pytest.raises(ValueError, match="no tracked Python"):
        repo_context.select_context(root, "repair", index=index)


def test_index_refreshes_edges_when_targets_are_added_untracked_or_changed(tmp_path: Path) -> None:
    root = _repository(tmp_path, {"entry.py": "import helper\ndef repair(): pass\n"})
    index = repo_context.ContextIndex(root)
    assert len(repo_context.select_context(root, "repair", index=index)) == 1
    helper = root / "helper.py"
    helper.write_text("def helper(): pass\n", encoding="utf-8")
    assert len(repo_context.select_context(root, "repair", index=index)) == 1
    subprocess.run(["git", "-C", str(root), "add", "helper.py"], check=True)
    assert [m.path for m, _ in repo_context.select_context(root, "repair", index=index)] == ["entry.py", "helper.py"]
    (root / "entry.py").write_text("def repair(): pass\n", encoding="utf-8")
    assert len(repo_context.select_context(root, "repair", index=index)) == 1
    (root / "entry.py").write_text("import helper\ndef repair(): pass\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(root), "rm", "--cached", "-q", "helper.py"], check=True)
    assert len(repo_context.select_context(root, "repair", index=index)) == 1
    subprocess.run(["git", "-C", str(root), "add", "helper.py"], check=True)
    assert repo_context.select_context(root, "repair", index=index) == repo_context.select_context(root, "repair")


def test_index_does_not_hide_source_errors_or_cross_repository_roots(tmp_path: Path) -> None:
    root = _repository(tmp_path / "first", {"entry.py": "def repair(): pass\n"})
    other = _repository(tmp_path / "second", {"entry.py": "def repair(): pass\n"})
    index = repo_context.ContextIndex(root)
    repo_context.select_context(root, "repair", index=index)
    with pytest.raises(ValueError, match="index must belong"):
        repo_context.select_context(other, "repair", index=index)
    (root / "entry.py").write_text("def broken(", encoding="utf-8")
    with pytest.raises(SyntaxError):
        repo_context.select_context(root, "repair", index=index)
    (root / "entry.py").unlink()
    with pytest.raises(FileNotFoundError):
        repo_context.select_context(root, "repair", index=index)


def test_index_preserves_declared_source_encoding_and_excludes_new_test_files(tmp_path: Path) -> None:
    root = _repository(tmp_path, {"entry.py": "def repair(): pass\n"})
    source = b"# coding: latin-1\nimport helper\ndef repair(): return 'caf\xe9'\n"
    (root / "entry.py").write_bytes(source)
    index = repo_context.ContextIndex(root)
    original = repo_context.select_context(root, "repair", index=index)
    (root / "tests").mkdir()
    (root / "tests" / "test_hidden.py").write_text("def broken(", encoding="utf-8")
    subprocess.run(["git", "-C", str(root), "add", "."], check=True)
    assert repo_context.select_context(root, "repair", index=index) == original
