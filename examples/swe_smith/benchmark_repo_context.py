#!/usr/bin/env python3
# Copyright (c) Microsoft. All rights reserved.

"""Retrieval/parsing experiments; --incremental measures syntax-index reuse.

Neither experiment measures model quality or token savings.
"""

from __future__ import annotations

import json
import platform
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from . import repo_context
from .repo_context import ContextIndex, select_context


def incremental_experiment() -> None:
    """Compare identical retrievals with and without a reusable syntax index."""
    sources = {
        "entry.py": "from middle import normalize\n\ndef repair():\n    return normalize()\n",
        "middle.py": "from leaf import clean\n\ndef normalize():\n    return clean()\n",
        "leaf.py": "from middle import normalize\n\ndef clean():\n    return 'clean'\n",
        **{
            f"unrelated_{index}.py": "\n".join(
                f"def operation_{index}_{function}(value):\n    return value + {function}\n" for function in range(32)
            )
            for index in range(128)
        },
    }
    results = []
    selections = []
    with TemporaryDirectory(prefix="repo-context-index-") as directory:
        root = Path(directory)
        subprocess.run(["git", "init", "-q", str(root)], check=True)
        for name, content in sources.items():
            (root / name).write_text(content, encoding="utf-8")
        subprocess.run(["git", "-C", str(root), "add", "."], check=True)
        for indexed in (False, True):
            (root / "leaf.py").write_text(sources["leaf.py"], encoding="utf-8")
            index = ContextIndex(root) if indexed else None
            stages = []
            arm_selections = []
            for stage, repetitions in (("cold", 1), ("unchanged", 5), ("one_file_edited", 1)):
                if stage == "one_file_edited":
                    (root / "leaf.py").write_text(sources["leaf.py"].replace("'clean'", "'fixed'"), encoding="utf-8")
                started = time.perf_counter()
                with patch.object(repo_context.ast, "parse", wraps=repo_context.ast.parse) as parse:
                    for _ in range(repetitions):
                        selected = select_context(root, "repair", hops=2, max_files=4, index=index)
                        if [module.path for module, _ in selected] != ["entry.py", "middle.py", "leaf.py"]:
                            raise AssertionError(f"incorrect retrieval in {stage}")
                        arm_selections.append(selected)
                stages.append(
                    {
                        "stage": stage,
                        "queries": repetitions,
                        "parsed_files": parse.call_count,
                        "elapsed_seconds": time.perf_counter() - started,
                    }
                )
            results.append({"indexed": indexed, "stages": stages})
            selections.append(arm_selections)
    if selections[0] != selections[1]:
        raise AssertionError("indexed retrieval differs from uncached retrieval")
    expected_parses = [[len(sources), 5 * len(sources), len(sources)], [len(sources), 0, 1]]
    for arm, expected in zip(results, expected_parses, strict=True):
        if [stage["parsed_files"] for stage in arm["stages"]] != expected:
            raise AssertionError(f"incorrect parse invalidation: {arm}")
    print(
        json.dumps(
            {
                "platform": platform.platform(),
                "python": platform.python_version(),
                "fixture_source_files": len(sources),
                "fixture_source_characters": sum(map(len, sources.values())),
                "retrievals_identical": True,
                "results": results,
                "limitations": (
                    "Synthetic parsing/retrieval only; file bytes and Git tracking are checked on every query. "
                    "Wall-clock timings are descriptive, not a statistical speedup claim. "
                    "No model calls, prompt-token savings, or coding-quality claim."
                ),
            },
            indent=2,
        )
    )


def main() -> None:
    sources = {
        "entry.py": "from middle import normalize\n\ndef repair():\n    return normalize()\n",
        "middle.py": "from leaf import clean\n\ndef normalize():\n    return clean()\n",
        "leaf.py": "from middle import normalize\n\ndef clean():\n    return 'clean'\n",
        **{
            f"unrelated_{index}.py": f"def operation_{index}(value):\n    return value + {index}\n"
            for index in range(64)
        },
    }
    relevant = {"entry.py", "middle.py", "leaf.py"}
    all_characters = sum(map(len, sources.values()))
    results = []
    with TemporaryDirectory(prefix="repo-context-") as directory:
        # A non-ASCII root exercises Git subprocess decoding on Windows.
        root = Path(directory) / "caf\u00e9"
        root.mkdir()
        subprocess.run(["git", "init", "-q", str(root)], check=True)
        for name, content in sources.items():
            (root / name).write_text(content, encoding="utf-8")
        subprocess.run(["git", "-C", str(root), "add", "."], check=True)
        for hops in range(3):
            selected = select_context(root, "repair", hops=hops, max_files=4)
            paths = [module.path for module, _ in selected]
            expected = ["entry.py", "middle.py", "leaf.py"][: hops + 1]
            if paths != expected:
                raise AssertionError(f"hops={hops}: expected {expected}, got {paths}")
            results.append(
                {
                    "hops": hops,
                    "paths": paths,
                    "relevant_files_retrieved": len(set(paths) & relevant),
                    "source_characters": sum(len(sources[path]) for path in paths),
                }
            )
    print(
        json.dumps(
            {
                "platform": platform.platform(),
                "python": platform.python_version(),
                "fixture_source_files": len(sources),
                "fixture_source_characters": all_characters,
                "expected_relevant_files": len(relevant),
                "max_files": 4,
                "results": results,
                "limitations": "Synthetic retrieval only; characters are not tokens. No model calls or quality claims.",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["--incremental"]:
        incremental_experiment()
    elif len(sys.argv) == 1:
        main()
    else:
        raise SystemExit("usage: python -m examples.swe_smith.benchmark_repo_context [--incremental]")
