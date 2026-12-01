#!/usr/bin/env python3
# Copyright (c) Microsoft. All rights reserved.

"""Deterministic retrieval experiment; does not measure model quality or tokens."""

from __future__ import annotations

import json
import platform
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from .repo_context import select_context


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
    main()
