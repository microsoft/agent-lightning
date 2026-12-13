#!/usr/bin/env python3
# Copyright (c) Microsoft. All rights reserved.

"""Experimental, read-only Python context selection for local coding agents."""

from __future__ import annotations

import argparse
import ast
import io
import json
import re
import subprocess
import tokenize
from collections import deque
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Symbol:
    name: str
    line: int
    kind: str


@dataclass(frozen=True)
class Module:
    path: str
    symbols: tuple[Symbol, ...]
    imports: frozenset[str]


class ContextIndex:
    """Reuse immutable syntax facts for byte-identical tracked sources.

    Keep one index per repository in a long-lived agent. Every query still
    reads tracked source bytes and rebuilds edges against the current file set;
    no mtime-based freshness assumption or model/tool-result caching is used.
    """

    def __init__(self, root: Path) -> None:
        self.root = root.resolve(strict=True)
        self._sources: dict[str, tuple[bytes, Module]] = {}

    def _read(self, path: str) -> Module:
        source = (self.root / path).read_bytes()
        cached = self._sources.get(path)
        if cached is not None and cached[0] == source:
            return cached[1]
        module = _parse_source(path, source)
        self._sources[path] = source, module
        return module

    def _retain(self, paths: set[str]) -> None:
        self._sources = {path: value for path, value in self._sources.items() if path in paths}


def _symbols(body: list[ast.stmt], prefix: str = "") -> list[Symbol]:
    result: list[Symbol] = []
    for node in body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            name = prefix + node.name
            result.append(Symbol(name, node.lineno, "class" if isinstance(node, ast.ClassDef) else "function"))
            if isinstance(node, ast.ClassDef):
                result.extend(_symbols(node.body, name + "."))
    return result


def _module_name(path: str) -> str:
    parts = list(Path(path).with_suffix("").parts)
    if len(parts) > 1 and parts[0] == "src":
        parts.pop(0)
    if parts and parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _import_candidates(name: str, path: str, tree: ast.Module) -> frozenset[str]:
    dependencies: set[str] = set()
    package = name.split(".") if Path(path).stem == "__init__" else name.split(".")[:-1]
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            candidates = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                if node.level > len(package):
                    continue
                base = ".".join(package[: len(package) - node.level + 1])
                if node.module:
                    base += "." + node.module
            else:
                base = node.module or ""
            candidates = [base, *(f"{base}.{alias.name}" for alias in node.names)]
        else:
            continue
        for candidate in candidates:
            parts = candidate.split(".")
            for end in range(1, len(parts) + 1):
                target = ".".join(parts[:end])
                if target != name:
                    dependencies.add(target)
    return frozenset(dependencies)


def _parse_source(path: str, source: bytes) -> Module:
    encoding, _ = tokenize.detect_encoding(io.BytesIO(source).readline)
    tree = ast.parse(source.decode(encoding), filename=path)
    return Module(path, tuple(_symbols(tree.body)), _import_candidates(_module_name(path), path, tree))


def select_context(
    root: Path, query: str, *, hops: int = 1, max_files: int = 8, index: ContextIndex | None = None
) -> list[tuple[Module, str]]:
    """Rank symbol/path matches, then breadth-first expand local import edges.

    Only tracked Python sources are read. Tests, hidden paths, and symlinks are
    excluded so this tool does not expose held-out test content or follow links.
    An optional repository-bound index reuses syntax facts only for unchanged
    bytes. Tracking, filtering, graph edges, and ranking are refreshed each call.
    """
    if not query.strip():
        raise ValueError("query must not be empty")
    if hops < 0 or max_files < 1:
        raise ValueError("hops must be nonnegative and max_files must be positive")
    root = root.resolve(strict=True)
    if index is not None and index.root != root:
        raise ValueError("index must belong to the requested repository root")
    repository = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "--show-toplevel"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if Path(repository.stdout.strip()).resolve() != root:
        raise ValueError("root must be the repository top-level directory")
    tracked = subprocess.run(
        ["git", "-C", str(root), "ls-files", "-z", "--", "*.py"],
        check=True,
        capture_output=True,
    )
    modules: dict[str, Module] = {}
    for raw_path in sorted(set(tracked.stdout.split(b"\0")) - {b""}):
        path = raw_path.decode("utf-8")
        relative = Path(path)
        if any(part.startswith(".") or part in {"tests", "test", "__pycache__"} for part in relative.parts):
            continue
        if relative.name.startswith("test_") or relative.name.endswith("_test.py"):
            continue
        source = root / relative
        if any((root / Path(*relative.parts[:end])).is_symlink() for end in range(1, len(relative.parts) + 1)):
            continue
        name = _module_name(path)
        if name in modules:
            raise ValueError(f"ambiguous module {name!r}: {modules[name].path} and {path}")
        modules[name] = index._read(path) if index is not None else _parse_source(path, source.read_bytes())
    if index is not None:
        index._retain({module.path for module in modules.values()})

    terms = set(re.findall(r"[a-z_]\w*", query.casefold()))
    scores: dict[str, int] = {}
    for name, module in modules.items():
        identifiers = set(re.findall(r"[a-z_]\w*", module.path.casefold()))
        for symbol in module.symbols:
            identifiers.update(symbol.name.casefold().split("."))
        scores[name] = len(terms & identifiers)
    seeds = sorted((name for name in modules if scores[name]), key=lambda name: (-scores[name], modules[name].path))
    if not seeds:
        raise ValueError("no tracked Python symbols or paths match the query")

    names = set(modules)
    dependencies = {name: module.imports & names for name, module in modules.items()}
    dependents: dict[str, set[str]] = {name: set() for name in modules}
    for name, targets in dependencies.items():
        for target in targets:
            dependents[target].add(name)

    queue = deque((name, 0, "query") for name in seeds)
    seen = set(seeds)
    selected: list[tuple[Module, str]] = []
    while queue and len(selected) < max_files:
        name, depth, reason = queue.popleft()
        selected.append((modules[name], reason))
        if depth >= hops:
            continue
        for edge, neighbors in (("dependency", dependencies[name]), ("dependent", dependents[name])):
            for neighbor in sorted(neighbors, key=lambda item: modules[item].path):
                if neighbor not in seen:
                    seen.add(neighbor)
                    queue.append((neighbor, depth + 1, f"{edge} of {modules[name].path}"))
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="Git repository top-level directory")
    parser.add_argument("--query", required=True, help="Task description containing symbol names or path components")
    parser.add_argument("--hops", type=int, default=1, help="Maximum import/dependent expansion depth")
    parser.add_argument("--max-files", type=int, default=8, help="Maximum selected source files")
    args = parser.parse_args()
    try:
        selected = select_context(args.root, args.query, hops=args.hops, max_files=args.max_files)
    except (OSError, SyntaxError, UnicodeError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"repo_context: {exc}\n")
    print(
        json.dumps(
            [
                {
                    "path": module.path,
                    "reason": reason,
                    "symbols": [
                        {"name": symbol.name, "line": symbol.line, "kind": symbol.kind} for symbol in module.symbols
                    ],
                }
                for module, reason in selected
            ],
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
