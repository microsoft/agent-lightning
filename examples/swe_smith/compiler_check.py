#!/usr/bin/env python3
# Copyright (c) Microsoft. All rights reserved.

"""Disposable-container compiler and behavioral checker for the repair example."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

COMMANDS = {
    "cpp": ["g++", "-std=c++17", "-Wall", "-Wextra", "-pedantic", "solution.cpp", "-o", "program"],
    "rust": ["rustc", "--edition=2021", "solution.rs", "-o", "program"],
    "java": ["javac", "-J-Xmx128m", "-J-XX:ActiveProcessorCount=1", "-encoding", "UTF-8", "Solution.java"],
}
FILENAMES = {"cpp": "solution.cpp", "rust": "solution.rs", "java": "Solution.java"}
OUTPUT_LIMIT = 24_000


def run_command(command: list[str], timeout: float) -> tuple[int, str]:
    # File-backed capture bounds worker memory even if a candidate floods stdout.
    with tempfile.TemporaryFile() as output:
        try:
            result = subprocess.run(command, stdout=output, stderr=output, timeout=timeout, check=False)
            code = result.returncode
        except subprocess.TimeoutExpired:
            code = 124
        output.seek(0)
        data = output.read(OUTPUT_LIMIT + 1)
    text = data[:OUTPUT_LIMIT].decode("utf-8", errors="replace")
    if len(data) > OUTPUT_LIMIT:
        text += "\n[checker output truncated]"
    if code == 124:
        text += f"\n[checker timeout: {timeout} seconds]"
    return code, text


def check_source(language: str, source: str) -> dict[str, str | int]:
    if language not in COMMANDS:
        raise ValueError(f"unsupported language: {language}")
    Path(FILENAMES[language]).write_text(source, encoding="utf-8")
    code, output = run_command(COMMANDS[language], 30)
    if code:
        return {"phase": "compile", "returncode": code, "output": output}
    command = ["java", "-Xmx128m", "-XX:ActiveProcessorCount=1", "Main"] if language == "java" else ["./program"]
    code, output = run_command(command, 3)
    return {"phase": "test", "returncode": code, "output": output}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("language", choices=[*COMMANDS, "versions"])
    args = parser.parse_args()
    if args.language == "versions":
        versions = {}
        for language, command in COMMANDS.items():
            code, output = run_command([command[0], "-version" if language == "java" else "--version"], 10)
            if code:
                raise RuntimeError(f"cannot identify {language} compiler: {output}")
            versions[language] = output.splitlines()[0]
        print(json.dumps(versions))
        return
    source = sys.stdin.buffer.read(64_001)
    if len(source) > 64_000:
        parser.error("source exceeds 64000 bytes")
    print(json.dumps(check_source(args.language, source.decode("utf-8"))))


if __name__ == "__main__":
    main()
