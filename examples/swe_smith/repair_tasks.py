# Copyright (c) Microsoft. All rights reserved.

"""Small, original compiler-repair fixtures, not a representative coding benchmark."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RepairTask:
    name: str
    language: str
    instruction: str
    broken_source: str
    public_checks: tuple[str, ...]
    heldout_checks: tuple[str, ...]
    heldout_support: str = ""

    def program(self, source: str, *, heldout: bool = False) -> str:
        checks = self.heldout_checks if heldout else self.public_checks
        if heldout:
            source += "\n" + self.heldout_support
        if self.language == "cpp":
            body = "\n".join(
                f'if (!({expression})) {{ std::fputs("check {index} failed\\n", stderr); return 1; }}'
                for index, expression in enumerate(checks)
            )
            return source + "\n#include <cstdio>\nint main() {\n" + body + "\n}\n"
        if self.language == "rust":
            body = "\n".join(
                f'assert!({expression}, "check {index} failed");' for index, expression in enumerate(checks)
            )
            return source + "\nfn main() {\n" + body + "\n}\n"
        if self.language == "java":
            body = "\n".join(
                f'if (!({expression})) throw new AssertionError("check {index} failed");'
                for index, expression in enumerate(checks)
            )
            return source + "\nclass Main { public static void main(String[] args) {\n" + body + "\n} }\n"
        raise ValueError(f"unsupported language: {self.language}")


TASKS = (
    RepairTask(
        "cpp-clamp",
        "cpp",
        "Implement int clamp_value(int value, int lower, int upper). Return value clamped to the inclusive "
        "bounds. Assume lower <= upper. Preserve the signature. Include needed headers. Do not define main.",
        "int clamp_value(int value, int lower, int upper) {\n    return std::max(lower, std::min(value, upper));\n}\n",
        ("clamp_value(3, 0, 5) == 3", "clamp_value(-2, 0, 5) == 0"),
        ("clamp_value(9, 0, 5) == 5", "clamp_value(-9, -5, -1) == -5", "clamp_value(8, 2, 2) == 2"),
    ),
    RepairTask(
        "cpp-distinct",
        "cpp",
        "Implement int unique_count(const std::vector<int>& values). Return the number of distinct integers, "
        "including zero for an empty vector. Do not modify the input. Include needed headers. Do not define main.",
        "#include <vector>\nint unique_count(const std::vector<int>& values) {\n"
        "    std::set<int> seen(values.begin(), values.end());\n    return seen.size();\n}\n",
        ("unique_count({1, 1, 2}) == 2", "unique_count({}) == 0"),
        ("unique_count({-1, 0, -1, 2}) == 3", "unique_count({7, 7, 7}) == 1", "unique_count({1, 2, 3, 4}) == 4"),
    ),
    RepairTask(
        "rust-first",
        "rust",
        "Implement fn first_or_zero(values: &[i32]) -> i32. Return the first element, or zero when empty. "
        "Do not mutate the input or define main.",
        "fn first_or_zero(values: &[i32]) -> i32 {\n    values.first().unwrap_or(&0)\n}\n",
        ("first_or_zero(&[3, 4]) == 3", "first_or_zero(&[]) == 0"),
        ("first_or_zero(&[-7, 3]) == -7", "first_or_zero(&[0]) == 0", "first_or_zero(&[2147483647]) == 2147483647"),
    ),
    RepairTask(
        "rust-owned",
        "rust",
        'Implement fn append_suffix(value: &str) -> String. Return a new owned string with exactly one "!" '
        "appended. Preserve Unicode and do not define main.",
        'fn append_suffix(value: &str) -> String {\n    let mut result = value;\n    result.push_str("!");\n'
        "    result\n}\n",
        ('append_suffix("hi") == "hi!"', 'append_suffix("") == "!"'),
        ('append_suffix("!") == "!!"', 'append_suffix("\\u{00e9}") == "\\u{00e9}!"', 'append_suffix("a b") == "a b!"'),
    ),
    RepairTask(
        "java-wide-sum",
        "java",
        "Implement class Solution with public static long sumSquares(int n). Return the sum of squares "
        "from 1 through n, for 0 <= n <= 100000, without integer overflow. Do not define Main.",
        "class Solution {\n    public static long sumSquares(int n) {\n        int total = 0;\n"
        "        for (int i = 1; i <= n; i++) total = total + (long) i * i;\n        return total;\n    }\n}\n",
        ("Solution.sumSquares(0) == 0L", "Solution.sumSquares(3) == 14L"),
        (
            "Solution.sumSquares(50000) == 41667916675000L",
            "Solution.sumSquares(100000) == 333338333350000L",
            "Solution.sumSquares(1) == 1L",
        ),
    ),
    RepairTask(
        "java-sorted-copy",
        "java",
        "Implement class Solution with public static int[] sortedCopy(int[] values). Return a new ascending "
        "sorted copy, preserving duplicates and leaving the input unchanged. Input is non-null. "
        "Include needed imports. Do not define Main.",
        "class Solution {\n    public static int[] sortedCopy(int[] values) {\n"
        "        int[] result = values.clone();\n        Arrays.sort(result);\n        return result;\n    }\n}\n",
        (
            "java.util.Arrays.equals(Solution.sortedCopy(new int[]{3,1,2}), new int[]{1,2,3})",
            "Solution.sortedCopy(new int[]{}).length == 0",
        ),
        (
            "java.util.Arrays.equals(Solution.sortedCopy(new int[]{-1,2,-1}), new int[]{-1,-1,2})",
            "InputCheck.unchanged()",
        ),
        "class InputCheck { static boolean unchanged() {\n"
        "int[] a = {3, 1, 2}; int[] b = Solution.sortedCopy(a);\n"
        "return a != b && java.util.Arrays.equals(a, new int[]{3, 1, 2});\n} }\n",
    ),
)
