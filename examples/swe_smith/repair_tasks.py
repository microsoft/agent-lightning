# Copyright (c) Microsoft. All rights reserved.

"""Small, original compiler-repair fixtures, not a representative coding benchmark."""

from __future__ import annotations

from dataclasses import dataclass
from textwrap import dedent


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
        (
            "clamp_value(9, 0, 5) == 5",
            "clamp_value(-9, -5, -1) == -5",
            "clamp_value(8, 2, 2) == 2",
            "repair_clamp_oracle()",
        ),
        dedent("""\
            #include <limits>
            bool repair_clamp_oracle() {
                for (int lower = -4; lower <= 4; ++lower)
                    for (int upper = lower; upper <= 4; ++upper)
                        for (int value = -6; value <= 6; ++value) {
                            int expected = value;
                            if (value < lower) expected = lower;
                            if (value > upper) expected = upper;
                            if (clamp_value(value, lower, upper) != expected) return false;
                        }
                const int lo = std::numeric_limits<int>::min();
                const int hi = std::numeric_limits<int>::max();
                const int edges[] = {lo, lo + 1, -1, 0, 1, hi - 1, hi};
                for (int lower : edges)
                    for (int upper : edges) {
                        if (lower > upper) continue;
                        for (int value : edges) {
                            int expected = value;
                            if (value < lower) expected = lower;
                            if (value > upper) expected = upper;
                            if (clamp_value(value, lower, upper) != expected) return false;
                        }
                    }
                return true;
            }
            """),
    ),
    RepairTask(
        "cpp-distinct",
        "cpp",
        "Implement int unique_count(const std::vector<int>& values). Return the number of distinct integers, "
        "including zero for an empty vector. Do not modify the input. Include needed headers. Do not define main.",
        "#include <vector>\nint unique_count(const std::vector<int>& values) {\n"
        "    std::set<int> seen(values.begin(), values.end());\n    return seen.size();\n}\n",
        ("unique_count({1, 1, 2}) == 2", "unique_count({}) == 0"),
        (
            "unique_count({-1, 0, -1, 2}) == 3",
            "unique_count({7, 7, 7}) == 1",
            "unique_count({1, 2, 3, 4}) == 4",
            "repair_distinct_oracle()",
        ),
        dedent("""\
            #include <vector>
            bool repair_distinct_oracle() {
                int combinations = 1;
                for (int length = 0; length <= 5; ++length, combinations *= 3) {
                    for (int code = 0; code < combinations; ++code) {
                        std::vector<int> input;
                        int digits = code;
                        for (int i = 0; i < length; ++i, digits /= 3)
                            input.push_back(digits % 3 - 1);
                        const std::vector<int> before = input;
                        int expected = 0;
                        for (int i = 0; i < length; ++i) {
                            bool first = true;
                            for (int j = 0; j < i; ++j)
                                if (before[i] == before[j]) first = false;
                            if (first) ++expected;
                        }
                        if (unique_count(input) != expected || input != before) return false;
                    }
                }
                return true;
            }
            """),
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
        (
            'append_suffix("!") == "!!"',
            'append_suffix("\\u{00e9}") == "\\u{00e9}!"',
            'append_suffix("a b") == "a b!"',
            "repair_suffix_oracle()",
        ),
        dedent(r"""
            fn repair_suffix_oracle() -> bool {
                let alphabet = ["a", "!", "\u{00e9}", "\0", "\u{1f600}"];
                for length in 0..=3u32 {
                    for code in 0..5usize.pow(length) {
                        let mut input = String::new();
                        let mut digits = code;
                        for _ in 0..length {
                            input.push_str(alphabet[digits % 5]);
                            digits /= 5;
                        }
                        let result = append_suffix(&input);
                        let bytes = result.as_bytes();
                        if bytes.len() != input.len() + 1
                            || !bytes.starts_with(input.as_bytes())
                            || bytes.last() != Some(&b'!')
                        {
                            return false;
                        }
                    }
                }
                true
            }
            """),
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
            "RepairSumOracle.check()",
        ),
        dedent("""\
            class RepairSumOracle {
                static boolean check() {
                    long expected = 0;
                    for (int n = 0; n <= 256; ++n) {
                        expected += (long) n * n;
                        if (Solution.sumSquares(n) != expected) return false;
                    }
                    int[] edges = {46340, 46341, 65535, 65536, 99999, 100000};
                    for (int n : edges) {
                        long reference = 0;
                        for (long i = 1; i <= n; ++i) reference += i * i;
                        if (Solution.sumSquares(n) != reference) return false;
                    }
                    return true;
                }
            }
            """),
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
            "RepairSortOracle.check()",
        ),
        "class InputCheck { static boolean unchanged() {\n"
        "int[] a = {3, 1, 2}; int[] b = Solution.sortedCopy(a);\n"
        "return a != b && java.util.Arrays.equals(a, new int[]{3, 1, 2});\n} }\n"
        + dedent("""\
            class RepairSortOracle {
                static boolean check() {
                    int[] alphabet = {Integer.MIN_VALUE, -1, 0, 1, Integer.MAX_VALUE};
                    int combinations = 1;
                    for (int length = 0; length <= 4; ++length, combinations *= alphabet.length) {
                        for (int code = 0; code < combinations; ++code) {
                            int[] input = new int[length];
                            int digits = code;
                            for (int i = 0; i < length; ++i, digits /= alphabet.length)
                                input[i] = alphabet[digits % alphabet.length];
                            int[] before = input.clone();
                            int[] result = Solution.sortedCopy(input);
                            if (result == null || result == input || result.length != length
                                || !java.util.Arrays.equals(input, before)) return false;
                            for (int i = 1; i < length; ++i)
                                if (result[i - 1] > result[i]) return false;
                            for (int value : alphabet) {
                                int count = 0;
                                for (int item : before) if (item == value) ++count;
                                for (int item : result) if (item == value) --count;
                                if (count != 0) return false;
                            }
                        }
                    }
                    return true;
                }
            }
            """),
    ),
    RepairTask(
        "cpp-wide-total",
        "cpp",
        "Implement long long total(const std::vector<int>& values). Sum every element without overflow "
        "for up to 100000 elements in [-1000000, 1000000]. Empty input returns zero. "
        "Include needed headers; do not modify input or define main.",
        "#include <vector>\nlong long total(const std::vector<int>& values) {\n"
        "    return std::accumulate(values.begin(), values.end(), 0);\n}\n",
        ("total({}) == 0", "total({1, -2, 3}) == 2"),
        (
            "total(std::vector<int>(100000, 1000000)) == 100000000000LL",
            "total(std::vector<int>(100000, -1000000)) == -100000000000LL",
            "total({1000000, -1000000, 7}) == 7",
        ),
    ),
    RepairTask(
        "rust-absolute",
        "rust",
        "Implement fn magnitude(value: i32) -> u32. Return the nonnegative magnitude for every i32, "
        "including i32::MIN, without panic or overflow. Do not define main.",
        "fn magnitude(value: i32) -> u32 {\n    value.abs()\n}\n",
        ("magnitude(3) == 3", "magnitude(-7) == 7"),
        (
            "magnitude(i32::MIN) == 2147483648",
            "magnitude(i32::MAX) == 2147483647",
            "magnitude(0) == 0",
            "(-1000i32..1000).all(|n| magnitude(n) as i64 == (n as i64).abs())",
        ),
    ),
    RepairTask(
        "java-wide-product",
        "java",
        "Implement class Solution with public static long product(int a, int b). Return the exact "
        "mathematical product for all signed int inputs without overflow. Do not define Main.",
        "class Solution {\n    public static long product(int a, int b) {\n"
        "        long result = (double) a * b;\n        return result;\n    }\n}\n",
        ("Solution.product(3, -4) == -12L", "Solution.product(0, 7) == 0L"),
        (
            "Solution.product(Integer.MAX_VALUE, Integer.MAX_VALUE) == 4611686014132420609L",
            "Solution.product(Integer.MIN_VALUE, -1) == 2147483648L",
            "Solution.product(Integer.MIN_VALUE, Integer.MIN_VALUE) == 4611686018427387904L",
            "RepairProductOracle.check()",
        ),
        dedent("""\
            class RepairProductOracle {
                static boolean matches(int a, int b) {
                    long expected = java.math.BigInteger.valueOf(a)
                        .multiply(java.math.BigInteger.valueOf(b)).longValueExact();
                    return Solution.product(a, b) == expected;
                }
                static boolean check() {
                    for (int a = -12; a <= 12; ++a)
                        for (int b = -12; b <= 12; ++b)
                            if (!matches(a, b)) return false;
                    int[] edges = {Integer.MIN_VALUE, Integer.MIN_VALUE + 1, -65536, -46341,
                        -1, 0, 1, 46341, 65536, Integer.MAX_VALUE - 1, Integer.MAX_VALUE};
                    for (int a : edges)
                        for (int b : edges)
                            if (!matches(a, b)) return false;
                    return true;
                }
            }
            """),
    ),
)
