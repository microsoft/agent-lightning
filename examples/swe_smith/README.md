# Coding Agent

See the [Coding Agent documentation](../../docs/75-example-coding-agent.md) for the Qwen3.5-9B
example, or [Coding Agent: MoE](../../docs/76-example-coding-agent-moe.md) for Qwen3.5-35B-A3B with
Megatron and R3.

The same documentation includes opt-in [local context and compiler-guided repair
experiments](../../docs/75-example-coding-agent.md#experimental-local-repository-context),
including a paired diagnostic/token experiment for C++, Rust, and Java. These
are standalone prototypes and do not change the training agent.

The repair fixtures additionally use deterministic, bounded held-out behavioral oracles:
small-domain enumeration for clamp, distinct counting, Unicode/NUL suffixes, and sorted
copies (including input preservation), plus wide-arithmetic boundary checks for sums
of squares and products. These checks are appended only for held-out execution, not
public repair prompts. They catch some compiling but incorrect repairs; they neither
prove correctness nor provide a contamination-free evaluation set. Run the focused
compiler-backed regression tests with `AGL_SYMBOLIC_IMAGE` set to the locally built
`agl-symbolic-repair:ubuntu24` image and `pytest tests/examples/test_repair_oracles.py`;
without that opt-in, compiler integration cases are skipped.
