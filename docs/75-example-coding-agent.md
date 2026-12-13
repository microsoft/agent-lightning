# Coding Agent

| GPU | Model | Controller Mode | Trainer Mode | Code |
|---|---|---|---|---|
| 4× B200 | `Qwen/Qwen3.5-9B` | K8s | Sync and async | [Source](https://github.com/microsoft/agent-lightning/tree/main/examples/swe_smith) |

The Coding Agent example trains a software-engineering agent on SWE-smith tasks with `verl` and Agent Lightning >=v1.0. Each rollout runs as a Kubernetes Job inside a repository-specific image, edits an isolated checkout, executes tests, and reports the resulting reward to the AGL Gateway.

This example uses two machines:

- **Machine A — Kubernetes Controller machine:** connects to the Kubernetes cluster, prepares repository images in the node-accessible Docker runtime, and runs `agl-controller` to create rollout Jobs.
- **Machine B — GPU training machine:** provides the GPUs and runs both `agl-server` (the AGL Gateway) and the `verl` trainer with its model backend.

Machine B's AGL Gateway address must be reachable from Machine A and from the rollout pods in the Kubernetes cluster.

## Environment Preparation

On **Machine A (Kubernetes Controller machine)**, activate the project environment and install the dependency used to prepare repository images:

```bash
source .venv/bin/activate
uv pip install -r examples/swe_smith/requirements.txt
```

Machine A also requires Docker, `kubectl`, and access to the Kubernetes cluster.

On **Machine B (GPU training machine)**, install the project and GPU training environment described in the project installation guide. The SWE-smith image-preparation requirements above are not needed on Machine B.

## Data Preparation

The provided splits are derived from the original SWE-smith dataset, which contains 59,136 executable software-engineering tasks from 128 Python repositories. We build the training data with the following filtering pipeline:

1. Remove tasks with an empty problem statement. The original release contains 18,033 such records.
2. Remove tasks whose corresponding problem branch is missing from the provided repository image. This affects 1,265 records.
3. Remove tasks requiring more than 200 tests, which avoids examples with prohibitively expensive test suites.
4. Run Qwen3.5-9B four times on every remaining candidate as a difficulty probe.
5. Remove tasks solved in all four probe rollouts because they provide little learning signal.
6. Retain tasks with a mixture of successful and failed probe rollouts, yielding approximately 5,000 examples.
7. Add a sample of 1,000 tasks that fail all four probes so the training set is not biased toward easier tasks.

The resulting data contains approximately 6,000 training examples and 400 validation examples. `train_dataset_mixed.jsonl` contains the mixed-difficulty training set, while `val_dataset_filtered.jsonl` contains the filtered validation set.

Download the pre-split dataset archive from [Google Drive](https://drive.google.com/file/d/1q19DP53l4rldvBR2dkUhbaPI_mHVBVL1/view?usp=drive_link) on **both machines**, then extract it into `examples/swe_smith/`:

- **Machine A** reads the datasets to determine which repository images must be prepared.
- **Machine B** reads the datasets to construct the training and validation inputs.

The example reads these files by default:

- `examples/swe_smith/train_dataset_mixed.jsonl`
- `examples/swe_smith/val_dataset_filtered.jsonl`

When using `run.sh`, custom paths can be selected with the `AGL_TRAIN_DATASET_PATH` and `AGL_VAL_DATASET_PATH` environment variables read by the launcher.

## Repository Image Preparation

On Machine A, prepare the repository images in the Docker daemon used by the Kubernetes nodes before starting the Controller:

```bash
python examples/swe_smith/pull_images.py \
    --dataset examples/swe_smith/train_dataset_mixed.jsonl \
    --dataset examples/swe_smith/val_dataset_filtered.jsonl
```

This command installs the OpenAI client into each required SWE-smith base image and creates the `:openai` tags expected by `job-template-openai.yaml`. Run it again if the datasets introduce new repository images.

## Experimental local repository context

For a local, read-only context-selection experiment, `repo_context.py` finds
Python symbols mentioned in a task and expands their local imports and importers:

```bash
python examples/swe_smith/repo_context.py \
    --root . --query "run_agent_loop" --hops 1 --max-files 8
```

It outputs JSON containing source paths, selection reasons, and symbol line
numbers. It uses only Python's standard library and Git, does not call a model,
and does not execute repository code. Only tracked Python sources are read;
test paths, hidden paths, and symlinks are excluded. Parse errors, ambiguous
module names, and queries with no matches fail explicitly.

This is a **CodePlan-inspired prototype**, not the CodePlan implementation or
a training feature. See the [CodePlan research replication package](https://github.com/microsoft/CodePlan).
Import edges are a static approximation, not a call graph: dynamic imports,
runtime dispatch, and nonstandard source roots are not resolved. File count and
graph depth are bounded, but output tokens are not. Review the selected context
before supplying it to an agent, and use only repositories you are authorized
to inspect. This tool is not installed inside rollout pods and does not change
their prompts, rewards, or existing training behavior.

For a controlled experiment, compare the same model and held-out tasks with and
without this context under equal token/time limits. Measure task resolution,
regressions, latency, and inference cost; context retrieval alone is not evidence
of improved coding accuracy. No GPU training or model-quality improvement has
been established for this prototype.

### Reproducing the retrieval experiment

Run the same deterministic experiment on native Windows and in an Ubuntu 24.04
container, from the repository root:

```bash
python -m examples.swe_smith.benchmark_repo_context
python -m pytest -q tests/examples/test_repo_context.py
```

The experiment creates a temporary Git repository with 67 Python sources,
including a three-file import chain, a cycle, and 64 unrelated files. It queries
`repair` with zero, one, and two expansion hops and asserts the exact expected
selection at each depth. Its non-ASCII repository name also exercises Windows
Git output decoding. It does not execute fixture code or call a model.

The Windows Python 3.12.16 and Ubuntu 24.04 Python 3.12.3 runs produced the same
selection: one, two, then all three relevant files. At two hops, the selected
source contains 189 characters versus 3,177 characters across the full fixture.
These counts exclude retrieval metadata and prompt overhead. They are **not
token counts, model-quality results, or cost savings**, and this synthetic
fixture is not a representative coding benchmark. The experiment is a
reproducible functional check of recursive retrieval and platform parity.

Cross-platform iteration found and fixed a Windows-only failure: Git emits
UTF-8 repository paths, whereas Python's default subprocess decoding can use
the Windows locale. The selector now decodes that output explicitly as UTF-8.
The regression suite covers Unicode roots/paths and exact multi-hop/cycle
behavior in addition to the earlier import, bounds, and exclusion cases.

### Experimental C++, Rust, and Java repair loop

`benchmark_symbolic_repair.py` adds a separate, opt-in local experiment:
**compile/type-check → generate repair → check again**, stopping when public
checks pass or the model-call budget is exhausted for feedback-enabled arms.
A final held-out check is
never sent back to the model. This does not change SWE-smith training or extend
the Python-only context selector to other languages.

The symbolic component is the ordinary C++ compiler, Rust compiler/borrow
checker, or Java compiler, followed by small behavioral checks. It is not a
theorem prover, a learned neural-symbolic architecture, or a correctness proof.
The nine original fixtures cover missing headers/imports, Rust reference and
ownership errors, and integer widening/overflow boundaries. Their purpose is to make the
experiment reproducible, not to represent real repository-level coding tasks.

The matched arms use **the same compiler and tests for evaluation**:

- `no_feedback`: receive only the task and current candidate, never compiler or
  test verdicts. Use the fixed attempt/token budget even if an intermediate
  candidate passes. Evaluate the final candidate, not an oracle-selected best
  candidate.
- `raw`: send complete compiler feedback (bounded to 24,000 bytes).
- `compact`: deterministically retain error/context/help lines, capped at
  2,000 characters, without another model call.

Raw versus compact measures **diagnostic compaction**. Comparing either to
no-feedback measures the complete feedback-and-stopping policy, not solely
diagnostic wording: public-pass stopping itself supplies feedback and is
therefore disabled in the no-feedback arm. All arms use the same initial broken
source, model, seed, prompt template, context window, and attempt/output limits.
Arm order rotates across tasks and trials. Every completed model call contributes
server-reported prompt and completion tokens; there are no character-based token
estimates. Failed repairs count too. The report identifies paired regressions
even when aggregate pass counts are equal.

Build the checker image, then use an existing local Ollama model:

```powershell
docker build -f examples\swe_smith\Dockerfile.symbolic-repair -t agl-symbolic-repair:ubuntu24 .
python -m examples.swe_smith.benchmark_symbolic_repair --model qwen2.5-coder:1.5b --trials 3 --max-total-tokens 16384 --output symbolic-repair-three-arm.json
$env:AGL_SYMBOLIC_IMAGE = "agl-symbolic-repair:ubuntu24"
python -m pytest -q tests\examples\test_symbolic_repair.py tests\examples\test_repo_context.py
```

The Python controller supports Windows and Linux and uses only the standard
library. **All generated C++, Rust, and Java programs execute in Ubuntu
containers, not natively on Windows.** The checker has no host mounts or
network, runs as a non-root user with dropped capabilities and a read-only root,
and bounds memory, processes, scratch space, diagnostics, and compile/run time.
Docker is defense in depth, not a sufficient boundary for actively hostile
code. Generated programs can subvert behavioral harnesses; use only these
reviewable fixtures on an appropriately isolated development machine.

The endpoint defaults to `http://127.0.0.1:11434`; only loopback HTTP origins
without credentials are accepted, and redirects are not followed. No models
are downloaded automatically. The request uses temperature zero, a 4,096-token
context window, and four CPU threads. Defaults allow at most three repair calls
and 1,024 generated tokens per call; `--max-attempts` and
`--max-output-tokens` change these bounds equally for all arms.
`--max-total-tokens` additionally caps measured prompt plus completion tokens
per task/seed/arm (default 16,384). Before a call, reserve the entire 4,096-token
Ollama context bound plus the allowed output; reduce the output allowance to
fit the remaining budget or stop before calling. This deliberately conservative
reservation can leave unused tokens. Enforcement assumes the backend honors its
context/output limits; usage exceeding the reservation aborts explicitly rather
than being reported as a successful bounded run. A zero-call budget exhaustion
is retained as an unsolved result, not a free success.
A request times out after 600 seconds. Missing usage, invalid structured model
output, transport failures, and container failures abort explicitly rather than
being reported as savings. Completed arms are saved incrementally to `--output`.
Reports contain prompts, generated source, diagnostics, compiler/image/model
metadata, measured usage, success, and elapsed time. Completed attempts are
checkpointed before continuing; provider response data is retained on reported
generation failures when available. Transport failures without returned usage
remain unknown-cost failures, not zero-cost calls. Existing output files are
never overwritten. Schema version 2 records arm names, stopping reasons, budget
limits, and a SHA-256 hash of all task definitions, including held-out checks.
Summary reports include matched gains/regressions against the no-feedback arm.

The held-out checks are withheld from repair prompts, **not private or
contamination-free**: they are committed public fixtures. More synthetic tasks
and repeated seeds do not establish repository-level generalization or
independent statistical samples. A research-grade effectiveness claim requires
an independently selected real-task benchmark, multiple model families,
task-level uncertainty estimates, and equal-budget baselines. This harness is
evaluation infrastructure, not a claim of a novel repair algorithm.
For broader feedback evaluation methodology, see
[FeedbackEval](https://arxiv.org/abs/2504.06939); its reported results are not
reproduced by this experiment.
[EviACT](https://arxiv.org/abs/2605.27238) likewise studies coordinated
retrieval, compilation, and test gates on repository-level tasks. Neither work
is evidence that this small-fixture implementation is novel or equally
effective. A subsequent real-repository evaluation should use a pinned
[SWE-bench evaluation harness](https://www.swebench.com/SWE-bench/guides/evaluation/)
and published instance selection rather than relabeling these fixtures as
SWE-bench results.

#### Ubuntu controller reproduction

The optional `validation` image includes pytest, Git, and the Docker client.
On an Ubuntu Docker host, from the repository root:

```bash
docker build --target validation -f examples/swe_smith/Dockerfile.symbolic-repair -t agl-symbolic-validation:ubuntu24 .
docker run --rm --network none \
  --mount type=bind,source="$PWD",target=/repo,readonly \
  --mount type=bind,source=/var/run/docker.sock,target=/var/run/docker.sock \
  -e PYTHONDONTWRITEBYTECODE=1 -e AGL_SYMBOLIC_IMAGE=agl-symbolic-repair:ubuntu24 \
  agl-symbolic-validation:ubuntu24 \
  python3 -m pytest -q -p no:cacheprovider tests/examples/test_symbolic_repair.py tests/examples/test_repo_context.py
```

The Docker socket grants the **trusted controller** control of the Docker
daemon; never expose it to generated-code containers. Run the benchmark with
the same mounts, a separate writable results directory mounted at `/results`,
and `--network host` when Ollama listens on the Linux host's loopback interface.
Use `python3 -m examples.swe_smith.benchmark_symbolic_repair --trials 3
--output /results/symbolic-repair-ubuntu.json` as the container command.
For Ollama already running in a container, sharing that container's network
namespace (`--network container:<ollama-container>`) keeps the model endpoint
on loopback without enabling remote endpoint support.

Compare total prompt-plus-completion tokens **alongside held-out success and
paired regressions**. Server-reported tokens are not billed cost or actual GPU
work saved, and repeated temperature-zero trials are not independent samples.
No general token-efficiency or coding-quality claim follows from this fixture.

#### Source-grounded compiler feedback

The independent diagnostic-selection utility retains primary errors with
source locations and nearby source/caret context for GCC, Rust, and javac.
It deduplicates repeated cascade evidence while prioritizing distinct errors,
preserves selected evidence in original order, and bounds the **entire**
output, including a truncation marker. Unrecognized diagnostic formats fall
back to bounded original text, not an invented diagnosis.

```powershell
Get-Content -Raw compiler-output.txt | python -m examples.swe_smith.repair_diagnostics --limit 2000
```

This is a standalone utility, not a silently changed benchmark policy.
The historical and recovered three-arm experiments retain the original
`compact` implementation so their remaining arms are comparable. The new
selector requires its own prospective model experiment before any repair
quality or inference-efficiency claim.

Focused diagnostic fixtures retained all known primary errors while changing
character counts as follows: GCC 452 to 383 (2/2 errors), Rust 275 to 231
(1/1), javac 283 to 270 (2/2), and repeated cascades 7,759 to 155
(2/2, limit 180). These are deterministic fixture measurements, **not token
savings or model-quality evidence**.

An [offline replay of archived raw-arm prompts]({{ src('examples/swe_smith/results/diagnostic-selection-archived-prompts.json') }})
also selected 3,018 characters from 3,666 across all eight available
compile-feedback sections, retaining all 12 distinct primary error lines.
Three omitted Rust `aborting due to ...` summaries are counted separately
from primary errors. The source-report hash, per-task lengths, error
definition, and selection rule are recorded. This reuses the development
corpus; it is not an unseen-corpus test or a model experiment.

#### Recovering an interrupted study

Use explicit recovery to a **new output file**, preserving the original:

```powershell
python -m examples.swe_smith.benchmark_symbolic_repair --model qwen2.5-coder:3b --trials 1 --max-attempts 2 --max-output-tokens 512 --max-total-tokens 8192 --resume-from examples\swe_smith\results\symbolic-repair-three-arm-qwen3b.json --output recovered-study.json
```

Recovery validates task, model, compiler/image, controller-policy, and budget
identity before reusing completed arms. Completed results and measured usage
are preserved; only missing arms run. Reports retain the source SHA-256,
previous failure, and explicit unknown interrupted-call usage. The retry is a
recorded intervention, **not an independent clean replication**. Arms with
already completed attempts are rejected rather than silently repeated with
a fresh budget. Changed identities and malformed accounting fail explicitly.
Checkpoint writes are atomic; output collisions and symlinks are rejected.

For long evaluations, opt-in `--keep-going` isolates arm failures instead of
blocking independent remaining arms. With explicit recovery it preserves
previously failed arms as unresolved, **does not retry them**, and runs only
the other missing arms. Failures are recorded separately from completed
results with their original error and unknown usage. The command still exits
nonzero, and does not compute a full-study success summary while arms are
missing. This mode is not permission to hide failures or reset their budgets.
Use default recovery without this option only when an explicit retry of the
interrupted arm is intended.

#### Task-level uncertainty and attrition

Analyze a schema-version-2 report against the current task manifest:

```powershell
python -m examples.swe_smith.analyze_repair_results examples\swe_smith\results\symbolic-repair-three-arm-qwen3b.json
```

The analyzer checks the planned task/seed/arm grid, duplicate results,
public-plus-held-out success flags, measured attempt accounting, and token
budgets. Missing arms remain explicit missing results, not successes or
zero-token calls. An incomplete study receives **no comparative confidence
interval**, avoiding the completion-selected subset problem described below.
The original nine-task report correctly identifies the missing no-feedback
and raw arms of `java-wide-product`. Per-arm success bounds over the complete
planned denominator assume all missing results fail versus all succeed.
These are worst/best-case attrition bounds, not confidence intervals.

For complete studies with at least two unique tasks, paired success
differences average seeds **within each task** before deterministic
task-cluster bootstrap resampling. The default 2,000 resamples and seed 1729
are recorded. Repeated seeds do not increase the number of independent task
clusters. Percentile intervals are exploratory, particularly with nine
synthetic tasks: they do not prove significance, novelty, representativeness,
or performance on unseen repositories. The analyzer reports known tokens,
not billed cost, and preserves reported failure and recovery provenance.

#### Interrupted three-arm experiment

The [three-arm Qwen 3B report]({{ src('examples/swe_smith/results/symbolic-repair-three-arm-qwen3b.json') }})
records a real CPU-only `qwen2.5-coder:3b` run over the current nine-task
manifest. It used one trial, at most two calls per arm, 512 output tokens per
call, and an 8,192-token aggregate budget per arm. The study **did not
complete**: the first no-feedback request for the final `java-wide-product`
task timed out after 600 seconds without returned usage. The raw arm for that
task was not started. The timeout was not retried or assigned zero tokens.

The unchanged checkpoint retains 25 completed arms and 33 calls with measured
usage: **8,666 known prompt-plus-completion tokens**, plus unknown usage for
the timed-out request. Its task-manifest hash, all returned usage totals,
per-call bounds, and per-arm budgets were independently recomputed. The
summary function correctly rejects the incomplete full study.

For transparency only, the eight task groups completed before the interrupted
final task have the following descriptive results:

| Arm | Held-out successes | Prompt tokens | Completion tokens | Known total |
|---|---:|---:|---:|---:|
| No feedback | 6/8 | 2,610 | 978 | 3,588 |
| Raw | 6/8 | 2,193 | 369 | 2,562 |
| Compact | 7/8 | 1,921 | 385 | 2,306 |

These are **completion-selected, potentially biased subset statistics**, not a
completed nine-task comparison or an effectiveness claim. The final task's
completed compact arm failed held-out evaluation and used another 210 known
tokens; that failure remains in the report rather than being dropped.
Repeated trials, multiple model families, and independent real-repository
tasks were not evaluated.

Feedback did not guarantee correctness: raw feedback stopped on public success
but failed held-out evaluation for `java-wide-sum`; all three `rust-absolute`
arms passed public checks yet failed held-out evaluation. This illustrates why
compiler/public-test success must not be reported as task resolution.

Azure inference was not performed because a writable authorized scope and
budget could not be established. These are local CPU measurements, not hosted
model results or a statement of total inference cost.

The [explicit recovery checkpoint]({{ src('examples/swe_smith/results/symbolic-repair-three-arm-qwen3b-recovered.json') }})
validates the original identities and reuses all 25 completed arms unchanged.
The retried no-feedback request also timed out after 600 seconds without
returned usage. Both interruptions remain recorded: there are still 8,666
known tokens, **plus unknown usage for two requests**, and still no completed
full-study comparison. A responsive model-service health endpoint does not
establish that generation succeeds.

The [failure-isolated recovery]({{ src('examples/swe_smith/results/symbolic-repair-three-arm-qwen3b-isolated.json') }})
then used `--keep-going` to preserve the failed no-feedback arm and evaluate
the independent remaining raw arm without retrying that failure again.
The raw arm repaired `java-wide-product` with one returned generation
(173 prompt plus 38 completion tokens) and passed public and held-out checks.
This demonstrates recovery/failure isolation on a real model run rather than
only mocked controller tests.

| Arm | Completed / planned | Observed held-out successes | Known tokens |
|---|---:|---:|---:|
| No feedback | 8/9 | 6 | 3,588 |
| Raw | 9/9 | 7 | 2,773 |
| Compact | 9/9 | 7 | 2,516 |

The final checkpoint preserves all original 25 arm records exactly and adds
one raw result: **26/27 completed arms, 34 returned model calls, 8,877 known
tokens, plus unknown usage for the two timed-out requests**. The command
intentionally exits nonzero and produces no comparative summary because one
planned arm remains unresolved. The analyzer likewise produces no
three-arm confidence intervals. The no-feedback success fraction over all
nine planned tasks is bounded between 6/9 and 7/9 depending on the missing
outcome, not measured as 6/8 for a completed study.

Source hashes, the recovery chain, all inherited arm records, returned token
totals, and aggregate budgets were independently checked. Recovery changes
execution order and introduces an intervention; these results are not a
clean replication, a no-feedback efficacy estimate, or evidence that the new
standalone diagnostic selector improves model repairs.

Git may normalize Windows CRLF line endings. The
[evidence provenance manifest]({{ src('examples/swe_smith/results/repair-evidence-provenance.json') }})
therefore records both execution-time raw-byte and LF-normalized hashes for
all three snapshots. Verify the LF-normalized hash after checkout; the raw
hash remains an execution-time fact rather than a portable checkout hash.
The archived reports are not rewritten to update their provenance. Recovery
snapshots inherit prior completed calls and **must not be summed as separate
experiments**.

#### Historical recorded local-model experiment

The following is the **historical six-task, two-arm experiment**, predating the
three-arm controller and expanded task manifest above. Its totals must not be
attributed to the current implementation or treated as no-feedback evidence.

The [Windows report]({{ src('examples/swe_smith/results/symbolic-repair-windows.json') }})
retains all prompts, candidates, diagnostics, usage, and failures from a
Windows 11 / Python 3.12.16 controller using local `qwen2.5-coder:1.5b`.
There are six tasks, two seeds per task, and two arms: 12 matched pairs and
32 measured model calls. Each arm has the same three-attempt limit and
512-output-token limit per call.

| Language | Raw total tokens | Compact total tokens | Held-out successes, raw / compact |
|---|---:|---:|---|
| C++ | 1,506 | 1,204 | 4/4 / 4/4 |
| Rust | 1,392 | 1,264 | 4/4 / 4/4 |
| Java | 1,990 | 1,888 | 0/4 / 0/4 |
| **All** | **4,888** | **4,356** | **8/12 / 8/12** |

Compact feedback used **532 fewer reported tokens (10.88%)** in this completed
paired experiment, with no paired held-out regressions. Raw usage was 4,086
prompt plus 802 completion tokens; compact usage was 3,560 plus 796.
This is a small synthetic observation, not a statistically established or
general coding-token reduction.

**Java did not succeed with this model.** For `java-wide-sum`, the model changed
an assignment to a compound assignment, making compilation and small public
checks pass while retaining integer overflow; the held-out large-input check
caught it. For `java-sorted-copy`, it repeated the missing-import implementation
until the attempt budget expired. These failures are included in token totals.
Lower Java token counts do not establish useful Java repairs. Reference fixes
for both tasks do pass the real compiler and public/held-out integration tests.

The experiment is Windows-controlled with Ubuntu-hosted compilers, not native
Windows C++/Rust/Java validation. Ubuntu controller validation and replay of the
recorded candidates are separate from model inference; they do not supply a
second token-savings measurement. The
[Ubuntu replay report]({{ src('examples/swe_smith/results/symbolic-repair-ubuntu-replay.json') }})
records **32 candidate checks and 24 held-out checks**, all matching the Windows
report's phase, exit code, and output exactly, including the Java failures.
It records both original-byte and LF-normalized SHA-256 hashes of the source
report so Git line-ending conversion does not prevent verification. The final focused suite passed
29 tests on Windows (one symlink-permission skip) and 30 on Ubuntu; both runs
include real compiler integration checks. Ruff, targeted Pyright, and Python
compilation also passed.

The checker image was rebuilt after worker
formatting during development, so image digests differ; compiler versions are
recorded for comparison. An earlier preparation request timed out after 180
seconds without returning usage and is excluded. These totals therefore do not
represent all tokens spent during development.

## Training

The distributed launcher has three roles and must be started in this order:

```text
server → controller → trainer
```

On **Machine B (GPU training machine)**, start the Gateway:

```bash
export AGL_SERVER_PUBLIC_HOST=<address-reachable-from-controller-and-pods>
export AGL_KEY=<shared-secret>
export AGL_MODEL_NAME=Qwen/Qwen3.5-9B
examples/swe_smith/run.sh server
```

On **Machine A (Kubernetes Controller machine)**, start the Controller:

```bash
export AGL_SERVER_PUBLIC_HOST=<gateway-address>
export AGL_KEY=<same-shared-secret>
export AGL_NAMESPACE=agents
examples/swe_smith/run.sh controller
```

After the Gateway and Controller are ready, start the trainer on **Machine B (GPU training machine)**:

```bash
export AGL_KEY=<same-shared-secret>
export AGL_MODEL_NAME=Qwen/Qwen3.5-9B
examples/swe_smith/run.sh trainer
```

The launcher passes additional arguments to `train_smith_agent.py`, including `verl` dotlist overrides:

```bash
examples/swe_smith/run.sh trainer \
    trainer.total_training_steps=100 \
    actor_rollout_ref.rollout.n=4
```

## Preventing Reward Hacking

A coding agent may obtain the reference fix without solving the task, for example by inspecting Git history, downloading upstream source code with `curl` or `wget`, installing the original package with `pip`, or using Python networking libraries such as `urllib`.

The SWE agent limits these reward-hacking paths in two ways:

- **Repository isolation:** before the agent starts, the harness checks out the task branch and moves `.git` outside the visible testbed. Agent commands that invoke Git, access the hidden Git metadata, install packages, download files, or modify the test harness are blocked.
- **Network isolation:** we strongly recommend adding a Kubernetes network policy that denies all outbound traffic from agent pods except connections to the AGL Gateway. Without this restriction, an agent may retrieve upstream source code or other external information and obtain reward without solving the task as intended.

The final reward is computed by running the task-specific `FAIL_TO_PASS` and `PASS_TO_PASS` tests inside the isolated repository environment. These controls are part of the training setup: weakening them can allow the agent to recover reference code and corrupt the reward signal.
