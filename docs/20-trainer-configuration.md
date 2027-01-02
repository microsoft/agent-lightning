# Trainer Configuration

Agent Lightning v1.0 adds its configuration on top of `verl`'s `ppo_trainer` Hydra configuration. The complete default configuration from `agentlightning/verl/config.yaml` is shown below. The following sections explain these settings in detail.

Complete default configuration added by Agent Lightning:

```yaml
algorithm:
  enable_rollout_level_advantage: true

agentlightning:
  agl_base_url: http://localhost:8080
  agl_key: ""
  hooks: null
  rollout_timeout_seconds: 1800
  local:
    agent_class: null
    env_map: {}
  k8s:
    job_template_path: null
  reward_fillna_value: 0.0
  max_ppo_update_times: null
  fipo:
    decay_rate: 32.0
    gamma: null
    future_kl_coef: 1.0
    clip_range: 0.2
    clip_high_only: true
    clip_low: null
    clip_high: null
    safety_threshold: 2.0
    safety_min_weight: 0.8
    dual_clip_participation_mask: true
    use_dual_clip: true
    max_future_kl: 20.0
    chunk_size: 128
    kl_estimator: k1
  trace_aggregator:
    level: trajectory # transition | trajectory
    trajectory_max_prompt_length: 2048
    trajectory_max_response_length: 8192
  async_rollout:
    enabled: false
    async_train_batch_size: null

actor_rollout_ref:
  actor:
    policy_loss:
      loss_mode: per_rollout_mean
```

The configuration above shows the Agent Lightning settings. At runtime, these settings are merged with the original `verl` `ppo_trainer` configuration, whose existing options remain available and take effect as usual.

## Connect to the API Gateway

The first group of settings connects the trainer to the Agent Lightning API Gateway:

| Key | Default | Description |
|---|---:|---|
| `agentlightning.agl_base_url` | `http://localhost:8080` | Gateway URL used by the rollout manager. |
| `agentlightning.agl_key` | `""` | Bearer key; must match the API Gateway and Controller. |

Make sure the machine running the trainer can reach the Gateway at `agentlightning.agl_base_url`. The Hydra `agl_key` value must be identical in the trainer, API Gateway, and Controller configurations.

## Model and Data

Model configuration follows the standard `verl` `actor_rollout_ref.model` settings. Set `actor_rollout_ref.model.path` to a Hugging Face model name or local model path:

```yaml
actor_rollout_ref:
  model:
    path: Qwen/Qwen2.5-1.5B-Instruct
```

In upstream `verl`, dataset paths are normally configured with `data.train_files` and `data.val_files`. Agent Lightning instead loads the files first and passes the resulting datasets directly to `run_ppo`. This provides additional flexibility: users can pass any dataset as long as it can be represented as a list of JSON objects.

```python
from datasets import Dataset

from agentlightning.verl.entrypoint import run_ppo

train_dataset = Dataset.from_parquet("data/train.parquet").to_list()
val_dataset = Dataset.from_parquet("data/test.parquet").to_list()

run_ppo(config, train_dataset=train_dataset, val_dataset=val_dataset)
```

`run_ppo` accepts non-empty in-memory sequences as `train_dataset` and `val_dataset`. Each element is read as a JSON-like object. When the trainer creates a rollout, each element in the list becomes the rollout's `input` field. The Controller can then map fields from `input` into the agent's environment or Kubernetes Job template.

### Validation batch size

Agent Lightning requires the inherited VERL default `data.val_batch_size: null` (Python `None`). VERL uses the entire validation dataset as one dataloader batch, so the reported validation metrics cover the full dataset.

```yaml
data:
  val_batch_size: null
```

`run_ppo` rejects non-null values before accessing Ray. To reset a command-line override, use `data.val_batch_size=null`; the string `"None"` is not equivalent to `null`.

## Rollout execution

The Controller has two execution modes: `local` and `k8s`. Configure the matching section below, and the Controller reads that section according to its running mode.

| Key | Default | Description |
|---|---:|---|
| `agentlightning.local.agent_class` | `null` | Fully qualified Python class imported and started by the Controller in local mode. |
| `agentlightning.local.env_map` | `{}` | Maps environment variable names to fields in the rollout `input`. |
| `agentlightning.k8s.job_template_path` | `null` | Path to the Jinja Kubernetes Job template used by the Controller in K8s mode. |

For local execution, set the agent class and map fields from each dataset row into environment variables. For example:

```yaml
agentlightning:
  local:
    agent_class: examples.search_r1.agents.search_r1_agent.SearchR1Agent
    env_map:
      QUESTION: input.question
      GOLDEN_ANSWERS: input.golden_answers
```

Here, the Controller imports `SearchR1Agent`, starts one local subprocess for each rollout, and sets `QUESTION` and `GOLDEN_ANSWERS` from that rollout's `input` object.

In K8s mode, provide a Jinja template that renders to a Kubernetes Job YAML manifest:

```yaml
agentlightning:
  k8s:
    job_template_path: examples/calc_x/job-template.yaml
```

The template can use values from the rollout `input`. For example, this fragment replaces the environment-variable values with fields from the current dataset row:

```yaml
env:
  - name: QUESTION
    value: {% raw %}{{ input.question | yaml_escape }}{% endraw %}
  - name: RESULT
    value: {% raw %}{{ input.result | yaml_escape }}{% endraw %}
```

The trainer reads the Jinja template and includes its text in each rollout. The Controller renders it with that rollout's `input`, then creates one Kubernetes Job per rollout.

Finally, `agentlightning.rollout_timeout_seconds` sets the maximum execution time for each rollout in both modes. The Controller uses this value and marks a rollout as failed if it does not finish within the configured number of seconds. The default is `1800`.

## Trace aggregator

<p align="center">
  <img src="../images/trajectory-aggregation.jpg" alt="Trajectory aggregation" width="80%">
</p>

The left side of the diagram shows traditional agentic RL, where each rollout corresponds to one training sample. The right side shows Agent Lightning, where one rollout can correspond to multiple training samples. During a rollout, the Gateway collects all raw LLM calls as prompt-response pairs, and the trace aggregator assembles them into training samples using one of the following two modes.

### Trajectory mode

`trajectory` is the default and recommended mode:

```yaml
agentlightning:
  trace_aggregator:
    level: trajectory
    classify_trace_merge_mismatches: false
    trajectory_max_prompt_length: 2048
    trajectory_max_response_length: 8192
```

The aggregator automatically merges consecutive calls when the next prompt starts with the exact token sequence of the previous prompt and response. Tokens added between calls, such as tool observations, are retained as context but masked from the policy loss. If exact token-prefix continuity is broken, the aggregator starts a new training row instead of merging incompatible calls.

Set `agentlightning.trace_aggregator.classify_trace_merge_mismatches=true` to enable retokenization hints when debugging. It defaults to `false`: the table omits `template_mismatch`, `retoken_mismatch` and `others_mismatch`, and no extra classifier decoding occurs. Trace text, lengths and mismatch counts are still recorded. Existing trace-text and trajectory-summary logging still decode tokens; the switch does not disable that pre-existing logging.

When enabled, for up to 100 such failures per batch, `training/trace_merge_mismatches` reports `retoken_mismatch` when the decoded next prompt still starts with the decoded previous prompt and response. This check only runs when both complete token sequences contain at most 128 tokens, limiting the extra decoding to short inputs. Longer inputs, absent tokenizers, decoding failures and other unrecognized cases remain `others_mismatch`.

`template_mismatch` remains false: no template normalization or root-cause inference is attempted. These flags are diagnostic hints, not proof of a cause. Classification never changes the strict token-prefix split or the resulting training tensors; long trajectories may therefore have retokenization mismatches that are still reported as `other`.

In this mode:

- `trajectory_max_prompt_length` limits the initial prompt in each merged training row;
- `trajectory_max_response_length` limits all content after the initial prompt. This includes the prompts and responses from later turns, which are merged into the trajectory response sequence.

We recommend setting `trajectory_max_response_length` relatively high so it can hold multiple turns without truncation. Choose a value that covers the expected combined length of later-turn prompts and responses while fitting the model context window and available GPU memory.

Training rows whose initial prompt exceeds `trajectory_max_prompt_length` are marked and dropped from the policy-update batch. Content beyond `trajectory_max_response_length`, on the other hand, is truncated to the configured response length.

The number of dropped and truncated rows is reported to W&B with these metrics:

- `training/n_sample_dropped/marked` — rows dropped because their prompts exceeded the configured prompt limit;
- `training/n_truncated_sample` — rows whose responses were truncated to the configured response limit.


### Transition mode

In `transition` mode, every model call becomes an independent training row and no calls are merged:

```yaml
agentlightning:
  trace_aggregator:
    level: transition

data:
  max_prompt_length: 4096
  max_response_length: 2048
```

Transition mode does not use `trajectory_max_prompt_length` or `trajectory_max_response_length`. It uses the same standard `verl` data limits used for individual vLLM rollout calls:

- `data.max_prompt_length` limits each call's prompt;
- `data.max_response_length` limits each call's response.

Use transition mode when every request-response call should remain a separate training sample.

## Algorithm correctness

The following settings control how rollout data contributes to optimization:

```yaml
algorithm:
  enable_rollout_level_advantage: true

actor_rollout_ref:
  actor:
    policy_loss:
      loss_mode: per_rollout_mean

agentlightning:
  max_ppo_update_times: 2
```

### Rollout-level advantage

`algorithm.enable_rollout_level_advantage: true` computes the advantage at the rollout level rather than independently at the training-sample level. This is important because one rollout can produce a variable number of training rows after trace aggregation.

### Per-rollout mean loss

`actor_rollout_ref.actor.policy_loss.loss_mode: per_rollout_mean` normalizes the policy loss at the rollout level. It prevents a rollout from receiving more optimization weight only because it produced more training rows.

Rows that belong to the same rollout share one token denominator, and each row is additionally divided by the number of rows in the trained batch. The invariant the trainer implements is that each retained rollout carries a normalized token mass of `1 / num_trained_rows`, where `num_trained_rows` counts the rows entering the actor update. Because every retained row is consumed once per PPO epoch, splitting one rollout across more rows, for example by switching `agentlightning.trace_aggregator.level`, partitions that mass across more mini-batch update units rather than multiplying it by their number. Rows that do not fill a complete mini-batch are dropped for alignment, and `agentlightning.max_ppo_update_times` can cap them as well, so extra rows do not necessarily create proportional update units.

For the motivation and detailed formulation of rollout-level advantage and loss normalization, see the [Agent Lightning v1.0 technical report](https://arxiv.org/pdf/2608.17528).

### FIPO per-rollout mean loss

Set `actor_rollout_ref.actor.policy_loss.loss_mode` to `fipo_per_rollout_mean` to enable [Future-KL Influenced Policy Optimization](https://arxiv.org/abs/2603.19835). The default remains `per_rollout_mean`. This example also shortens the half-life to 16 tokens and allows weights below one.

```yaml
actor_rollout_ref:
  actor:
    policy_loss:
      loss_mode: fipo_per_rollout_mean

agentlightning:
  fipo:
    decay_rate: 16.0
    clip_high_only: false
```

FIPO keeps the normalization of `per_rollout_mean`. Within each response row, it sums the current and future log ratios (`log_prob - old_log_prob`), discounting each by its distance from the current token. Masked tokens contribute zero but still count toward distance. FIPO exponentiates the scaled sum and clips the weight to [1, 1.2] by default. The detached weight scales the PPO surrogate without passing gradients to future tokens.

When the advantage is negative and the importance sampling (IS) ratio exceeds `safety_threshold`, the weight is clamped to [`safety_min_weight`, 1]. With the default one-sided clipping, this resets the weight to 1.

The VERL loss callback receives no rollout IDs, so only normalization spans rows. For chronological rows in a standalone PyTorch batch, pass `rollout_ids` to `compute_fipo_loss_terms` to carry Future-KL across turns. By default, consecutive turns are one token step apart, ignoring edge padding and empty turns.

Keep all FIPO options under `agentlightning.fipo`. For each run, Agent Lightning passes the validated settings through the task runner's `runtime_env` as `AGL_FIPO_CONFIG` JSON so child workers inherit them even when Ray is already initialized.

| Option | Default | Effect |
| --- | --- | --- |
| `decay_rate` | `32.0` | Positive half-life in tokens. The per-token discount is `2 ** (-1 / decay_rate)`. |
| `gamma` | `null` | Override the discount with a value from 0 (current token only) to 1 (no decay). |
| `future_kl_coef` | `1.0` | Non-negative multiplier before exponentiation. Zero gives unit weights with the default bounds. |
| `clip_range` | `0.2` | Radius around 1. Zero gives unit weights and `null` disables range clipping unless explicit bounds are set. |
| `clip_high_only` | `true` | Set the lower bound to 1. When false, use `max(0, 1 - clip_range)`. |
| `clip_low` | `null` | Override the lower influence bound with a non-negative value. |
| `clip_high` | `null` | Override the upper influence bound, normally `1 + clip_range`. |
| `safety_threshold` | `2.0` | Trigger the negative-advantage clamp above this IS ratio. Use `null` to disable it. |
| `safety_min_weight` | `0.8` | Minimum weight when the safety clamp triggers, between 0 and 1. |
| `dual_clip_participation_mask` | `true` | Exclude contributions with IS ratio above the actor's `clip_ratio_c` from Future-KL. |
| `use_dual_clip` | `true` | Apply the PPO dual clip for negative advantages independently of the participation mask. |
| `max_future_kl` | `20.0` | Bound the magnitude of the scaled sum before exponentiation. A dtype-specific ceiling also limits positive values. |
| `chunk_size` | `128` | Positive block width for the linear-time scan. The discount continues across block boundaries. |
| `kl_estimator` | `k1` | Use the signed log ratio by default. The optional `k2` and `k3` use `0.5 * d**2` and `expm1(-d) + d`, respectively, with the log ratio `d` clamped to ±20. |

W&B and console logs include the standard PPO metrics `actor/pg_clipfrac`, `actor/ppo_kl` and `actor/pg_clipfrac_lower`. FIPO also reports four metrics over active tokens.

- `actor/fipo_future_kl_mean` measures the mean discounted sum before scaling.
- `actor/fipo_influence_weight_mean` measures the mean final weight after clipping and safety checks.
- `actor/fipo_safety_keep_ratio` gives the fraction of tokens that did not trigger the safety clamp.
- `actor/fipo_clipfrac` gives the fraction whose raw weights hit a range limit before the safety check.

### Maximum PPO update times

In extreme cases, trace aggregation may produce too many training samples from one collected batch, which can increase the number of PPO updates and affect training stability. `agentlightning.max_ppo_update_times` limits the maximum number of PPO mini-batch updates performed for one batch.

The default value is `null`, which applies no explicit update cap. In this case, the trainer uses all complete PPO mini-batches collected for the step; only samples that do not fill a complete mini-batch are dropped for alignment.

For additional training stability, we recommend setting it to `2`. Samples beyond this limit are dropped before the policy update. The number of samples dropped for mini-batch alignment or this update cap is reported in W&B through `training/n_sample_dropped/same_reward` and `training/n_sample_dropped/random`.

## Asynchronous training

Agent Lightning supports collocated asynchronous rollout collection through `agentlightning.async_rollout`. For configuration, behavior, and constraints, see [Asynchronous Training](35-asynchronous-training.md).
