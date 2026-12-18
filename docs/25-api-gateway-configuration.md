# API Gateway Configuration

Start the API Gateway with `agl-server`. It uses Hydra configuration, and the complete default configuration is located at `agentlightning/config/server.yaml`:

```yaml
host: 0.0.0.0
port: 8080
key: ""
default_proxy:
  model_name: "Qwen/Qwen2.5-7B-Instruct"
  include_log_probs: true
  train:
    temperature: 1
  val:
    temperature: 0.7
```

## Override configuration

Override any setting with a Hydra command-line argument when starting the server. For example:

```bash
agl-server \
  host=0.0.0.0 \
  port=8080 \
  key="$AGL_KEY" \
  default_proxy.model_name=Qwen/Qwen3-8B
```

## Top-level settings

| Key | Default | Description |
|---|---:|---|
| `host` | `0.0.0.0` | Uvicorn bind address. |
| `port` | `8080` | Uvicorn listen port. |
| `key` | `""` | Bearer key for API and proxy routes. Empty disables authentication and logs a warning. |

Use the same non-empty key in the trainer and Controller.

## Proxy settings

| Key | Default | Description |
|---|---:|---|
| `default_proxy.model_name` | `Qwen/Qwen2.5-7B-Instruct` | Registered model name selected for forwarded requests. |
| `default_proxy.log_request_metrics` | `false` | Emit metadata-only start and finish records through the server's structured logger. |
| `default_proxy.include_log_probs` | `true` | Ask the train backend for chosen-token log probabilities and token IDs. |
| `default_proxy.train.temperature` | `1` | Temperature forced for training rollouts. |
| `default_proxy.val.temperature` | `0.7` | Temperature forced for validation rollouts. |

`default_proxy.model_name` must match the model configured in `verl` at `actor_rollout_ref.model.path`:

```text
server default_proxy.model_name
          = trainer actor_rollout_ref.model.path
```

A mismatch produces a “model not found” error even if the vLLM endpoint itself is healthy.

The train and validation temperatures configured here are the values actually used for model requests. Note that `verl` has similar temperature settings, but those values are not used for proxied requests because the proxy replaces them automatically.

We recommend keeping `default_proxy.include_log_probs: true`. This records rollout log probabilities and allows `verl` to report rollout-correction metrics. Some rollout-correction features also require these log probabilities.

## Client disconnects

When an agent disconnects during a model request, the gateway cancels its upstream request and any pending retry, then releases the request's in-flight slot. An interrupted request does not produce a successful model-request event. Requests that finish before the disconnect is observed retain their recorded result.

Pausing the gateway still allows connected agents' in-flight requests to finish normally before a model update.

## Operation metrics

Enable `default_proxy.log_request_metrics=true` to display the selected model when
each accepted, non-streaming model request starts and its outcome when it finishes.
The paired structured log records share an `operation_id` and contain rollout and
attempt IDs, model name/version, status, HTTP status, retry count, elapsed
`duration_ms`, and backend-reported prompt/completion token counts. Duration includes
upstream retries and response processing; it is not model compute time.
Unreported usage and retry counts on transport failures remain null, not zero.
Cancellation is recorded as `cancelled` and still propagates normally. Paused or
unsupported streaming requests do not start a model operation.

Use your existing log sink to retain these records locally for later run comparisons.
For example, in PowerShell:

```powershell
agl-server default_proxy.log_request_metrics=true *> model-operations.log
```

The new records exclude prompts, outputs, endpoint URLs, and arbitrary usage fields.
Existing training events still contain request/response bodies, and other server
logs may contain endpoint URLs; enabling this option does not redact those paths.
The gateway does not infer whether a registered backend is local or cloud-hosted,
make comparison-model calls, estimate API or electricity costs, or report
first-token/per-token timing: streaming is unsupported. Configure a local backend
when local-only inference is required. Do not interpret missing cost data as free
inference or a measured saving.
