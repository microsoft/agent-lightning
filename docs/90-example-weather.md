# Agentic weather aggregation

This sample is a model/tool **feedback loop**, not a one-shot model call. It
fetches monthly weather observations, validates an aggregate, returns errors to
the model, and requires an explicit verified finish. It works through Agent
Lightning's gateway or a local OpenAI-compatible endpoint.

| Direction | Tool result | Completion checks |
| --- | --- | --- |
| Temperature | Unweighted mean of observed monthly means, `degC` | Exact coverage at least the task threshold; missing months reported |
| Precipitation | Total of monthly precipitation, `mm` | All requested months present; no imputation or partial-total success |
| Multiple stations | Separate aggregate for each station | Every requested station passes; no pooling across stations |

The task fixes stations, month-start bounds, parameter, and minimum coverage.
The model cannot change these or submit a fabricated numeric answer. Tools,
not the model's text, determine the final values. The temperature aggregate is
not a day-weighted annual meteorological mean.

## Run with a local model

From the repository root, install the existing development extras
(`pip install -e ".[dev]"`). Configure a running OpenAI-compatible endpoint with
a loaded model; do not use the example model name unless it is available.

```powershell
$env:OPENAI_BASE_URL = "http://localhost:11434/v1"
$env:OPENAI_API_KEY = "local"
$env:WEATHER_MODEL = "your-loaded-model"
$env:WEATHER_STATIONS = "72503"
$env:WEATHER_START = "2024-01-01"
$env:WEATHER_END = "2024-12-01"
$env:WEATHER_PARAMETER = "temp"
python -m examples.weather.weather_agent
```

| Setting | Default / requirement |
| --- | --- |
| `WEATHER_STATIONS` | Required; one to five comma-separated five-digit station IDs |
| `WEATHER_START`, `WEATHER_END` | Required inclusive month-start dates; at most 120 months |
| `WEATHER_PARAMETER` | Required `temp` or `prcp` |
| `WEATHER_MIN_COVERAGE` | `0.9`; finite number in `(0, 1]`; precipitation always requires `1.0` |
| `WEATHER_MAX_TURNS` | `8`; allowed range `1` through `8` |

Each turn is one model call followed by at most one action:

```json
{"action":"fetch"}
{"action":"aggregate","operation":"mean"}
{"action":"finish"}
```

For precipitation, use `operation: "sum"`. Tool results and explicit errors are
appended to the model's conversation, so it can correct an invalid operation,
retry a failed download, or recover from finishing too early. Successful
downloads are reused; retries cannot invent missing months. Unavailable
observations may make the fixed task impossible, which must be reported as
failure rather than changing the request.

The loop has a 300-second total deadline, at most eight model calls, no hidden
model retries, and bounded downloads/decompression. It prints a JSON transcript
and result. Exhaustion/timeout have empty results and a nonzero CLI exit code.
Unexpected model-service errors propagate explicitly; they are not converted to
success.

## Agent Lightning integration

Use the local-runner agent class:

```yaml
agentlightning:
  local:
    agent_class: examples.weather.weather_agent:WeatherAgent
    env_map:
      WEATHER_STATIONS: input.stations
      WEATHER_START: input.start
      WEATHER_END: input.end
      WEATHER_PARAMETER: input.parameter
```

Task fields should be strings, for example
`{"stations":"72503","start":"2024-01-01","end":"2024-12-01","parameter":"temp"}`.
The runner injects `AGL_OPENAI_BASE_URL`, `AGL_KEY`, and `AGL_EVENT_URL`, following
the other local-runner examples. Model calls use `model="auto"` through the
gateway. The agent posts reward `1.0` only after a verified aggregate and
explicit finish, otherwise `0.0` on exhaustion/timeout. Reward submission errors
propagate. This is a task-completion signal, not forecasting accuracy.

## Tests and data

```sh
python -m pytest tests/examples/test_weather_agent.py -q
```

Tests use scripted model responses and controlled CSV fixtures to verify the
actual feedback loop, exact coverage thresholds, precipitation conservation,
station isolation, retries, and cancellation. Scripted tests are **not**
live-model performance evidence.

The download tool uses [Meteostat](https://meteostat.net)'s public monthly bulk
files and records each file's URL and SHA256. Weather data is subject to
[Meteostat's licensing terms](https://dev.meteostat.net/terms.html), including
CC BY-NC 4.0 for the bulk data; check suitability before commercial use.
No downloaded weather data is included in the source. The sample does not
forecast, train a model, run arbitrary code, or claim hosted-service/GPU performance.
