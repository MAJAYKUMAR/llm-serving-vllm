# llm-serving-vllm

[![CI](https://github.com/MAJAYKUMAR/llm-serving-vllm/actions/workflows/ci.yml/badge.svg)](https://github.com/MAJAYKUMAR/llm-serving-vllm/actions/workflows/ci.yml)

Production-style LLM inference service: **FastAPI + vLLM**, packaged with
Docker and Kubernetes manifests and instrumented with Prometheus metrics.

It serves a small open instruction model
([Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct))
through a clean HTTP API, with token streaming over Server-Sent Events
and an OpenAI-compatible chat completions endpoint. Swap `MODEL_NAME`
for any vLLM-supported model.

## Why

Running an LLM in production is mostly not about the model — it is about
the serving layer around it: request validation, health/readiness probes,
latency and token metrics, resource limits, and a repeatable deploy.
This repo is a minimal, working example of that layer.

## Architecture

Layered, so each concern can change independently:

```
app/
  main.py                  composition root: builds the app, wires layers,
                           registers error handlers (thin, no logic)
  __main__.py              `python -m app` entrypoint
  api/                     HTTP only: routes + Pydantic schemas
    routes.py              /generate, /generate/stream, /v1/chat/completions,
                           /v1/models, /health, /metrics, /
    schemas.py             GenerateRequest/Response, HealthResponse,
                           ErrorResponse
  services/                business logic (no FastAPI, no vLLM)
    generation.py          GenerationService: defaults, timing, metrics,
                           logging, error translation
  core/                    innermost layer, no external dependencies
    config.py              Settings from env vars (MODEL_NAME, HOST, PORT,
                           MAX_TOKENS, MAX_TOKENS_LIMIT,
                           MAX_CONCURRENT_REQUESTS, MAX_PROMPT_CHARS,
                           LOG_LEVEL, LOAD_MODEL_ON_STARTUP)
    logging.py             structured key=value log lines
    errors.py              ModelNotLoadedError (503), ServerBusyError (503),
                           GenerationError (500)
    metrics.py             Prometheus counters/histogram
  infrastructure/          adapters to outside systems
    vllm_engine.py         ModelEngine: lazy vLLM import, plain-dataclass
                           results

                  +------------------+
  curl / client   |   FastAPI app    |
  ───────────────▶|  app/main.py     |
                  |  /generate       |──▶ GenerationService ──▶ vLLM engine
                  |  /health         |    (lazy-loaded)
                  |  /metrics        |    Qwen2.5-0.5B-Instruct
                  +--------+---------+
                           | Prometheus scrape
                           ▼
                    llm_requests_total
                    llm_generation_latency_seconds
                    llm_ttft_seconds
                    llm_tokens_generated_total
```

- **Lazy vLLM import** — `app/infrastructure/vllm_engine.py` imports vLLM
  only when the model is loaded, so the API (health, metrics, validation)
  can be tested on a CPU-only machine with the light dependencies.
- **Error handling** — a missing model returns `503` and a generation
  failure returns `500`, both as a clean
  `{"error": {"code": ..., "message": ...}}` body; tracebacks never leak
  to clients. Startup model-load failure leaves the service up in a
  degraded state instead of crashing it.
- **Structured logging** — one `key=value` line per event
  (`ts=... level=INFO logger=... msg=...`), level via `LOG_LEVEL`.
- **Metrics** — request counts, generation latency histogram, and tokens
  generated, exposed on `/metrics` for Prometheus.
- **Kubernetes** — `k8s/` has a Deployment (health/readiness probes,
  CPU/memory requests and limits, GPU request commented as optional)
  and a ClusterIP Service.

## Quickstart (CPU-only, no model)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
uvicorn app.main:app --reload
```

`/health` reports `degraded` and `/generate` returns `503` until a model
is loaded — that is the intended behaviour without a GPU/vLLM.

## Run with a model (GPU)

```bash
pip install -r requirements.txt
LOAD_MODEL_ON_STARTUP=1 uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Or pick a different model:

```bash
MODEL_NAME=Qwen/Qwen2.5-7B-Instruct LOAD_MODEL_ON_STARTUP=1 \
  uvicorn app.main:app --host 0.0.0.0 --port 8000
```

## Example

```bash
curl -s http://localhost:8000/health
# {"status":"ok","model":"Qwen/Qwen2.5-0.5B-Instruct","model_loaded":true}

curl -s -X POST http://localhost:8000/generate \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"Explain what a transformer model is in one sentence.","max_tokens":64,"temperature":0.7}'
# {
#   "text": "A transformer model is a neural network architecture that ...",
#   "model": "Qwen/Qwen2.5-0.5B-Instruct",
#   "prompt_tokens": 14,
#   "generated_tokens": 38,
#   "latency_seconds": 0.421
# }

curl -s http://localhost:8000/metrics | grep llm_requests_total
```

`/generate` enforces two request limits: the prompt is capped at
`MAX_PROMPT_CHARS` characters (default 4096) and `max_tokens` at
`MAX_TOKENS_LIMIT` (default 1024). Oversize values are rejected with
a `422` and a plain error message instead of failing inside the model.
Concurrent generations are capped at `MAX_CONCURRENT_REQUESTS`
(default 8); when every slot is busy the service answers `503` with
error code `server_busy`. Every response carries an `X-Request-ID`
header (echoed when the client sends one) for tracing a request
through the logs.

## Streaming

```bash
curl -N -X POST http://localhost:8000/generate/stream \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"Explain continuous batching.","max_tokens":128}'
# data: {"text": "Continuous"}
# data: {"text": " batching"}
# ...
# data: [DONE]
```

Streaming runs on vLLM's async engine; the plain `/generate` endpoint
collects the same stream, so there is one engine and one copy of the
model in GPU memory.

## OpenAI-compatible endpoint

`POST /v1/chat/completions` accepts the usual OpenAI request shape
(`messages`, `max_tokens`, `temperature`, `top_p`, `stream`) and
returns `chat.completion` / `chat.completion.chunk` payloads, so
existing OpenAI clients can point at this service. `GET /v1/models`
lists the served model. Messages are flattened to a plain prompt — no
chat template is applied.

## Benchmark

```bash
python scripts/benchmark.py --url http://localhost:8000 \
    --requests 50 --concurrency 5 --max-tokens 128
```

Reports time-to-first-token (p50/p95), total latency, request
throughput, and approximate output tokens/sec. Run it against a
GPU-backed server; numbers from a CPU-only or stub setup say nothing
about the model.

## Monitoring

`monitoring/grafana-dashboard.json` is an importable Grafana dashboard
(request rate by status, generation latency p95, time-to-first-token
p95, output tokens/sec) over the Prometheus metrics on `/metrics`.

## Docker

Multi-stage build (builder venv -> slim non-root runtime with a
healthcheck):

```bash
docker build -t llm-serving-vllm:latest .
docker run --gpus all -p 8000:8000 llm-serving-vllm:latest
```

For a GPU image, swap the runtime base for a CUDA image (see the
comment in `Dockerfile`); the builder stage stays the same.

## Kubernetes

Raw manifests (Deployment with startup/readiness/liveness probes,
non-root security context, ConfigMap-driven config, ClusterIP Service):

```bash
kubectl apply -f k8s/
kubectl port-forward svc/llm-serving 8000:80
```

Or Helm, which adds optional HPA and Prometheus ServiceMonitor:

```bash
helm install llm-serving ./helm/llm-serving-vllm \
  --set model.name=Qwen/Qwen2.5-7B-Instruct \
  --set gpu.count=1 \
  --set serviceMonitor.enabled=true
```

## CI/CD

GitHub Actions runs lint + tests and builds the Docker image on every
push and PR. Pushing a `v*` tag publishes the image to GHCR
(`ghcr.io/majaykumar/llm-serving-vllm`) with semver + `latest` tags.

## Observability

- **Logging** — structured `key=value` lines, one event per line, with
  an `X-Request-ID` on every request (echoed or generated) so a slow
  request can be traced end to end.
- **Metrics** — Prometheus on `/metrics`: request counts by
  endpoint/status, generation latency and time-to-first-token
  histograms, tokens generated. Grafana dashboard in `monitoring/`.

## Load test

```bash
python scripts/load_test.py --url http://localhost:8000 --requests 50 --concurrency 5
# requests:     50
# concurrency:  5
# status codes: {200: 50}
# throughput:   12.34 req/s
# latency p50:  0.401s
# latency p90:  0.512s
# latency p99:  0.640s
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

The tests run against the light dependencies only — no vLLM, no GPU —
and assert the no-model behaviour (`/health` degraded, `/generate` 503
with a clean error body), plus config-from-env and the service layer
against a stub engine. Lint with `ruff check .`.



Alert rules live in `monitoring/alert-rules.yaml` (error rate, p95
latency, service down) and ship as a PrometheusRule for the
Prometheus Operator (`k8s/prometheusrule.yaml`, or Helm
`prometheusRule.enabled=true`). Set `OTEL_EXPORTER_OTLP_ENDPOINT`
to enable OpenTelemetry tracing to an OTLP collector; without it,
tracing is off and request IDs in logs are the correlation key.

## Security

Set `API_KEYS` (comma-separated) to require an `X-API-Key` header or
`Authorization: Bearer <key>` on the generation endpoints; `/health`
and `/metrics` stay open for probes and scraping. Without `API_KEYS`
auth is disabled and the service logs a warning at startup — fine
locally, never for a public deployment. In Kubernetes, keys come from
a Secret (`k8s/secret.example.yaml`, or Helm `apiKeysSecret`), never
from git.

Per-client rate limiting (token bucket, by API key or IP) defaults to
60 requests/minute via `RATE_LIMIT_PER_MINUTE`; excess requests get
`429` with `Retry-After`.

`k8s/ingress.yaml` (or Helm `ingress.enabled=true`) exposes the
service over HTTPS with cert-manager-issued certificates.

## License

MIT — see [LICENSE](LICENSE).
