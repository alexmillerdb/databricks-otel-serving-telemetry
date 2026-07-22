# Findings — how the telemetry path works, gotchas, and results

Technical notes from building the demo. Everything here was verified live on a Databricks
serving endpoint (AWS). Re-verify product claims against current docs before external use
(citations at the bottom).

## The three telemetry surfaces (don't conflate them)

| Surface | Table(s) | Enabled by | Freshness | Needs model instrumentation? |
|---|---|---|---|---|
| **OTel spans + metrics** | `<prefix>_otel_spans`, `_otel_metrics` | endpoint `telemetry_config` | **seconds** | **Yes** — explicit OpenTelemetry SDK in the pyfunc |
| **OTel logs** | `<prefix>_otel_logs` | endpoint `telemetry_config` | **seconds** | logs the pyfunc emits (see the LoggingHandler note) |
| **Request/response payload** | in `_otel_logs` (seconds) **and** the managed `<prefix>_payload` table (~15–20 min) | `ai_gateway.inference_table_config` **at create time** | seconds (in logs) / ~15–20 min (managed table) | No — the runtime writes it |
| **Health metrics** | none (OpenMetrics API) | always on | ~1-min | No |

The **seconds-fresh analytics story rides on the `_otel_*` trio**. The raw payload is a separate
concern (audit/replay), covered below.

## Endpoint B: what the instrumented pyfunc emits

The one servable pyfunc (`src/otel_demo/serving_model.py`) is served unmodified by every endpoint;
only the endpoint config differs, so the A→B latency delta is the logging path alone. On B it emits:

- **`_otel_spans`** — one `predict` span per request, with `attributes:{predict_ms, row_count,
  variant}`, `status.code` (ERROR on failure), and `model_version`/`endpoint` from the OTel Resource.
- **`_otel_logs`** — one structured record per prediction row (`entity_id`, `prediction`,
  `predict_ms` as columnar attributes), **carrying the span's `trace_id`/`span_id`** so logs join to
  spans. Also holds the runtime-written payload envelopes (below).
- **`_otel_metrics`** — a `prediction_count` counter and a `predict_latency_ms` **histogram** (P50/P99
  without scanning spans).

## Gotchas (each cost a build cycle to learn)

1. **`telemetry_config.table_names` is a REST-only shape.** The typed SDK `TelemetryConfig` dataclass
   models only `inference_table_config`, so passing the create-time `telemetry_config=` kwarg is
   silently ignored. POST the raw body via `w.api_client.do("POST", "/api/2.0/serving-endpoints",
   body=…)` with `telemetry_config` as a **top-level sibling** to `config`. See
   `create_endpoint_with_telemetry` in `src/otel_demo/serving.py`.

2. **`_otel_logs` needs an INFO-level log *handler*, not just `setLevel(INFO)`.** Serving configures
   no handler on the root logger, so Python falls back to `logging.lastResort` (hardwired at WARNING),
   which drops INFO before it's captured. `load_context` must ensure an INFO handler exists.

3. **Log↔span correlation requires an OTel `LoggingHandler`.** Stderr capture alone gives logs with
   NULL `trace_id`/`severity` (not join-able). Attaching a `LoggingHandler` (LoggerProvider +
   OTLPLogExporter) makes each record carry its active span's IDs + severity. This is the single
   biggest usability upgrade — it turns disconnected streams into a correlated dataset.

4. **Bind the tracer/meter from your *own* providers, not the global `get_tracer`/`get_meter`.** The
   OTel global provider is set once per process; if another import (e.g. MLflow in the register
   notebook) sets one first, `get_tracer` hands back *its* provider and your spans bypass your
   exporters. Use `your_provider.get_tracer(...)` directly.

5. **Payload in `_otel_logs` requires `ai_gateway` enabled *at create time*.** The runtime writes the
   full request/response envelope into `_otel_logs` **seconds-fresh (verified ~0s lag)** — but only if
   `ai_gateway.inference_table_config` was enabled in the create request. `telemetry_config` alone does
   NOT produce it, and enabling `ai_gateway` *after* create (via `put_ai_gateway`) does NOT back-fill
   the log path. The separate managed `<prefix>_payload` table is the redundant ~15–20 min copy — query
   the seconds-fresh envelopes in `_otel_logs` instead (filter on a `request` key in `body`; the body is
   a VARIANT wrapping a JSON string, so use `parse_json(body::STRING):field`).

6. **Deleting an endpoint does NOT drop its UC telemetry tables.** Recreating with the same prefix then
   fails ("table already exists"), and stale rows pollute a freshness probe. Drop the tables before a
   fresh create (the endpoint notebook does this; it handles the payload object being either a table or
   a view).

7. **`env_pack="databricks_model_serving"`** on `mlflow.register_model` (NOT `log_model`) packs the OTel
   deps for the serving runtime.

8. **`predict_latency_ms` and `prediction_count` are per-worker and cumulative** in `_otel_metrics` —
   aggregate across workers/windows rather than summing raw rows.

## The `/metrics` health surface

`GET /api/2.0/serving-endpoints/<name>/metrics` returns OpenMetrics text (~1-min sampling), independent
of UC table ingestion: `cpu_usage_percentage`, `mem_usage_percentage`, `request_count_total`,
`request_4xx/5xx_count_total`, `provisioned_concurrent_requests_total`, and a `request_latency_ms`
histogram. Two caveats the parser (`parse_metrics`) respects: the latency histogram's smallest bucket is
0–2000 ms, so it **cannot resolve sub-second percentiles** (use client-side timing or the span
`predict_ms` / `predict_latency_ms` histogram for real P50/P99); and memory is a **% averaged across
replicas**, not absolute GB.

## Results (verified live)

- **Freshness:** `_otel_logs` ~19–21s, `_otel_spans` ~21–23s, `_otel_metrics` ~22–25s — including under
  a load ramp. Payload envelopes in `_otel_logs`: ~0s lag.
- **Correlation:** 100+ `_otel_logs` rows with populated `trace_id`; the analytics notebook joins slow
  spans to their own log lines.
- **Logging overhead (A vs B, P50):** ~5–19 ms at ≤50 QPS with zero errors across ~17k requests — i.e.
  effectively free at a realistic operating point.
- **Caveat:** high-QPS steps (100+ QPS) are noisy here because scale-to-zero is ON and recycles replicas
  mid-step (a cold-start artifact, not logging overhead). Disable scale-to-zero for clean high-QPS numbers.

## When Lakebase (Endpoint C) instead of OTel-to-UC

The default recommendation is OTel-to-UC (Endpoint B): it delivers spans, metrics, correlated logs, and
the seconds-fresh payload to UC on its own. A pooled Lakebase sink (code included, endpoint optional) is
the fallback only when you need **immediate transactional read-back** (query the row the instant it's
written, OLTP semantics Delta can't give), or when the seconds-fresh UC path is unavailable in your
environment. If you build it: pool the connection on the driver — cold TLS/auth dwarfs the insert cost.

## Citations to re-verify before external use

- OTel Traces in UC (GA, seconds): `docs.databricks.com/aws/en/mlflow3/genai/tracing/trace-unity-catalog`
- Persist custom model serving data to UC: `.../machine-learning/model-serving/custom-model-serving-uc-logs`
- Metrics export API (OpenMetrics): `.../machine-learning/model-serving/metrics-export-serving-endpoint`
- Monitor & diagnose endpoints (built-in dashboard): `.../machine-learning/model-serving/monitor-diagnose-endpoints`
- Serving limits (payload caps, QPS, request ceiling): `.../machine-learning/model-serving/model-serving-limits`
- Compute types (CPU sizing, per-concurrency memory): `.../machine-learning/model-serving/custom-models`
