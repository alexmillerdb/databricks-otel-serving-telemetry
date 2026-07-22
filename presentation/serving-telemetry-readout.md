---
marp: true
theme: default
paginate: true
title: Real-time serving telemetry for traditional ML on Databricks
---

# Real-time serving telemetry for traditional ML on Databricks

### A readout: what we built, how, and what it proved

Traditional-ML serving endpoints (scikit-learn / pyfunc) can get a **GA, seconds-latency,
Unity Catalog–governed logging path** — spans, metrics, logs, and the request/response
payload land in UC **within seconds**, queryable in plain SQL, correlated, with **no
third-party APM**.

<!-- Neutral readout tone. Numbers trace to docs/FINDINGS.md (live-verified, AWS). See final slide. -->

---

## TL;DR — what we proved

- **Seconds-fresh, in Unity Catalog.** Spans / metrics / logs land in governed Delta tables
  in **~19–25s** (verified live) — no external log store to stitch together.
- **Logging is ~free at real volume.** At a realistic **~0.2–50 QPS** point, the OTel path
  adds **single-digit-to-~20ms** P50 over a no-logging baseline, with **zero errors**.
- **Correlated by design.** Every log record carries its span's `trace_id`/`span_id` — pivot
  from a slow request straight to its own log lines.
- **Health without a third-party APM.** The `/metrics` OpenMetrics API surfaces CPU%, memory%,
  latency, request/error counts at **~1-min** resolution.

---

## The problem

Traditional-ML serving is usually a **black box**:

- No governed spans / metrics / logs where your data already lives.
- Observability means **bolting on an external APM** and stitching logs, traces, and metrics
  together across systems.
- Latency and health data live outside Unity Catalog governance — hard to query, hard to join
  to the rest of the lakehouse.

**The question we set out to answer:** can a plain scikit-learn endpoint emit rich, correlated,
governed telemetry — in seconds — without adding a proprietary agent and without measurably
slowing inference?

---

## OpenTelemetry, in one slide

**OpenTelemetry (OTel)** is the vendor-neutral, open standard for application telemetry —
one instrumentation API for **three signals**:

| Signal | What it is | Here |
|---|---|---|
| **Traces / spans** | Timed units of work, with attributes | one `predict` span per request |
| **Metrics** | Counters & histograms | `prediction_count`, `predict_latency_ms` |
| **Logs** | Structured event records | one record per prediction row |

**How it flows:** your code → OTel **SDK** → an **exporter** (OTLP protocol) → a backend.
Because it's a standard, the *same* instrumentation can target any OTel-compatible backend.

---

## Why OTel matters here

- **One standard, no proprietary agent.** Instrument once with the open SDK — nothing
  vendor-locked on the hot path.
- **Exported straight into Unity Catalog.** The Databricks serving runtime routes OTel data
  into governed Delta tables — telemetry lives *with* your data, under UC governance.
- **Correlated.** Traces, metrics, and logs share IDs, so they join instead of sitting in
  three disconnected systems.
- **Queryable in plain SQL.** No new query language, no separate observability UI required —
  it's just tables.

---

## Architecture — the controlled A vs B experiment

```
                ┌──────────────────────────────────────────────┐
                │  Unity Catalog (governed)                     │
                │  • feature tables (offline)                   │
                │  • <prefix>_otel_logs / _spans / _metrics     │ ← Endpoint B (seconds-fresh)
                │  • <prefix>_payload (audit, ~15–20 min)       │
                └──────────────────────────────────────────────┘
                        ▲                    ▲
        OTel /          │                    │ OpenMetrics /metrics API
        telemetry_config│                    │ (near-real-time health)
        (seconds)       │                    │
   ┌──────────────┐   ┌──────────────┐        │
   │ Endpoint A   │   │ Endpoint B   │────────┘
   │ pyfunc,      │   │ pyfunc +     │
   │ NO logging   │   │ OTel → UC    │   both serve the SAME model version
   └──────────────┘   └──────────────┘
```

**Same artifact** (`rf_risk_serving@prod`), served two ways — they differ *only* in logging
config, so any latency delta is the **logging path alone**.

---

## The three telemetry surfaces (don't conflate them)

| Surface | Table(s) | Enabled by | Freshness |
|---|---|---|---|
| **OTel spans + metrics** | `_otel_spans`, `_otel_metrics` | endpoint `telemetry_config` | **seconds** |
| **OTel logs** | `_otel_logs` | endpoint `telemetry_config` | **seconds** |
| **Request/response payload** | in `_otel_logs` (secs) + managed `_payload` (~15–20 min) | `ai_gateway.inference_table_config` at create | seconds / ~15–20 min |
| **Health metrics** | none — OpenMetrics API | always on | **~1-min** |

The **seconds-fresh `_otel_*` trio** is the analytics headline. The raw payload is a separate
concern (audit / replay).

---

## What Endpoint B emits

The **one servable pyfunc** is served unmodified by every endpoint; only config differs. On B
it emits:

- **`_otel_spans`** — one `predict` span per request: `predict_ms`, `row_count`, `variant`,
  `status.code` (ERROR on failure), plus `model_version` / `endpoint` from the OTel Resource.
- **`_otel_logs`** — one structured record per prediction row (`entity_id`, `prediction`,
  `predict_ms`), **carrying the span's `trace_id`/`span_id`** so logs join to spans. Also holds
  the runtime-written payload envelopes.
- **`_otel_metrics`** — a `prediction_count` counter and a `predict_latency_ms` **histogram**
  (P50/P99 without scanning spans).

---

## How it's done (1) — the instrumented pyfunc

One artifact, config-gated per variant. Providers built explicitly; exporters gated on
`OTEL_EXPORT_ENABLED` so the **A→B delta is the export cost only**:

```python
_resource = Resource.create({
    "service.name": "rf_risk_serving",
    "model_version": os.environ.get("MODEL_VERSION", "unset"),
    "endpoint": os.environ.get("OTEL_DEMO_ENDPOINT", "unset"),
})
_tracer_provider = TracerProvider(resource=_resource)
if _otlp_enabled:                       # only Variant B attaches the exporter
    _tracer_provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
# bind from OUR provider, not the global get_tracer (avoids losing the race to MLflow)
_tracer = _tracer_provider.get_tracer(__name__)
```

<!-- src/otel_demo/serving_model.py:96-132 -->

---

## How it's done (1, cont.) — span + metrics + correlated logs

```python
with _tracer.start_as_current_span("predict") as span:
    span.set_attribute("variant", self.variant)
    span.set_attribute("row_count", len(model_input))
    proba = self.base.predict_proba(model_input[FEATURE_COLS])[:, 1]
    span.set_attribute("predict_ms", predict_ms)

    _prediction_counter.add(len(model_input), {"variant": self.variant})
    _predict_latency.record(predict_ms, {"variant": self.variant})

    for entity_id, p in zip(ids, proba):        # one structured log per row
        _logger.info("prediction", extra={
            "entity_id": entity_id, "prediction": float(p), "predict_ms": predict_ms})
```

An OTel **`LoggingHandler`** on the root logger makes each `_logger.info(...)` inside the span
carry its `trace_id`/`span_id` — that's what makes logs **join-able** to spans.

<!-- src/otel_demo/serving_model.py:173, 202-237 -->

---

## How it's done (2) — wiring the endpoint

Both telemetry surfaces in a **single create — one config version, one deploy**:

```python
body = {
  "name": name,
  "config": { "served_entities": [...], "traffic_config": {...} },
  "telemetry_config": {                        # REST-only shape; typed SDK ignores it
    "table_names": {
      "logs_table":    cfg.table(f"{name}_otel_logs"),
      "metrics_table": cfg.table(f"{name}_otel_metrics"),
      "traces_table":  cfg.table(f"{name}_otel_spans"),
    }},
  "ai_gateway": { "inference_table_config": { "enabled": True, ... } },  # _payload audit
}
w.api_client.do("POST", "/api/2.0/serving-endpoints", body=body)
```

Env vars flip B on: `OTEL_EXPORT_ENABLED=true`, `MODEL_VERSION`, `OTEL_DEMO_ENDPOINT`.

<!-- src/otel_demo/serving.py:126-206 -->

---

## Methodology — a clean, controlled comparison

- **Same artifact, same payload.** A and B serve the *identical* model version; the load test
  fires the *identical* request (10 rows, fixed seed) at both → the A↔B delta is the **logging
  path only**, never a model or payload difference.
- **A = baseline control** (no export), **B = OTel → UC**.
- **Load profile:** baseline **~2 QPS** (a typical ~16–20K req/day operating point), then a ramp
  **10 → 50 → 100 → 200 QPS**. Latency measured **client-side** (most honest).
- **Freshness-under-load probe:** timestamp `t0`, fire a tagged burst, poll each `_otel_*` table
  until rows appear — report seconds-to-visible.
- **Caveat, stated up front:** scale-to-zero is **ON** (a cost trade-off), so endpoints are
  **warmed** and cold starts excluded before measuring.

---

## Results — freshness

Rows visible in Unity Catalog, verified live (including under a load ramp):

| Table | Seconds to first row |
|---|---|
| `_otel_logs` | **~19–21s** |
| `_otel_spans` | **~21–23s** |
| `_otel_metrics` | **~22–25s** |
| payload envelopes in `_otel_logs` | **~0s lag** |

**Seconds-fresh, governed, queryable immediately** — no external store, no batch window.

---

## Results — logging overhead

- **A vs B, P50:** **~5–19 ms** at ≤50 QPS.
- **Zero errors** across **~17k requests**.
- **Effectively free** at a realistic operating point.

> High-QPS steps (100+ QPS) are noisier here — a **scale-to-zero artifact** (replicas recycle
> mid-step), *not* logging overhead. Disable scale-to-zero for clean high-QPS numbers.

The export path is off the hot path: a failed export never turns into a 5xx.

---

## Results — correlation & analytics (the centerpiece)

"Here's a slow request — and here are the **exact log lines** it emitted." One SQL join:

```sql
WITH slow AS (
  SELECT trace_id, span_id, attributes:predict_ms::double AS predict_ms
  FROM <spans> WHERE name = 'predict' ORDER BY predict_ms DESC LIMIT 5
)
SELECT s.predict_ms, s.trace_id, l.log_lines, l.max_pred
FROM slow s
LEFT JOIN (SELECT trace_id, span_id, count(*) AS log_lines, ...
           FROM <logs> WHERE trace_id IS NOT NULL GROUP BY trace_id, span_id) l
  USING (trace_id, span_id)
```

Same tables answer the rest of the menu: **P50/P99 latency, throughput, error rate**
(`status.code`), and the **raw payload audit** — all seconds-fresh. *Data is fresh* becomes
*data answers questions.*

<!-- notebooks/07_telemetry_analytics.py:230-250 -->

---

## Results — health without an APM

`GET /api/2.0/serving-endpoints/<name>/metrics` → OpenMetrics text, **~1-min** sampling,
**independent of UC table ingestion**:

- `cpu_usage_percentage`, `mem_usage_percentage`
- `request_count_total`, `request_4xx/5xx_count_total`
- `provisioned_concurrent_requests_total`, `request_latency_ms` histogram

**Two caveats:** the `/metrics` latency histogram's smallest bucket is 0–2000 ms (can't resolve
sub-second percentiles — use the span `predict_ms` / `predict_latency_ms` histogram for real
P50/P99); memory is a **% averaged across replicas**, not absolute GB.

---

## Lessons learned (the gotchas worth knowing)

- **`telemetry_config.table_names` is REST-only.** The typed SDK silently ignores it — POST the
  raw body with `telemetry_config` as a top-level sibling to `config`.
- **Correlation needs an OTel `LoggingHandler`** — not just `setLevel(INFO)`. Stderr capture
  alone gives logs with NULL `trace_id`. This was the **single biggest usability upgrade**.
- **Bind tracer/meter from your *own* providers**, not the global `get_tracer`/`get_meter` —
  otherwise another import (e.g. MLflow) that set a provider first steals your exporters.
- **Seconds-fresh payload in `_otel_logs` needs `ai_gateway` enabled *at create time*** —
  `telemetry_config` alone doesn't produce it, and enabling it post-create doesn't back-fill.

---

## Takeaways — what this proves

For **traditional ML** (scikit-learn / pyfunc), today:

- **GA** logging path, **seconds-fresh** into **Unity Catalog** (governed).
- Spans + metrics + **correlated** logs + payload — **queryable in plain SQL**.
- **~Free** at realistic volume, with **zero errors** observed.
- **Health without a third-party APM.**

One instrumented artifact; the endpoint config — not the code — decides what's logged.

---

## Appendix A — Variant C (optional): Lakebase sink

Not part of the default demo (code is included). Reach for it **only** when you need:

- **Immediate transactional read-back** — query the row the instant it's written (OLTP
  semantics Delta can't give), or
- a path when the seconds-fresh UC route is unavailable in your environment.

Same pyfunc, gated by `LOG_SINK=lakebase` → writes each request to a pooled `serving_logs`
table. **#1 caveat:** pool the connection on the driver — cold TLS/auth dwarfs the insert cost.

---

## Appendix B — How to reproduce it

| Notebook | Purpose |
|---|---|
| `00_env_check` | verify auth / Spark / UC from IDE and in-workspace |
| `01_train_register` | train a RandomForest, register to UC |
| `02_feature_store_lakebase` | feature table + Lakebase online store (+ optional sink) |
| `03_serving_model` | the one instrumented pyfunc all endpoints share |
| `03b_local_otel_loop` | fast local check of telemetry shape/correlation (no cloud) |
| `04_endpoint_a` / `05_endpoint_b` | Endpoint A (baseline) / B (OTel → UC) + freshness probe |
| `07_telemetry_analytics` | latency, throughput, error rate, correlation, health |
| `08_load_test` | A-vs-B overhead ramp + freshness-under-load |

`uv sync` → set `.env` → run in order (IDE, workspace, or as bundle jobs).

---

## Appendix C — Sources & caveats

- All latency / freshness / overhead numbers trace to **`docs/FINDINGS.md`**, verified live on
  a Databricks serving endpoint (AWS).
- **Product-claim discipline:** GA-status, freshness, and serving-limit claims should be
  **re-verified against current Databricks docs before external use**. Citation list is in
  `docs/FINDINGS.md`.
- Key limits to note when quoting numbers externally: the OTel-to-UC path degrades **>2500 QPS**
  (single-AZ, at-least-once → possible duplicate rows); **200 QPS** is the non-route-optimized
  workspace recommendation.

---

# Questions?

**Bottom line:** traditional-ML endpoints get **seconds-fresh, governed, correlated telemetry
in Unity Catalog — effectively free, no third-party APM.**
