# OpenTelemetry, explained — the code behind this demo

A teaching walkthrough of the OpenTelemetry (OTel) instrumentation in this repo, written so
you can confidently explain **what the code does and why**. It maps every concept to real
lines in `src/otel_demo/serving_model.py` (the served model) and `src/otel_demo/local_otel.py`
(the local test harness). For the platform-side gotchas and verified results, see
[`FINDINGS.md`](./FINDINGS.md).

---

## The one big idea first

OpenTelemetry is a **vendor-neutral standard** for emitting three kinds of telemetry — the
"three pillars":

| Signal | Question it answers | In this demo |
|---|---|---|
| **Traces** (spans) | "What happened during this one request, and how long did each step take?" | the `predict` span, `predict_ms` |
| **Metrics** | "Aggregated over many requests — throughput, P50/P99, error rate?" | `prediction_count` counter, `predict_latency_ms` histogram |
| **Logs** | "What did the code say line-by-line, and can I tie each line back to a request?" | one `"prediction"` log per row |

The point of OTel: **your code emits these signals the same way regardless of where they end
up.** You instrument once; a *separate config* decides whether/where the data is shipped. That
separation is the backbone of this entire demo — hold onto it.

---

## The mental model: a 3-stage pipeline

Every one of the three signals flows through the **same shape**. Learn it once and all three
make sense:

```mermaid
flowchart LR
    A["Your code<br/><i>create span /<br/>counter.add /<br/>logger.info</i>"]
    P["Provider<br/><i>the factory</i><br/>(holds the Resource)"]
    PR["Processor<br/><i>when/how it leaves</i><br/>(batch in background)"]
    E["Exporter<br/><i>the transport</i><br/>(OTLP wire / in-memory)"]
    D["Somewhere<br/><i>UC table<br/>or memory (tests)</i>"]

    A --> P --> PR --> E --> D
```

- **Provider** — the factory you ask for a tracer/meter/logger. It also holds the **Resource**
  (the identity card stamped on everything).
- **Processor** — decides *when/how* data leaves (e.g. batch it in the background so it doesn't
  block your request).
- **Exporter** — the *transport*: where the bytes actually go (over the network via OTLP, or
  into an in-memory list for tests).

In `serving_model.py` this pipeline is built **three times** — once per signal — with the same
shape each time (`serving_model.py:108-125`):

```python
_tracer_provider = TracerProvider(resource=_resource)
if _otlp_enabled:
    _tracer_provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
set_tracer_provider(_tracer_provider)
```

Read that as: *"Make a trace factory. **If** exporting is enabled, attach a background batcher
that ships spans over the network. Register it as the process's tracer factory."* The metrics
block (`:113-115`) and logs block (`:122-125`) are the same shape with different nouns.

### The three pipelines, side by side

```mermaid
flowchart TB
    subgraph traces["TRACES"]
        T1["_tracer<br/>start_as_current_span"] --> T2["TracerProvider"] --> T3["BatchSpanProcessor"] --> T4["OTLPSpanExporter"]
    end
    subgraph metrics["METRICS"]
        M1["_meter<br/>counter.add / histogram.record"] --> M2["MeterProvider"] --> M3["PeriodicExportingMetricReader"] --> M4["OTLPMetricExporter"]
    end
    subgraph logs["LOGS"]
        L1["_logger.info<br/>(via LoggingHandler)"] --> L2["LoggerProvider"] --> L3["BatchLogRecordProcessor"] --> L4["OTLPLogExporter"]
    end

    T4 & M4 & L4 -. "only if OTEL_EXPORT_ENABLED" .-> R(("Serving<br/>runtime<br/>OTLP collector"))

    R --> S[("_otel_spans")]
    R --> ME[("_otel_metrics")]
    R --> LO[("_otel_logs")]

    classDef tbl fill:#1b3a5c,stroke:#4a90d9,color:#fff;
    class S,ME,LO tbl;
```

> The dotted arrows are the crux: the exporters attach **only when the gate is on** (Variant B).
> On Variant A the signals are still *created* — they just have nowhere to go.

---

## Critical component #1 — the Resource

`serving_model.py:96-103`

```python
_resource = Resource.create({
    "service.name": "rf_risk_serving",
    "model_version": os.environ.get("MODEL_VERSION", "unset"),
    "endpoint": os.environ.get("OTEL_DEMO_ENDPOINT", "unset"),
})
```

**What it is:** a bag of key/value tags describing *who is emitting* the telemetry. **Every**
span, metric, and log automatically inherits these tags.

**Why it matters:** this is how you later slice dashboards by model version or endpoint
*without* adding those tags to every single call. Set once at startup, stamped on everything.

> 🗣️ *"The Resource is the identity card attached to every signal."*

---

## Critical component #2 — the gate (the heart of the demo)

`serving_model.py:104-106`

```python
_otlp_enabled = os.environ.get("OTEL_EXPORT_ENABLED", "").lower() in ("1", "true", "yes") \
    or bool(os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT"))
```

The exporters attach **only** `if _otlp_enabled`. That single boolean is what separates the two
endpoints:

```mermaid
flowchart TB
    subgraph A["Endpoint A — baseline (control)"]
        AC["Same model code<br/>creates spans, adds counters"] --> AX["❌ no exporters attached<br/><i>signals go nowhere</i>"]
    end
    subgraph B["Endpoint B — OTel → UC"]
        BC["Same model code<br/>creates spans, adds counters"] --> BX["✅ exporters attached<br/><i>OTEL_EXPORT_ENABLED=true</i>"] --> BUC[("seconds-fresh<br/>_otel_* UC tables")]
    end
```

- **Endpoint A (baseline):** env var unset → no exporters. Spans are still *created*, counters
  still *increment* — they just go nowhere.
- **Endpoint B:** notebook `05_endpoint_b.py` sets `OTEL_EXPORT_ENABLED=true` → exporters attach
  → telemetry ships to Unity Catalog.

**Why this is the honest way to measure overhead:** the *exact same model code* runs on A and B.
The in-process instrumentation cost (creating a span, `counter.add`) is identical on both. So a
measured "B is X ms slower than A" is **purely the cost of exporting** — nothing else differs
(`serving_model.py:70-90`).

A subtle correctness point (`:78-81`): on A they *deliberately* don't attach the batch
processor. If they did, spans would pile up in a queue with nowhere to drain and retry threads
would burn CPU on the small container — quietly corrupting the very baseline A exists to
provide.

---

## Critical component #3 — bind from your OWN provider, not the global

`serving_model.py:127-133`

```python
_tracer = _tracer_provider.get_tracer(__name__)   # ← from OUR provider
_meter  = _meter_provider.get_meter(__name__)      # ← NOT the global get_tracer()
```

**The trap:** OTel's global provider can be set **only once per process**. If something else
(MLflow does this) set the global provider *before* this code runs, then the earlier
`set_tracer_provider(...)` silently no-ops, and the usual global `get_tracer()` would hand back
*someone else's* provider — one with no link to your exporters. Your telemetry would vanish.

**The fix:** call `.get_tracer()` directly on the provider object *you built*. Now it doesn't
matter who won the "who sets the global" race — your spans always flow to your exporters.

> 🗣️ *"We keep a direct handle to our own factory instead of trusting the shared global one."*

---

## Critical component #4 — the instruments

`serving_model.py:134-146`

Two metric instruments are created once at startup:

- **Counter** (`prediction_count`) — only goes up. "How many predictions total?" Query it with
  `rate()` over a window to get throughput.
- **Histogram** (`predict_latency_ms`) — records a distribution, giving you **P50 / P99 latency
  directly** in the metrics table without scanning every span. Pairs with the load test (nb 08).

Nuance (`:139-141`, `:214`): both are **per-worker and cumulative** in OTLP. Downstream
analytics (nb 07) therefore *aggregate across workers and time windows* rather than naively
summing raw numbers.

---

## The hot path — `predict()`

`serving_model.py:202-249` — where all three signals actually fire, per request:

```python
with _tracer.start_as_current_span("predict") as span:   # 1. open a span
    span.set_attribute("variant", self.variant)           #    tag it
    span.set_attribute("row_count", len(model_input))
    try:
        t0 = time.perf_counter()
        proba = self.base.predict_proba(...)[:, 1]         #    the actual work
        predict_ms = round((time.perf_counter() - t0) * 1000, 3)
        span.set_attribute("predict_ms", predict_ms)       #    record how long

        _prediction_counter.add(len(model_input), {...})   # 2. metrics
        _predict_latency.record(predict_ms, {...})

        for entity_id, p in zip(ids, proba):               # 3. one structured log per row
            _logger.info("prediction", extra={             #    fields in `extra=`, NOT the message
                "entity_id": entity_id, "prediction": float(p), ...
            })
        return pd.DataFrame({"prediction": proba})
    except Exception as exc:
        span.record_exception(exc)                         # 4. mark the span failed
        span.set_status(Status(StatusCode.ERROR, str(exc)))
        raise
```

The four things to point at:

1. **`start_as_current_span("predict")`** — the `with` block opens the span on entry and
   auto-closes it (with its duration) on exit. `set_attribute` pins searchable facts onto it.

2. **Metrics fire inside the span** — a running total and a latency distribution.

3. **The logs + correlation trick — the sophisticated part.** Two things make it work:
   - Fields go in **`extra={...}`**, *not* baked into the message string. The `LoggingHandler`
     maps them to real **columns** in the logs table (queryable), instead of one opaque blob.
   - Because the log is emitted **inside the `predict` span**, OTel automatically stamps that
     span's `trace_id`/`span_id` onto the log record. That's what lets you **JOIN the logs
     table to the spans table** — "show me the log lines for the slowest trace." Without this,
     logs and traces are two disconnected islands.

4. **Errors are first-class.** On an exception, `set_status(ERROR)` makes error-rate a queryable
   field (`status.code`) in the spans table, then re-raises so the caller still gets its 5xx.

> **Deliberate contrast:** `_sink()` (`:277-283`, Variant C's Lakebase write) records the error
> on the span but **swallows** it — because a logging-sink failure must never take down
> inference. Same tool, opposite decision, by intent.

---

## Critical component #5 — the LoggingHandler bridge

`serving_model.py:152-173`

Python's `logging` module and OpenTelemetry are two separate worlds. `load_context` bridges
them:

```python
root.addHandler(LoggingHandler(level=logging.INFO, logger_provider=_logger_provider))
```

**What it does:** every plain `_logger.info(...)` call now *also* flows into the OTel logs
pipeline — picking up severity **and** the active span's trace IDs on the way. That's the
upgrade over old-style "capture stderr" logging, which carried none of that context. A stderr
fallback is kept too (`:167-172`) as belt-and-suspenders, because the handler path is newer on
the serving runtime.

### How correlation makes tables join-able

```mermaid
flowchart LR
    SP["predict span<br/>trace_id: abc123"]
    LOG["'prediction' log<br/>trace_id: abc123<br/>span_id: ...<br/>entity_id, prediction"]
    SP -. "log emitted<br/>inside the span<br/>inherits trace_id" .-> LOG

    SP --> SPT[("_otel_spans")]
    LOG --> LOT[("_otel_logs")]
    SPT <-. "JOIN ON trace_id" .-> LOT
```

---

## How the endpoint flips it on

`notebooks/05_endpoint_b.py`

Two **independent** switches make Variant B real — worth being crisp that they're separate:

1. **`OTEL_EXPORT_ENABLED=true`** (`nb 05:184`) → attaches the pyfunc's exporters (the **code**
   half).
2. **`telemetry_config.table_names`** at endpoint create → tells the Databricks runtime to
   **route** the exported data into the seconds-fresh `_otel_spans` / `_otel_metrics` /
   `_otel_logs` UC tables (the **platform** half).

```mermaid
flowchart LR
    subgraph model["The pyfunc (code half)"]
        C["OTEL_EXPORT_ENABLED=true<br/>→ exporters emit OTLP"]
    end
    subgraph endpoint["The endpoint (platform half)"]
        TC["telemetry_config.table_names<br/>→ route OTLP to UC"]
    end
    C --> COL(("runtime<br/>OTLP<br/>collector"))
    TC --> COL
    COL --> T1[("_otel_spans")]
    COL --> T2[("_otel_metrics")]
    COL --> T3[("_otel_logs")]
```

One detail that explains an otherwise-weird notebook: `telemetry_config` is **create-time only,
no update path** (`nb 05:30-32`, `:93-95`) — which is why B is *deleted and recreated* rather
than edited.

### The telemetry surfaces on Endpoint B (don't conflate them)

| Table | Mechanism | Contents | Freshness |
|---|---|---|---|
| `_otel_spans` / `_otel_metrics` / `_otel_logs` | `telemetry_config` + `OTEL_EXPORT_ENABLED` | the OTel signals the pyfunc emits — **correlated** (logs carry `trace_id`) + latency histogram | **seconds** |
| `_otel_logs` (payload envelopes) | `ai_gateway.inference_table_config` at create time | full request/response envelope | **seconds** |
| `_payload` (managed table) | `ai_gateway.inference_table_config` | same envelope, redundant copy | ~15–20 min |
| *(none)* — `/metrics` OpenMetrics API | always on | health metrics | ~1 min |

The **seconds-fresh `_otel_*` trio is the analytics headline** (P50/P99, throughput, error rate,
per-prediction values, trace↔log correlation). The managed `_payload` table is the slower
audit/replay trail. See [`FINDINGS.md`](./FINDINGS.md) for the full breakdown.

---

## Critical component #6 — the local test harness

`src/otel_demo/local_otel.py`

This file exists for one practical reason: **an endpoint takes ~10–15 min per iteration; this
verifies the telemetry *shape* in seconds, with no cloud and no Docker.**

The trick (`:72-102`): instead of network exporters, swap in **in-memory exporters** that
collect signals into Python lists you can assert on. Everything else in the pipeline stays the
same.

```mermaid
flowchart LR
    subgraph prod["On the endpoint (routing test)"]
        PC["predict()"] --> PP["Provider"] --> PB["Batch processor"] --> PE["OTLP exporter"] --> PUC[("UC tables")]
    end
    subgraph local["Local loop (shape test — seconds)"]
        LC["predict()"] --> LP["same Provider"] --> LS["Simple processor"] --> LE["InMemory exporter"] --> LA["assert in Python"]
    end
```

It then checks the three things that actually matter:

- **`assert_logs_correlated`** (`:110-130`) — every `"prediction"` log has a non-zero `trace_id`
  matching a real emitted span. This is *exactly* the logs↔spans join nb 07 relies on, tested
  offline.
- **`assert_histogram_recorded`** (`:133-143`) — the latency histogram actually captured data
  points.
- A span flips to `ERROR` status on a sink failure.

> 🗣️ **Teaching point:** *"You don't need the cloud to test instrumentation correctness — only
> to test routing. Swap the exporter, keep everything else, assert in memory."*

---

## The 60-second version to say out loud

> "OTel emits three signals — traces, metrics, logs — through the same Provider → Processor →
> Exporter pipeline. We build that pipeline once at startup and tag everything with a Resource.
> The model *always* creates spans and increments counters; a single env-var gate decides
> whether the *exporters* are attached. Endpoint A leaves them off, B turns them on — same code,
> so the latency difference is purely the cost of shipping telemetry. Inside `predict` we open a
> span, record a latency histogram, and log one structured record per row — and because that log
> fires inside the span, it inherits the trace ID, so logs and traces are join-able in Unity
> Catalog. Errors mark the span's status so error-rate is queryable. And we prove all of that
> shape in-memory locally before ever paying for a 15-minute endpoint deploy."

---

## Quick reference — where everything lives

| Concept | File · lines |
|---|---|
| Resource (identity tags) | `serving_model.py:96-103` |
| Export gate | `serving_model.py:104-106` |
| Three pipelines (provider/processor/exporter) | `serving_model.py:108-125` |
| Bind from own provider (race fix) | `serving_model.py:127-133` |
| Counter + histogram instruments | `serving_model.py:134-146` |
| LoggingHandler bridge | `serving_model.py:152-173` |
| Hot path (span + metrics + logs + error status) | `serving_model.py:202-249` |
| Enable on endpoint B | `notebooks/05_endpoint_b.py:177-203` |
| In-memory exporters + assertions | `src/otel_demo/local_otel.py:72-143` |
