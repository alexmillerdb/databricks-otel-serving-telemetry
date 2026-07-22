# Real-time serving telemetry for traditional ML on Databricks

> [!NOTE]
> **This is a demonstration project, not a production system.** It is provided as-is under the
> Apache-2.0 license to illustrate a serving-telemetry pattern; it is not an official Databricks
> product and carries no warranty or support. Review, harden, and adapt it to your own security,
> reliability, and governance requirements before using anything here in production. Freshness /
> latency / GA-status figures reflect the Databricks platform at the time of writing — re-verify
> them against current [Databricks documentation](https://docs.databricks.com).

A small, runnable demo showing that **traditional-ML serving endpoints** (scikit-learn /
pyfunc) get a **GA, seconds-latency, Unity Catalog-governed logging path** — spans, metrics,
logs, *and* the request/response payload land in UC **within seconds**, queryable with plain
SQL, correlated, and observable **without a third-party APM**.

It does this by serving the **same model** from two endpoints that differ *only* in their
logging configuration, so any latency difference is attributable to the logging path alone:

| Endpoint | Logging | What it shows |
|---|---|---|
| **A — baseline** | none | control latency (P50/P99) |
| **B — OTel → UC** | OpenTelemetry SDK (spans + metrics + correlated logs) routed to UC via the endpoint's `telemetry_config` | telemetry freshness + the logging-overhead delta vs A |
| **C — Lakebase sink** *(optional)* | pooled Postgres write, replicated to UC | an OLTP/transactional-readback fallback; code included, not part of the default demo |

## Why it matters

- **Seconds-fresh, in UC.** Spans/metrics/logs land in the `<prefix>_otel_logs/_spans/_metrics`
  Delta tables in seconds (verified ~19–25s live) — governed by Unity Catalog, queryable
  immediately, no external log store to stitch together.
- **Logging is ~free at real volume.** At a realistic ~0.2–50 QPS operating point, B adds
  **single-digit-to-~20ms** P50 over the no-logging baseline, with zero errors.
- **Correlated by design.** Log records carry their span's `trace_id`/`span_id`, so you can pivot
  from a slow request straight to its log lines — real usage analytics, not disconnected streams.
- **Health without a third-party APM.** The `/metrics` OpenMetrics API surfaces CPU%, memory%,
  latency, request/error counts at ~1-min resolution, independent of table ingestion.

See **[docs/FINDINGS.md](docs/FINDINGS.md)** for the technical mechanism, gotchas, and results,
and **[docs/OTEL_EXPLAINED.md](docs/OTEL_EXPLAINED.md)** for a teaching walkthrough of the
OpenTelemetry code (the three signals, the provider→processor→exporter pipeline, and diagrams).

## Architecture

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

## Repository layout

- `src/otel_demo/` — shared library (config, the instrumented pyfunc, serving/telemetry helpers).
  Notebooks orchestrate; logic lives here so it can't drift.
- `notebooks/` — Databricks notebooks as `.py` source files, numbered by build order.
- `resources/` — Databricks Asset Bundle (DAB) job definitions, one per notebook.
- `docs/FINDINGS.md` — the technical writeup (mechanism, gotchas, results).
- `docs/OTEL_EXPLAINED.md` — teaching walkthrough of the OTel code, with architecture diagrams.

### Notebook sequence

| Notebook | Purpose |
|---|---|
| `00_env_check.py` | verify auth / Spark / UC access from IDE and in-workspace |
| `01_train_register.py` | train a RandomForest, register to UC Model Registry |
| `02_feature_store_lakebase.py` | feature table + Lakebase online store (+ optional `serving_logs` sink) |
| `03_serving_model.py` | the one instrumented pyfunc all endpoints share; log + register with `env_pack` |
| `03b_local_otel_loop.py` | fast local check of telemetry shape/correlation (no cloud) |
| `04_endpoint_a.py` | Endpoint A (baseline) |
| `05_endpoint_b.py` | Endpoint B (OTel → UC) + freshness probe |
| `07_telemetry_analytics.py` | the SQL analytics: latency, throughput, error rate, correlation, health |
| `08_load_test.py` | A-vs-B logging-overhead ramp + freshness-under-load |

## Quickstart

Requires **Python 3.12** and [**uv**](https://docs.astral.sh/uv/). Dependency versions mirror
Databricks **Serverless environment version 5** so the IDE ≈ serverless ≈ serving runtime.

```bash
uv sync --group dev            # add --group featurestore --group lakebase --group loadtest as needed
cp .env.example .env           # then edit: set your workspace, catalog, and CLI profile
```

**1 · Point at your workspace.** In `databricks.yml`, set the `dev` target's `host` and the
`catalog` / `schema` / `prefix` variable defaults. In `.env`, set `DATABRICKS_CONFIG_PROFILE`
(a `~/.databrickscfg` profile) — matching `UC_CATALOG` / `UC_SCHEMA` there keeps IDE runs aligned
with the bundle.

**2 · Run as jobs (the fast path).** Deploy the bundle, then run the notebooks in order:

```bash
databricks bundle deploy --target dev            # add --profile <name> if several match your host
databricks bundle run train_register --target dev
# then: feature_store_lakebase, serving_model, endpoint_a, endpoint_b, telemetry_analytics, load_test
```

Retarget any single run without redeploying — override the pushed job parameters:

```bash
databricks bundle run telemetry_analytics --target dev -- --UC_CATALOG my_catalog --UC_SCHEMA my_schema
```

**3 · Or run interactively** — from your IDE against Databricks Connect, or cell-by-cell in the
workspace. Each notebook draws `UC_CATALOG` / `UC_SCHEMA` / `RESOURCE_PREFIX` widgets at the top;
edit a widget and re-run to retarget. Config resolves **widget > env var > default**, so the same
code runs unmodified everywhere — no hardcoded hosts, catalogs, or tokens (all via
`otel_demo.get_config()`).

## Notes

- **Scale-to-zero is ON** in this demo (a cost trade-off), so the load-test notebook warms
  endpoints and excludes cold-start latency. For clean high-QPS numbers, disable scale-to-zero.
- Product freshness/latency/limit claims should be re-verified against current Databricks docs
  before external use — citations are listed in `docs/FINDINGS.md`.
