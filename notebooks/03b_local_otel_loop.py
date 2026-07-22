# Databricks notebook source
# MAGIC %md
# MAGIC # 03b · Local OTel dev loop — verify span/log/metric shape + correlation (no cloud)
# MAGIC
# MAGIC The endpoint costs ~10–15 min per iteration, so we do **not** iterate on the cloud to
# MAGIC shape Variant B's telemetry. This notebook drives the real `ServingModel.predict`
# MAGIC against **in-process OTel exporters** and asserts — in seconds, with no cloud and no Docker —
# MAGIC the three things nb 05's freshness probe can only check *after* a 15-min deploy:
# MAGIC
# MAGIC 1. **Correlation** — every `prediction` log record carries its `predict` span's
# MAGIC    `trace_id`/`span_id` (the `_otel_logs` ↔ `_otel_spans` join nb 07 relies on) + severity.
# MAGIC 2. **Histogram** — `predict_latency_ms` actually records (→ P50/P99 in `_otel_metrics`).
# MAGIC 3. **Error status** — a sink failure flips the `lakebase_sink` span to `ERROR` **and is
# MAGIC    swallowed** (inference still returns), while `predict` stays non-error.
# MAGIC
# MAGIC Only the *routing* (`telemetry_config`) and the handler-vs-stderr *landing* are
# MAGIC endpoint-specific — everything about *what* we emit and whether it's correlated is proven
# MAGIC here first. Deploy to the endpoint (nb 03 → 05) **once** to confirm the UC-table landing.
# MAGIC
# MAGIC Throwaway / dev-only — never registered as a serverless job. Runs from the IDE against the
# MAGIC local Python env (no Databricks Connect needed — it uses a stub base model).

# COMMAND ----------

# MAGIC %md ## Make `otel_demo` importable

# COMMAND ----------

import sys
from pathlib import Path


def _repo_root() -> Path:
    for parent in [Path.cwd(), *Path.cwd().parents]:
        if (parent / "pyproject.toml").exists():
            return parent
    return Path.cwd()


_src = _repo_root() / "src"
if _src.exists() and str(_src) not in sys.path:
    sys.path.insert(0, str(_src))

# COMMAND ----------

# MAGIC %md ## Install in-process exporters + build a ServingModel with a stub base
# MAGIC `install_local_exporters` attaches in-memory span/log/metric exporters to the providers
# MAGIC `serving_model` built at import, and rebinds the counter+histogram onto an in-memory meter.
# MAGIC We bypass `load_context` (which would load the UC base model) by injecting `StubBase` — the
# MAGIC OTel wiring under test is identical, and predictions stay in [0,1].

# COMMAND ----------

import otel_demo.serving_model as sm
from otel_demo.features import FEATURE_COLS, KEY_COL, make_dataframe
from otel_demo.local_otel import (
    StubBase,
    assert_histogram_recorded,
    assert_logs_correlated,
    install_local_exporters,
)

cap = install_local_exporters(sm)

model = sm.ServingModel()
model.base = StubBase()      # deterministic predict_proba shape — no UC artifact needed
model.variant = "B-local"
model.pool = None            # Variant-A/B path (no sink); the error test below sets a boom pool

# COMMAND ----------

# MAGIC %md ## Fire predict → assert correlation + histogram
# MAGIC The single most important local check: logs must carry their span's trace/span IDs, or the
# MAGIC nb 07 trace→log→payload join is impossible (it was empty on v5 — gaps #1/#2).

# COMMAND ----------

records = make_dataframe(n_rows=5, seed=7).drop(columns=["label"])[[KEY_COL, *FEATURE_COLS]]
preds = model.predict(None, records)
assert list(preds.columns) == ["prediction"] and len(preds) == 5, preds
assert preds["prediction"].between(0, 1).all(), "risk probs must be in [0,1]"

n_correlated = assert_logs_correlated(cap)
assert_histogram_recorded(cap, "predict_latency_ms")
print("predict OK:", preds["prediction"].round(3).tolist())
print(f"correlated log records: {n_correlated} (each carries its predict span's trace_id/span_id)")
print("histogram predict_latency_ms: recorded")

# COMMAND ----------

# MAGIC %md ## Error path — a sink failure is ERROR on the span but never a 500
# MAGIC Variant C's sink must never take down inference. We inject a pool that raises and assert
# MAGIC `lakebase_sink` gets `status=ERROR` + an `exception` event, `predict` stays non-error, and
# MAGIC `predict` still returns valid probabilities.

# COMMAND ----------

from opentelemetry.trace import StatusCode


class _BoomPool:
    def connection(self):
        raise RuntimeError("simulated lakebase down")


err_cap = install_local_exporters(sm)  # fresh capture so we read only this run's spans
model_c = sm.ServingModel()
model_c.base = StubBase()
model_c.variant = "C-local"
model_c.pool = _BoomPool()

out_c = model_c.predict(None, records)  # must NOT raise
assert len(out_c) == 5, out_c

spans = {s.name: s for s in err_cap.spans.get_finished_spans()}
sink = spans["lakebase_sink"]
assert sink.status.status_code == StatusCode.ERROR, "sink span should be ERROR"
assert any(e.name == "exception" for e in sink.events), "record_exception should add an event"
assert spans["predict"].status.status_code != StatusCode.ERROR, "predict must not be ERROR"
print(f"lakebase_sink status: {sink.status.status_code.name} (swallowed — predict still returned)")
print("SINK ERROR-STATUS + SWALLOW: PASS")

# COMMAND ----------

# MAGIC %md ## All local checks passed → safe to deploy (nb 03 → 05)
# MAGIC The telemetry *shape* is correct. The only remaining unknowns are endpoint-specific — that
# MAGIC the OTLP `LoggingHandler` records actually **land** in `_otel_logs` with `trace_id`
# MAGIC populated (nb 05's probe asserts this) and the ~seconds freshness. Re-run nb 03 (→ v6) then
# MAGIC nb 05 (recreate B) to confirm on the cloud.

# COMMAND ----------

print("Local OTel loop: ALL PASS — correlation, histogram, error-status verified in-process.")

# COMMAND ----------

# MAGIC %md ## Optional — OTLP-wire-fidelity check against a real collector
# MAGIC The in-process check above uses OTel's own in-memory exporters, which is enough to prove
# MAGIC *shape and correlation*. To additionally exercise the OTLP/HTTP **serialization** the
# MAGIC serving runtime uses (belt-and-suspenders; not required for the fast loop), run a local
# MAGIC collector and point the pyfunc's exporters at it:
# MAGIC
# MAGIC ```bash
# MAGIC # a minimal collector config (otel-local.yaml):
# MAGIC #   receivers: {otlp: {protocols: {http: {endpoint: 0.0.0.0:4318}}}}
# MAGIC #   exporters: {debug: {verbosity: detailed}, file: {path: /tmp/otel-out.json}}
# MAGIC #   service: {pipelines:
# MAGIC #     {traces:  {receivers: [otlp], exporters: [debug, file]},
# MAGIC #      metrics: {receivers: [otlp], exporters: [debug, file]},
# MAGIC #      logs:    {receivers: [otlp], exporters: [debug, file]}}}
# MAGIC docker run --rm -p 4318:4318 -v $PWD/otel-local.yaml:/etc/otelcol/config.yaml \
# MAGIC   otel/opentelemetry-collector:latest
# MAGIC ```
# MAGIC
# MAGIC Then in a fresh Python process set `OTEL_EXPORT_ENABLED=true` and
# MAGIC `OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4318`, import `serving_model`, and fire
# MAGIC `predict` — inspect `/tmp/otel-out.json` for spans/logs/metrics with `trace_id` on the log
# MAGIC records. (Running Docker is a manual step, so it's documented, not executed here.)
