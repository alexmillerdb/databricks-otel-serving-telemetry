"""The one servable custom pyfunc — served unmodified by endpoints A, B, and C.

All three endpoints reference this same registered artifact and differ ONLY by
serving-endpoint config, never by code:

- **A (baseline):** no ``telemetry_config``, no ``LOG_SINK``. Just predict.
- **B (OTel → UC):** the endpoint sets ``telemetry_config.table_names`` (nb 05) so the
  OpenTelemetry spans/metrics/logs this model emits (via the three exporters below) are
  routed to the seconds-fresh ``<prefix>_otel_spans`` / ``_otel_metrics`` / ``_otel_logs``
  UC tables. Logs go through an OTel ``LoggingHandler`` (not stderr capture), so every log
  record carries ``severity`` **and the active span's ``trace_id``/``span_id``** — making
  ``_otel_logs`` join-able to ``_otel_spans`` (the correlation the demo's analytics rely on).
  A WARNING-gated stderr fallback stays attached too (see ``load_context``), so logs land
  even if the handler path misbehaves on the runtime. (The full request/response **payload**
  is ALSO written to ``_otel_logs`` seconds-fresh by the runtime itself — nb 05 exposes it as
  a ``_payload`` VIEW — so B needs no separate ``ai_gateway`` inference table.)
- **C (Lakebase sink):** the endpoint sets ``LOG_SINK=lakebase`` (nb 06) so ``predict``
  also writes each request to the pooled ``serving_logs`` table.

Because the logging path is the only thing that varies, latency deltas across A/B/C are
attributable to logging alone — the whole point of the demo.

**Why the tracer/meter/counter run identically on all three variants:** span creation,
``counter.add``, and ``logging`` all fire the same on A, B, and C — the same-artifact
guarantee. What differs is only whether the endpoint's ``telemetry_config`` causes the
serving runtime to inject an OTLP endpoint; the *exporters* (the network + background-thread
half) are attached only when it has (see the init block below). So the A→B latency delta is
the *export/routing* cost, with in-process instrumentation cost cancelling out — the honest
logging-path-only delta. The runtime injects ``OTEL_EXPORTER_OTLP_ENDPOINT``;
never hardcode it (docs: custom-model-serving-uc-logs).

Features arrive in the **request** (``entity_id`` + the 12 ``feature_*`` columns), so this
artifact needs no online FeatureLookup on the hot path; the key is used only to correlate
telemetry, never fed to the model.

Logged with the *models-from-code* pattern (``python_model="serving_model.py"``): the file
is executed verbatim and ``mlflow.models.set_model`` at the bottom is the contract. The
``otel_demo`` package is shipped alongside via ``code_paths`` so the imports below resolve
at load time on the endpoint. OTel deps are packed for serving via
``register_model(env_pack="databricks_model_serving")`` (nb 03).
"""

from __future__ import annotations

import json
import logging
import os
import time

import mlflow
import pandas as pd
from opentelemetry._logs import set_logger_provider
from opentelemetry.exporter.otlp.proto.http._log_exporter import OTLPLogExporter
from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.metrics import set_meter_provider
from opentelemetry.sdk._logs import LoggerProvider, LoggingHandler
from opentelemetry.sdk._logs.export import BatchLogRecordProcessor
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.trace import Status, StatusCode, set_tracer_provider

from otel_demo.features import FEATURE_COLS, KEY_COL

_logger = logging.getLogger("otel_demo.serving")

# --- OpenTelemetry SDK init (module level, once per worker) ------------------
# Per the Databricks recipe (custom-model-serving-uc-logs), with one deliberate refinement:
# the *exporters* (the network + background-thread half) attach ONLY on Variant B.
#
# The tracer/meter/counter and their providers are ALWAYS created, so span creation and
# `counter.add` cost the same on A, B, and C — that's what keeps the A→B latency delta a clean
# measure of the *export* path only, rather than of any code difference. On A/C we
# skip BatchSpanProcessor / PeriodicExportingMetricReader: spans/metrics are recorded in-process
# and simply not exported. That matters beyond log-tidiness — under the nb 08 load ramp, spans
# that can't reach a collector would pile up in A's BatchSpanProcessor queue and its retry
# threads would burn CPU on the small (CPU/4GB) container, quietly corrupting the very baseline
# A exists to provide.
#
# **Enablement signal.** The docs show bare-default exporters and say the runtime handles the
# endpoint, but don't name the mechanism (injected OTEL_EXPORTER_OTLP_ENDPOINT vs. a local
# collector at the OTLP default). Rather than guess, we gate on an explicit endpoint-set env
# var `OTEL_EXPORT_ENABLED` (nb 05 sets it on B) — the same "endpoint config, not code, differs"
# pattern as `LOG_SINK` for Variant C. We ALSO honor a runtime-injected OTEL_EXPORTER_OTLP_ENDPOINT
# if present, so B exports either way. Two halves of Variant B: this var attaches the exporter to
# the runtime's collector; the endpoint's `telemetry_config` routes that collector's data to the
# `_otel_*` UC tables. nb 05's freshness probe is the hard check that both are wired.
#
# **`model_version` / `endpoint` on the Resource.** Every span, metric, and log inherits the
# Resource's attributes, so tagging them here (once, at import) is how telemetry gets sliceable
# by model version / endpoint without a per-call `set_attribute`. The endpoint sets these env
# vars (nb 05); unset locally → "unset" (harmless).
_resource = Resource.create(
    {
        "service.name": "rf_risk_serving",
        "worker.pid": os.getpid(),
        "model_version": os.environ.get("MODEL_VERSION", "unset"),
        "endpoint": os.environ.get("OTEL_DEMO_ENDPOINT", "unset"),
    }
)
_otlp_enabled = os.environ.get("OTEL_EXPORT_ENABLED", "").lower() in ("1", "true", "yes") or bool(
    os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT")
)

_tracer_provider = TracerProvider(resource=_resource)
if _otlp_enabled:
    _tracer_provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
set_tracer_provider(_tracer_provider)

_metric_readers = [PeriodicExportingMetricReader(OTLPMetricExporter())] if _otlp_enabled else []
_meter_provider = MeterProvider(resource=_resource, metric_readers=_metric_readers)
set_meter_provider(_meter_provider)

# Logs pipeline — the same gated pattern as spans/metrics. The `LoggingHandler` (attached to the
# root logger in `load_context`) feeds Python `logging` records into this provider, so each record
# carries severity + the active span's trace_id/span_id → `_otel_logs` becomes join-able to
# `_otel_spans`. On A/C the exporter isn't attached, so the handler's records go nowhere (same
# "export cost is the only A→B delta" invariant as the tracer/meter above).
_logger_provider = LoggerProvider(resource=_resource)
if _otlp_enabled:
    _logger_provider.add_log_record_processor(BatchLogRecordProcessor(OTLPLogExporter()))
set_logger_provider(_logger_provider)

# Bind the tracer/meter from OUR providers directly (not the global get_tracer/get_meter). The
# global provider is set-once-per-process, so if something imported earlier already set one (MLflow
# does this in the nb 03 process), our set_*_provider calls above no-op and get_tracer/get_meter
# would hand back the OTHER provider — our spans/metrics would then bypass our exporters entirely.
# Going through our own providers makes the instrumentation independent of who won that race.
_tracer = _tracer_provider.get_tracer(__name__)
_meter = _meter_provider.get_meter(__name__)
_prediction_counter = _meter.create_counter(
    name="prediction_count",
    description="Number of predictions made",
    unit="1",
)
# Histogram → P50/P99 land directly in `_otel_metrics` (no scanning per-span `predict_ms`), which
# pairs with the nb 08 load ramp. Like the counter it's per-worker + cumulative in OTLP, so nb 07
# aggregates across workers/windows rather than summing raw buckets.
_predict_latency = _meter.create_histogram(
    name="predict_latency_ms",
    description="Per-request predict latency",
    unit="ms",
)


class ServingModel(mlflow.pyfunc.PythonModel):
    """RandomForest risk scorer with OTel instrumentation and an optional Lakebase sink."""

    def load_context(self, context):
        # Make the logs half of Variant B work — via TWO complementary paths on the root logger:
        #
        # (1) An OTel `LoggingHandler` feeding `_logger_provider` (Variant B's real logs path). It
        #     carries severity AND the active span's trace_id/span_id, so a `_logger.info(...)`
        #     emitted inside the `predict` span lands in `_otel_logs` correlated to `_otel_spans`
        #     (verified locally). This is the upgrade over stderr capture, which set none of that.
        # (2) The stderr path kept as a fallback: `_otel_logs` also captures the container's stderr,
        #     and that path is *verified working* on the serving runtime whereas the OTLP handler is
        #     newer/unverified there. At model-load the root logger has no handler, so Python falls
        #     back to `logging.lastResort` (hardwired WARNING) which drops INFO before it reaches
        #     stderr — so we set root to INFO and guarantee an INFO-level StreamHandler exists
        #     (adding one only if none is present; never removing a runtime handler). Worst case a
        #     line lands twice; nb 07 dedupes. Drop this fallback once the cloud probe confirms the
        #     handler path populates trace_id in `_otel_logs`.
        root = logging.getLogger()
        root.setLevel(logging.INFO)
        if not root.handlers:
            logging.basicConfig(level=logging.INFO)
        for handler in root.handlers:
            handler.setLevel(logging.INFO)
        root.addHandler(LoggingHandler(level=logging.INFO, logger_provider=_logger_provider))

        # Load the base model as *sklearn*, not pyfunc: we need predict_proba for a risk
        # probability, whereas the classifier's pyfunc flavor returns hard class labels.
        self.base = mlflow.sklearn.load_model(context.artifacts["base_model"])

        # Variant label — tags every log line, span, and serving_logs row so telemetry from
        # the three endpoints stays distinguishable in UC. Endpoints set it (nb 04/05/06).
        self.variant = os.environ.get("OTEL_DEMO_VARIANT", "unset")

        # Variant C only: build a warm, driver-side connection pool once at load. Pooling
        # is the #1 Lakebase caveat — cold TLS/auth dwarfs the insert, so paying
        # it once here is what makes the per-request write single-digit-ms. Imports stay
        # inside this branch so variants A/B never load psycopg/lakebase at all.
        self.pool = None
        if os.environ.get("LOG_SINK", "").lower() == "lakebase":
            from otel_demo.config import get_lakebase_config
            from otel_demo.lakebase import get_connection_pool
            from otel_demo.session import get_workspace_client

            lb = get_lakebase_config()
            w = get_workspace_client()
            # On the endpoint the SP is set via LAKEBASE_USER (nb 06); locally we resolve
            # the caller's own username through the profile-authed workspace client.
            user = os.environ.get("LAKEBASE_USER") or w.current_user.me().user_name
            self.pool = get_connection_pool(
                lb.host, lb.endpoint_path, user=user, dbname=lb.database, w=w
            )

    def predict(self, context, model_input: pd.DataFrame, params=None) -> pd.DataFrame:
        with _tracer.start_as_current_span("predict") as span:
            span.set_attribute("variant", self.variant)
            span.set_attribute("row_count", len(model_input))
            try:
                t0 = time.perf_counter()
                proba = self.base.predict_proba(model_input[FEATURE_COLS])[:, 1]
                predict_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                span.set_attribute("predict_ms", predict_ms)

                # Emitted to <prefix>_otel_metrics on B; dropped off-path on A/C. The counter is
                # cumulative+per-worker (use rate() over a window); the histogram gives P50/P99.
                _prediction_counter.add(len(model_input), {"variant": self.variant})
                _predict_latency.record(predict_ms, {"variant": self.variant})

                # entity_id is optional in the payload; fall back to positional ids so a
                # request that omits the key still logs/sinks without crashing.
                if KEY_COL in model_input.columns:
                    ids = model_input[KEY_COL].astype(str).tolist()
                else:
                    ids = [f"row_{i}" for i in range(len(model_input))]

                # One structured record per row → <prefix>_otel_logs (variant B's logs path).
                # Fields go in `extra=` (NOT a JSON string in the message) so the LoggingHandler
                # maps them to columnar log-record attributes, and — because we're inside the
                # `predict` span — each record carries this span's trace_id/span_id (join-able).
                for entity_id, p in zip(ids, proba):
                    _logger.info(
                        "prediction",
                        extra={
                            "entity_id": entity_id,
                            "prediction": float(p),
                            "variant": self.variant,
                            "predict_ms": predict_ms,
                        },
                    )

                if self.pool is not None:
                    self._sink(model_input, ids, proba)

                return pd.DataFrame({"prediction": proba})
            except Exception as exc:
                # Inference itself failing IS an error (unlike the swallowed sink failure) — mark
                # the span so error rate is a first-class `status.code` field in _otel_spans, then
                # re-raise so the caller still gets the 5xx.
                span.record_exception(exc)
                span.set_status(Status(StatusCode.ERROR, str(exc)))
                raise

    def _sink(self, model_input: pd.DataFrame, ids, proba) -> None:
        """Variant C: write each request to the pooled ``serving_logs`` table.

        Logging must never take down inference, so a sink failure is recorded on the span
        and swallowed rather than surfaced as a 500 — the load test keeps running and the
        error is still visible in the trace. Schema matches nb 02's ``serving_logs``.
        """
        with _tracer.start_as_current_span("lakebase_sink") as span:
            span.set_attribute("variant", self.variant)
            try:
                feat_records = model_input[FEATURE_COLS].to_dict(orient="records")
                rows = [
                    (entity_id, float(p), json.dumps(feat), self.variant)
                    for entity_id, p, feat in zip(ids, proba, feat_records)
                ]
                t0 = time.perf_counter()
                # `with pool.connection()` commits on clean exit and returns the conn to
                # the pool (psycopg3); the warm pool means no per-request TLS/auth cost.
                with self.pool.connection() as conn, conn.cursor() as cur:
                    cur.executemany(
                        "INSERT INTO serving_logs (entity_id, prediction, features, endpoint) "
                        "VALUES (%s, %s, %s, %s)",
                        rows,
                    )
                span.set_attribute("sink_ms", round((time.perf_counter() - t0) * 1000.0, 3))
                span.set_attribute("rows_written", len(rows))
            except Exception as exc:  # noqa: BLE001 — logging must not break inference
                # Record on the span as a first-class error (queryable via status.code in
                # _otel_spans) but SWALLOW it — a sink failure must never turn into a 500. This is
                # the deliberate difference from `predict`, which re-raises.
                span.record_exception(exc)
                span.set_status(Status(StatusCode.ERROR, str(exc)))
                _logger.warning("lakebase sink failed: %s", exc)


mlflow.models.set_model(ServingModel())
