"""In-process OTel harness for the fast local dev loop.

The serving pyfunc (``serving_model.py``) is freshness-verified on the endpoint, but the
endpoint costs ~10–15 min per iteration. This module lets you verify — in seconds, with **no
cloud and no Docker** — the *shape and correlation* of what ``predict`` emits:

- log records carry their ``predict`` span's ``trace_id``/``span_id`` (the join `_otel_logs`
  ↔ `_otel_spans` that the nb 07 correlation query needs),
- the ``predict_latency_ms`` histogram actually records,
- a span's ``status`` flips to ERROR on a sink failure.

It works by attaching **in-memory exporters** to the providers ``serving_model`` already built
at import (they're the process-global tracer/logger providers), and rebinding the module's two
metric instruments onto a fresh ``MeterProvider`` with an in-memory reader (a ``MeterProvider``'s
readers are fixed at construction, so the instruments must be recreated — ``predict`` resolves
``_prediction_counter``/``_predict_latency`` as module globals at call time, so rebinding takes).

Only the *routing* (``telemetry_config``) and the stderr-capture-vs-LoggingHandler landing are
endpoint-specific; everything about *what* we emit and whether it's correlated is verifiable here
first. The optional next rung — an OTLP-wire-fidelity check against a real
``otel/opentelemetry-collector`` — is documented in ``notebooks/03b_local_otel_loop.py``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from types import ModuleType
from typing import TYPE_CHECKING

import numpy as np
from opentelemetry.sdk._logs import LoggingHandler
from opentelemetry.sdk._logs.export import (
    InMemoryLogRecordExporter,
    SimpleLogRecordProcessor,
)
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

if TYPE_CHECKING:
    import pandas as pd

from .features import FEATURE_COLS


class StubBase:
    """Stand-in for the sklearn base model so the local loop needs no UC artifact.

    Returns a deterministic pseudo-probability per row (a smooth function of the first
    feature), shaped exactly like ``RandomForestClassifier.predict_proba`` — two columns,
    ``[:, 1]`` being the positive-class probability ``predict`` reads.
    """

    def predict_proba(self, x: "pd.DataFrame") -> np.ndarray:
        vals = np.asarray(x[FEATURE_COLS[0]], dtype=float)
        p1 = 1.0 / (1.0 + np.exp(-vals))
        return np.column_stack([1.0 - p1, p1])


@dataclass
class LocalCapture:
    """The three in-memory exporters, plus the root handler that was attached."""

    spans: InMemorySpanExporter
    logs: InMemoryLogRecordExporter
    metrics: InMemoryMetricReader
    handler: LoggingHandler


def install_local_exporters(sm: ModuleType, *, level: int = logging.INFO) -> LocalCapture:
    """Attach in-memory exporters to ``serving_model``'s providers for a local shape test.

    Adds a span processor and a log-record processor to the module's existing (process-global)
    tracer/logger providers, rebinds the counter + histogram onto a fresh in-memory meter, and
    attaches a ``LoggingHandler`` to the root logger (the same wiring ``load_context`` does, so
    the pure-local path can skip ``load_context`` and its UC base-model load). Returns the
    exporters for assertions. Idempotency is the caller's concern — call once per process.
    """
    span_exp = InMemorySpanExporter()
    sm._tracer_provider.add_span_processor(SimpleSpanProcessor(span_exp))

    log_exp = InMemoryLogRecordExporter()
    sm._logger_provider.add_log_record_processor(SimpleLogRecordProcessor(log_exp))

    reader = InMemoryMetricReader()
    meter_provider = MeterProvider(resource=sm._resource, metric_readers=[reader])
    meter = meter_provider.get_meter(sm.__name__)
    # Rebind the two module globals predict() reads at call time onto the in-memory meter.
    sm._prediction_counter = meter.create_counter(
        name="prediction_count", description="Number of predictions made", unit="1"
    )
    sm._predict_latency = meter.create_histogram(
        name="predict_latency_ms", description="Per-request predict latency", unit="ms"
    )

    handler = LoggingHandler(level=level, logger_provider=sm._logger_provider)
    root = logging.getLogger()
    root.setLevel(level)
    root.addHandler(handler)
    return LocalCapture(spans=span_exp, logs=log_exp, metrics=reader, handler=handler)


def _prediction_logs(cap: LocalCapture) -> list:
    """The log records emitted by predict (body == 'prediction'), as their OTel LogRecords."""
    return [r.log_record for r in cap.logs.get_finished_logs() if r.log_record.body == "prediction"]


def assert_logs_correlated(cap: LocalCapture) -> int:
    """Assert every ``prediction`` log record is joined to an emitted span.

    Checks (this is exactly the ``_otel_logs`` ↔ ``_otel_spans`` join nb 07 runs): each log
    record's ``trace_id``/``span_id`` is non-zero and matches an exported span's context, and
    severity is populated. Returns the number of correlated log records; raises AssertionError
    on the first failure.
    """
    spans = cap.spans.get_finished_spans()
    assert spans, "no spans were exported — is OTEL wired / predict called inside a span?"
    span_keys = {(s.context.trace_id, s.context.span_id) for s in spans}
    trace_ids = {s.context.trace_id for s in spans}

    logs = _prediction_logs(cap)
    assert logs, "no 'prediction' log records exported — did predict emit via the LoggingHandler?"
    for lr in logs:
        assert lr.trace_id, "log record has no trace_id — not emitted inside a span context"
        assert lr.trace_id in trace_ids, "log trace_id does not match any exported span"
        assert (lr.trace_id, lr.span_id) in span_keys, "log span_id does not match its span"
        assert lr.severity_text, "log record has no severity_text"
    return len(logs)


def assert_histogram_recorded(cap: LocalCapture, name: str = "predict_latency_ms") -> None:
    """Assert the named histogram has at least one recorded data point in `_otel_metrics` shape."""
    data = cap.metrics.get_metrics_data()
    found = []
    for rm in data.resource_metrics:
        for scope in rm.scope_metrics:
            for metric in scope.metrics:
                if metric.name == name:
                    found.extend(metric.data.data_points)
    assert found, f"histogram {name!r} recorded no data points"
    assert sum(dp.count for dp in found) > 0, f"histogram {name!r} has zero count"
