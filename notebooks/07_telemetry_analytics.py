# Databricks notebook source
# MAGIC %md
# MAGIC # 07 · Telemetry analytics — the queries a customer would actually run
# MAGIC
# MAGIC Variant B proved telemetry lands in UC in **seconds** (nb 05). This notebook shows the data
# MAGIC is also **queryable, correlated, and join-ready** — turning "the data is fresh" into "the
# MAGIC data answers health / debug / usage questions". Every query runs against the
# MAGIC seconds-fresh `_otel_*` tables on Endpoint B (v6):
# MAGIC
# MAGIC | Cell | Question | Source |
# MAGIC |---|---|---|
# MAGIC | Latency (spans) | P50/P99 predict latency, by model version | `_otel_spans.attributes:predict_ms` |
# MAGIC | Latency (histogram) | P50/P99 from the metric — cross-check | `_otel_metrics` `predict_latency_ms` |
# MAGIC | Throughput | predictions/min | `_otel_spans` |
# MAGIC | Error rate | % spans with `status.code = ERROR` | `_otel_spans.status` |
# MAGIC | Payload audit | raw request/response envelope | `_otel_logs` (envelopes, seconds-fresh) |
# MAGIC | **Correlation** | slow span → its own log lines | `_otel_spans` ⋈ `_otel_logs` on `trace_id` |
# MAGIC | Health (no Datadog) | CPU/mem/latency/errors | `/metrics` OpenMetrics API |
# MAGIC
# MAGIC The **correlation** cell is the centerpiece — only possible because v6's OTel `LoggingHandler`
# MAGIC stamps each log record with its span's `trace_id` (v5 left it NULL). **All of it is
# MAGIC seconds-fresh** off the `_otel_*` trio — including the raw request/response payload, which lands
# MAGIC as envelopes in `_otel_logs`. Runs from the IDE (serverless Connect) or as a serverless job.

# COMMAND ----------

# MAGIC %pip install -q "databricks-sdk>=0.81" "mlflow>=3.12"
# MAGIC %restart_python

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

import json

from otel_demo import create_config_widgets, get_config, get_spark, get_workspace_client
from otel_demo.serving import endpoint_name, fetch_metrics_text, parse_metrics

# Catalog / schema / prefix resolve widget > env > default. On Databricks this draws three
# widgets at the top of the notebook (default = your env value); type a different catalog and
# re-run to retarget — no code edits. Locally it's a no-op and .env / env vars drive config.
create_config_widgets()

cfg = get_config()
spark = get_spark()
w = get_workspace_client()

ENDPOINT = endpoint_name("b")
SPANS = cfg.table(f"{ENDPOINT}_otel_spans")
LOGS = cfg.table(f"{ENDPOINT}_otel_logs")   # holds BOTH our app logs AND payload envelopes
METRICS = cfg.table(f"{ENDPOINT}_otel_metrics")

print(f"Endpoint: {ENDPOINT}")
for t in (SPANS, LOGS, METRICS):
    print(f"  {'exists' if spark.catalog.tableExists(t) else 'MISSING'}: {t}")

# COMMAND ----------

# MAGIC %md ## 1 · Latency P50/P99 from spans, sliced by model version
# MAGIC The honest per-request predict latency (the number A vs B compares in nb 08). `predict_ms`
# MAGIC is a span attribute; `model_version` is a resource attribute (v6 — NULL on v5 spans, which
# MAGIC is fine, they just group under a null version).

# COMMAND ----------

lat_by_ver = spark.sql(f"""
  SELECT
    resource.attributes:model_version::string        AS model_version,
    count(*)                                          AS n_predictions,
    round(percentile_approx(attributes:predict_ms::double, 0.5), 2)  AS p50_ms,
    round(percentile_approx(attributes:predict_ms::double, 0.95), 2) AS p95_ms,
    round(percentile_approx(attributes:predict_ms::double, 0.99), 2) AS p99_ms,
    round(max(attributes:predict_ms::double), 2)      AS max_ms
  FROM {SPANS}
  WHERE name = 'predict'
  GROUP BY 1
  ORDER BY model_version
""")
lat_by_ver.show(truncate=False)

# COMMAND ----------

# MAGIC %md ## 2 · Latency P50/P99 from the `predict_latency_ms` histogram (v6 cross-check)
# MAGIC The histogram metric gives percentiles without scanning spans. We reconstruct them from the
# MAGIC cumulative bucket boundaries (`histogram.explicit_bounds` + `histogram.bucket_counts`) — the
# MAGIC same interpolation `serving.parse_metrics` uses for `/metrics`. If empty, B isn't on v6 yet
# MAGIC (the histogram was added in the §6.5 upgrade) — cell 1's span-derived latency still stands.

# COMMAND ----------

hist_rows = spark.sql(f"""
  SELECT histogram.explicit_bounds AS bounds, histogram.bucket_counts AS counts
  FROM {METRICS}
  WHERE name = 'predict_latency_ms' AND histogram IS NOT NULL
""").collect()

if not hist_rows:
    print("no predict_latency_ms histogram yet — Endpoint B may still be on v5 (pre-§6.5). "
          "Cell 1's span-derived P50/P99 is the latency source until v6 is deployed.")
else:
    # Aggregate bucket counts across all rows (per-worker, cumulative-safe: OTLP delta histograms
    # sum cleanly across workers within the window).
    bounds = hist_rows[0]["bounds"]
    total_counts = [0] * len(hist_rows[0]["counts"])
    for r in hist_rows:
        for i, c in enumerate(r["counts"]):
            total_counts[i] += int(c)
    total = sum(total_counts)

    def _quantile(q: float) -> float:
        rank = q * total
        cum = 0
        for i, c in enumerate(total_counts):
            cum += c
            if cum >= rank:
                lo = bounds[i - 1] if i > 0 else 0.0
                hi = bounds[i] if i < len(bounds) else lo
                return round((lo + hi) / 2.0, 2)  # midpoint of the containing bucket
        return round(bounds[-1] if bounds else 0.0, 2)

    print(f"predict_latency_ms histogram — {total} recordings across "
          f"{len(hist_rows)} metric rows")
    print(f"  P50 ≈ {_quantile(0.5)} ms   P95 ≈ {_quantile(0.95)} ms   P99 ≈ {_quantile(0.99)} ms")
    print("  (cross-check against cell 1's span-derived percentiles — they should be close)")

# COMMAND ----------

# MAGIC %md ## 3 · Throughput — predictions per minute
# MAGIC One `predict` span per request; count them per minute to show serving rate over time
# MAGIC (this is what visibly moves during the nb 08 load ramp).

# COMMAND ----------

spark.sql(f"""
  SELECT date_trunc('minute', `time`) AS minute,
         count(*)                      AS predictions,
         round(sum(attributes:row_count::double)) AS rows_scored
  FROM {SPANS}
  WHERE name = 'predict'
  GROUP BY 1
  ORDER BY minute DESC
  LIMIT 15
""").show(truncate=False)

# COMMAND ----------

# MAGIC %md ## 4 · Error rate — first-class `status.code` (v6)
# MAGIC v6 sets `span.status = ERROR` + `record_exception` on failures (predict re-raises;
# MAGIC `lakebase_sink` swallows but still marks the span). So error rate is a queryable field, not
# MAGIC a log-scrape. On v5 `status.code` is NULL on success → the rate reads 0% (correct: no errors
# MAGIC observed) until a real failure lands. We match `code LIKE '%ERROR%'` because the OTLP→UC
# MAGIC pipeline may store the enum as either `STATUS_CODE_ERROR` or `ERROR` (unverifiable until a
# MAGIC real error span lands on v6 — see the CLAUDE.md-rule-6 note in the plan).

# COMMAND ----------

spark.sql(f"""
  SELECT
    name,
    count(*)                                                          AS spans,
    sum(CASE WHEN status.code LIKE '%ERROR%' THEN 1 ELSE 0 END)       AS errors,
    round(100.0 * sum(CASE WHEN status.code LIKE '%ERROR%' THEN 1 ELSE 0 END)
          / count(*), 3)                                              AS error_pct
  FROM {SPANS}
  GROUP BY name
  ORDER BY name
""").show(truncate=False)

# COMMAND ----------

# MAGIC %md ## 5 · Payload audit — raw request/response, seconds-fresh from `_otel_logs`
# MAGIC The serving runtime writes the full request/response **envelope** as OTel log records into
# MAGIC `_otel_logs` **seconds-fresh** (verified live: ~0s lag; enabled by `ai_gateway` at create time,
# MAGIC nb 05). These rows are distinguishable from our own app logs by a `request` key in `body`;
# MAGIC B's `body` is a VARIANT wrapping a JSON string, so we read fields via `parse_json(body::STRING)`.
# MAGIC This is the "raw payload for replay/audit **in seconds**" proof — no waiting on the ~15–20 min
# MAGIC managed `_payload` table (that's the redundant slow copy).

# COMMAND ----------

n_envelopes = spark.sql(
    f"""SELECT count(*) n FROM {LOGS} WHERE body::STRING LIKE '%"request"%'"""
).collect()[0]["n"]
if n_envelopes:
    spark.sql(f"""
      WITH p AS (
        SELECT `time` AS log_time, parse_json(body::STRING) AS b
        FROM {LOGS} WHERE body::STRING LIKE '%"request"%'
      )
      SELECT timestamp_millis(b:request_time::BIGINT) AS request_time,
             b:databricks_request_id::STRING          AS databricks_request_id,
             b:status_code::INT                        AS status_code,
             b:execution_duration::BIGINT              AS execution_duration_ms,
             b:requester::STRING                       AS requester,
             substr(b:request::STRING, 1, 80)          AS request_head
      FROM p ORDER BY request_time DESC LIMIT 5
    """).show(truncate=False)
else:
    print(f"no payload envelopes in {LOGS} yet — fire some requests, or check ai_gateway was "
          "enabled AT CREATE time (nb 05 inference_table=True). Analytics cells 1-4,6 don't need this.")

# COMMAND ----------

# MAGIC %md ## 6 · Correlation centerpiece — slow span → its own log lines
# MAGIC The payoff of v6's correlated logs: join `_otel_spans` (the slowest predicts) to `_otel_logs`
# MAGIC on `trace_id`/`span_id`. "Here's a slow request, and here are the exact per-row prediction log
# MAGIC lines it emitted." Impossible on v5 (logs had NULL trace_id). This is the seconds-fresh
# MAGIC debug/analytics pivot — entirely within the `_otel_*` trio. (The raw request/response envelope
# MAGIC for those same requests is also in `_otel_logs`, seconds-fresh — cell 5 — joinable by
# MAGIC `databricks_request_id` if you want the span, its log lines, AND the payload together.)

# COMMAND ----------

# Our 'prediction' log records carry the predict span's trace_id/span_id (v6 LoggingHandler), so we
# join span↔log directly on those keys, keyed off the slowest spans.
correlated = spark.sql(f"""
  WITH slow AS (
    SELECT trace_id, span_id, attributes:predict_ms::double AS predict_ms, `time` AS span_time
    FROM {SPANS}
    WHERE name = 'predict' AND attributes:predict_ms IS NOT NULL
    ORDER BY predict_ms DESC
    LIMIT 5
  ),
  logs_per_span AS (
    SELECT trace_id, span_id, count(*) AS log_lines,
           max(attributes:prediction::double) AS max_pred
    FROM {LOGS}
    WHERE trace_id IS NOT NULL AND body::string = 'prediction'
    GROUP BY trace_id, span_id
  )
  SELECT s.predict_ms, s.trace_id, s.span_id,
         l.log_lines, l.max_pred
  FROM slow s
  LEFT JOIN logs_per_span l USING (trace_id, span_id)
  ORDER BY s.predict_ms DESC
""")
correlated.show(truncate=False)

n_joined = correlated.filter("log_lines IS NOT NULL").count()
if n_joined == 0:
    print("⚠️  no span↔log correlation — logs have no trace_id. Endpoint B is likely still on v5 "
          "(pre-§6.5 LoggingHandler). Re-run nb 03 (→v6) + nb 05 to enable this join.")
else:
    print(f"✓ correlated {n_joined}/5 slow spans to their prediction log lines "
          "(the seconds-fresh, join-able telemetry story).")

# COMMAND ----------

# MAGIC %md ## 7 · Health without Datadog — the `/metrics` OpenMetrics surface
# MAGIC The near-real-time (~1-min) health signals, no dependency on UC table ingestion (SPEC
# MAGIC §2.4.3). CPU/mem/latency/concurrency appear only when replicas are warm; an idle endpoint
# MAGIC shows just the request counters. This is the explicit "no Datadog required" proof.

# COMMAND ----------

metrics_text = fetch_metrics_text(ENDPOINT)
health = parse_metrics(metrics_text)
if health:
    print(f"/metrics live — {len(health)} signals for {ENDPOINT}:")
    for k in sorted(health):
        print(f"  {k:38s}: {health[k]}")
else:
    print("/metrics returned no parseable signals (endpoint idle / scaled to zero — warm it first).")

# COMMAND ----------

# MAGIC %md ## Exit with structured result

# COMMAND ----------

result = {
    "endpoint": ENDPOINT,
    "latency_by_version": [r.asDict() for r in lat_by_ver.collect()],
    "correlation_joined": n_joined,
    "health_signals": health,
    "payload_envelopes_in_logs": n_envelopes,
    "tables": {"spans": SPANS, "logs": LOGS, "metrics": METRICS},
}
try:
    dbutils.notebook.exit(json.dumps(result, default=str))  # type: ignore[name-defined]
except NameError:
    print("Local run result:", json.dumps(result, indent=2, default=str))
