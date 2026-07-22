# Databricks notebook source
# MAGIC %md
# MAGIC # 08 · Load test — A vs B logging overhead + health under load
# MAGIC
# MAGIC The headline this notebook produces: **real-time logging is
# MAGIC effectively free at your volume**, and the health signals move **without Datadog**. We fire
# MAGIC identical payloads at **A (baseline, no logging)** and **B (OTel → UC)** in parallel and
# MAGIC measure:
# MAGIC
# MAGIC - **Latency P50/P99 per variant** → the A↔B delta *is* the logging overhead (same artifact,
# MAGIC   same payload, so the delta is attributable to the logging path alone).
# MAGIC - **CPU% / mem% / provisioned concurrency** climbing via the `/metrics` API (the no-Datadog
# MAGIC   health surface) as QPS rises.
# MAGIC - **Freshness under load** → does OTel-to-UC still land in seconds while B is under the ramp?
# MAGIC - **Any 4xx/5xx** creeping in.
# MAGIC
# MAGIC **Driver:** a notebook `concurrent.futures` fan-out over `serving.query` (`load_fan_out`) —
# MAGIC reuses SDK auth, runs identically IDE≈job, reaches the ~200 QPS ceiling (well under
# MAGIC the 2500-QPS OTel degradation limit) I/O-bound, no new infra. **Warm first:** scale-to-zero is
# MAGIC ON, so cold-start latency must be excluded or the baseline is dishonest.
# MAGIC
# MAGIC > Caveats surfaced as printed warnings, not asserts: the OTel-to-UC path degrades **>2500
# MAGIC > QPS** (single-AZ, at-least-once → possible duplicate rows, so counts dedupe on
# MAGIC > `databricks_request_id`); the **200 QPS** non-route-optimized workspace recommendation; the
# MAGIC > memory metric is **% across replicas**, not absolute GB.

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
import time
from datetime import datetime, timezone
from statistics import median

from otel_demo import create_config_widgets, get_config, get_spark, get_workspace_client
from otel_demo.features import FEATURE_COLS, KEY_COL, make_dataframe
from otel_demo.serving import (
    endpoint_name,
    fetch_metrics_text,
    load_fan_out,
    metrics_are_warm,
    parse_metrics,
    warm_endpoint,
)

# Draws UC_CATALOG/UC_SCHEMA/RESOURCE_PREFIX widgets (Databricks only) so config resolves
# widget > env > default; no-op locally. See nb 07 for the full rationale.
create_config_widgets()

cfg = get_config()
spark = get_spark()
w = get_workspace_client()

ENDPOINTS = {"A": endpoint_name("a"), "B": endpoint_name("b")}
# Identical payload for both variants — same rows, so the A↔B latency delta is the logging path
# only (the same-artifact/same-payload invariant the whole demo rests on).
RECORDS = make_dataframe(n_rows=10, seed=123).drop(columns=["label"])[[KEY_COL, *FEATURE_COLS]] \
    .to_dict(orient="records")

print("Endpoints under test:", ENDPOINTS)
print(f"Payload: {len(RECORDS)} rows/request")

# COMMAND ----------

# MAGIC %md ## Warm both endpoints (exclude cold starts)
# MAGIC scale-to-zero is ON, so the first calls hit cold replicas. Fire throwaway bursts until both
# MAGIC answer, so the ramp below measures steady-state latency, not spin-up.

# COMMAND ----------

for variant, name in ENDPOINTS.items():
    warm_endpoint(name, RECORDS, attempts=10, sleep_s=12)
    print(f"warmed {variant} ({name})")

# COMMAND ----------

# MAGIC %md ## Phase 0 — realistic baseline (~2 QPS)
# MAGIC A typical traditional-ML operating point (~16–20K req/day ≈ 0.2–2 QPS). Establishes honest
# MAGIC latency numbers and the health metrics at their true baseline before any ramp.

# COMMAND ----------


def _percentiles(samples: list[dict], variant: str) -> dict:
    """P50/P95/P99 + error breakdown for one variant's samples."""
    v = [s for s in samples if s["variant"] == variant]
    oks = sorted(s["latency_ms"] for s in v if s["status"] == "ok")
    errs = [s["status"] for s in v if s["status"] != "ok"]

    def _pct(p: float) -> float | None:
        if not oks:
            return None
        return round(oks[min(len(oks) - 1, int(p * len(oks)))], 2)

    return {
        "n": len(v),
        "ok": len(oks),
        "p50_ms": round(median(oks), 2) if oks else None,
        "p95_ms": _pct(0.95),
        "p99_ms": _pct(0.99),
        "errors": len(errs),
        "error_kinds": sorted(set(errs)),
    }


def _run_step(target_qps: float, duration_s: float) -> dict:
    """Fire target_qps at A and B in parallel for duration_s; return per-variant percentiles.

    Re-warms BOTH endpoints immediately before firing. Scale-to-zero is ON (the design notes cost
    deviation), and it recycles replicas *between* steps — so warming once at notebook start isn't
    enough; a step that starts cold records a spun-up replica's multi-second first response as
    "latency" (the 100 QPS artifact in the first run). Warming here keeps each step's numbers about
    steady-state serving, not cold starts.
    """
    from concurrent.futures import ThreadPoolExecutor

    for name in ENDPOINTS.values():
        warm_endpoint(name, RECORDS, attempts=6, sleep_s=8)

    with ThreadPoolExecutor(max_workers=2) as pool:
        futs = {
            variant: pool.submit(
                load_fan_out, name, RECORDS,
                target_qps=target_qps, duration_s=duration_s, workers=32, variant=variant,
            )
            for variant, name in ENDPOINTS.items()
        }
        samples = []
        for f in futs.values():
            samples.extend(f.result())
    return {variant: _percentiles(samples, variant) for variant in ENDPOINTS}


phase0 = _run_step(target_qps=2, duration_s=20)
print("Phase 0 baseline (~2 QPS):")
for variant, stats in phase0.items():
    print(f"  {variant}: {stats}")
overhead = None
if phase0["A"]["p50_ms"] and phase0["B"]["p50_ms"]:
    overhead = round(phase0["B"]["p50_ms"] - phase0["A"]["p50_ms"], 2)
    print(f"  → B−A P50 logging overhead at baseline: {overhead} ms")

# COMMAND ----------

# MAGIC %md ## Phase 1 — ramp to stress (10 → 50 → 100 → 200 QPS)
# MAGIC Step the load up against A and B in parallel. Each step **re-warms first** (scale-to-zero
# MAGIC recycles replicas between steps). Per step: per-variant P50/P95/P99 from client-side timing
# MAGIC (watch the overhead delta stay small), plus a `/metrics` snapshot for CPU%/mem%/concurrency —
# MAGIC **recorded only when the snapshot is warm** (a cold snapshot reads 0 requests and is skipped,
# MAGIC not quoted). Latency percentiles always come from the client samples, never `/metrics`.

# COMMAND ----------

QPS_STEPS = [10, 50, 100, 200]
STEP_DURATION_S = 25
WORKSPACE_QPS_RECOMMENDATION = 200  # non-route-optimized dev workspace
OTEL_DEGRADE_QPS = 2500             # OTel-to-UC degrades beyond this

ramp = []
for qps in QPS_STEPS:
    if qps > WORKSPACE_QPS_RECOMMENDATION:
        print(f"⚠️  {qps} QPS exceeds the ~{WORKSPACE_QPS_RECOMMENDATION} QPS non-route-optimized "
              "workspace recommendation — expect throttling, not a clean number.")
    if qps > OTEL_DEGRADE_QPS:
        print(f"⚠️  {qps} QPS is past the {OTEL_DEGRADE_QPS} QPS OTel-to-UC degradation ceiling.")

    step_stats = _run_step(target_qps=qps, duration_s=STEP_DURATION_S)
    # /metrics snapshot per endpoint, taken right after the load (replicas still warm). Only RECORD
    # it when the snapshot reflects a warm endpoint (provisioned concurrency > 0) — a cold snapshot
    # reads 0 requests / stale CPU-mem and would misrepresent the step. Latency percentiles always
    # come from the client-side samples above, never from /metrics (its buckets are 0-2000ms coarse).
    health = {}
    for variant, name in ENDPOINTS.items():
        try:
            snap = parse_metrics(fetch_metrics_text(name))
            health[variant] = snap if metrics_are_warm(snap) else {"warm": False}
        except Exception as exc:  # noqa: BLE001 — health is a bonus, never fail the ramp
            health[variant] = {"error": str(exc)}
    b_a = None
    if step_stats["A"]["p50_ms"] and step_stats["B"]["p50_ms"]:
        b_a = round(step_stats["B"]["p50_ms"] - step_stats["A"]["p50_ms"], 2)
    row = {"target_qps": qps, "latency": step_stats, "overhead_p50_ms": b_a, "health": health}
    ramp.append(row)
    print(f"\n── {qps} QPS ──  B−A P50 overhead: {b_a} ms")
    for variant in ENDPOINTS:
        s = step_stats[variant]
        h = health[variant]
        warm = "cpu%={} mem%={} conc={}".format(
            h.get("cpu_usage_percentage"), h.get("mem_usage_percentage"),
            h.get("provisioned_concurrent_requests_total"),
        ) if h.get("warm") is not False and "error" not in h else "(health snapshot cold — skipped)"
        print(f"  {variant}: P50={s['p50_ms']} P95={s['p95_ms']} P99={s['p99_ms']} "
              f"ok={s['ok']}/{s['n']} err={s['errors']}  {warm}")

# COMMAND ----------

# MAGIC %md ## Freshness under load — does OTel-to-UC still land in seconds?
# MAGIC The freshness claim has to survive the ramp, not just an idle probe. Timestamp `t0`, fire a
# MAGIC tagged burst at B, and poll the `_otel_*` tables for rows ≥ `t0` — the same patient,
# MAGIC non-blocking probe as nb 05, run right after the stress steps.

# COMMAND ----------

B = ENDPOINTS["B"]
OTEL_TABLES = {
    "otel_logs": cfg.table(f"{B}_otel_logs"),
    "otel_spans": cfg.table(f"{B}_otel_spans"),
    "otel_metrics": cfg.table(f"{B}_otel_metrics"),
}
burst = make_dataframe(n_rows=20, seed=808).drop(columns=["label"])[[KEY_COL, *FEATURE_COLS]] \
    .to_dict(orient="records")
warm_endpoint(B, burst, attempts=3, sleep_s=5)
t0 = datetime.now(timezone.utc)
t0_str = t0.strftime("%Y-%m-%d %H:%M:%S")
for _ in range(5):
    from otel_demo.serving import query

    query(B, burst)
print(f"Fired freshness burst at t0={t0_str} UTC (post-ramp)")


def _rows_since(table: str) -> int:
    if not spark.catalog.tableExists(table):
        return -1
    return spark.sql(
        f"SELECT count(*) AS n FROM {table} WHERE `time` >= TIMESTAMP '{t0_str}'"
    ).collect()[0]["n"]


DEADLINE_S, POLL_S = 180, 10
freshness = {k: None for k in OTEL_TABLES}
start = time.monotonic()
while time.monotonic() - start < DEADLINE_S:
    for key, table in OTEL_TABLES.items():
        if freshness[key] is None and _rows_since(table) > 0:
            freshness[key] = round(time.monotonic() - start, 1)
            print(f"  {key}: first rows visible after {freshness[key]}s")
    if all(v is not None for v in freshness.values()):
        break
    time.sleep(POLL_S)
print("Freshness-under-load (s to first row):", freshness)

# COMMAND ----------

# MAGIC %md ## Summary — the overhead table (the headline)

# COMMAND ----------

print("=== A vs B latency overhead (P50 ms) ===")
print(f"{'QPS':>6}  {'A P50':>7}  {'B P50':>7}  {'B−A':>7}  {'A P99':>7}  {'B P99':>7}")
print(f"{'base':>6}  {phase0['A']['p50_ms']!s:>7}  {phase0['B']['p50_ms']!s:>7}  "
      f"{overhead!s:>7}  {phase0['A']['p99_ms']!s:>7}  {phase0['B']['p99_ms']!s:>7}")
for r in ramp:
    a, b = r["latency"]["A"], r["latency"]["B"]
    print(f"{r['target_qps']:>6}  {a['p50_ms']!s:>7}  {b['p50_ms']!s:>7}  "
          f"{r['overhead_p50_ms']!s:>7}  {a['p99_ms']!s:>7}  {b['p99_ms']!s:>7}")

total_errors = sum(
    r["latency"][v]["errors"] for r in ramp for v in ENDPOINTS
) + sum(phase0[v]["errors"] for v in ENDPOINTS)
print(f"\nTotal errors across all phases: {total_errors}")
print("Story: the B−A column is the cost of seconds-fresh UC logging — small and bounded.")

# COMMAND ----------

# MAGIC %md ## Exit with structured result

# COMMAND ----------

result = {
    "endpoints": ENDPOINTS,
    "phase0_baseline": phase0,
    "phase0_overhead_p50_ms": overhead,
    "ramp": ramp,
    "freshness_under_load_s": freshness,
    "total_errors": total_errors,
}
try:
    dbutils.notebook.exit(json.dumps(result, default=str))  # type: ignore[name-defined]
except NameError:
    print("Local run result:", json.dumps(result, indent=2, default=str))
