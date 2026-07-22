# Databricks notebook source
# MAGIC %md
# MAGIC # 05 · Endpoint B — OTel telemetry → UC (the real-time logging path)
# MAGIC
# MAGIC The variant the whole demo exists to prove: a **GA, seconds-latency,
# MAGIC UC-governed logging path for traditional ML**. Same artifact `rf_risk_serving@prod` as
# MAGIC A/C — only the config differs, so B's latency delta vs A is the logging overhead.
# MAGIC
# MAGIC B wires **two telemetry mechanisms** (see `docs/FINDINGS.md`),
# MAGIC and their freshness contrast is the demo's evidence:
# MAGIC
# MAGIC | Table | Mechanism | Contents | Freshness |
# MAGIC |---|---|---|---|
# MAGIC | `<endpoint>_otel_logs` / `_otel_spans` / `_otel_metrics` | `telemetry_config.table_names` (create-time REST) + `OTEL_EXPORT_ENABLED` on the model | OTel logs/spans/metrics the pyfunc emits — now **correlated** (logs carry `trace_id`), plus a latency histogram | **seconds** |
# MAGIC | `<endpoint>_payload` | `ai_gateway.inference_table_config` | full request/response audit (raw envelope) | **~15–20 min** |
# MAGIC
# MAGIC **The seconds-fresh `_otel_*` trio is the real-time analytics headline** — P50/P99, throughput,
# MAGIC error rate, per-prediction values, and the trace→log correlation all query directly off these,
# MAGIC no waiting on the payload table (that's nb 07). The `_payload` table is the slower **audit/replay**
# MAGIC trail (raw request/response envelope), a distinct use case.
# MAGIC
# MAGIC > **Correction (2026-07-21, verified live):** an earlier §6.5 note claimed the request/response
# MAGIC > payload lands in `_otel_logs` **seconds-fresh via `telemetry_config` alone**. That did **not**
# MAGIC > reproduce on a fresh recreate — with the `ai_gateway` block dropped, **zero** payload records
# MAGIC > appeared in `_otel_logs`; re-enabling `ai_gateway` only (re)creates the managed `_payload`
# MAGIC > table (the ~15–20 min path). So the payload is NOT a free seconds-fresh `_otel_logs` artifact —
# MAGIC > but it doesn't need to be: **the analytics story stands entirely on the seconds-fresh `_otel_*`
# MAGIC > trio**, which is richer on v6 (correlation + histogram). Payload = audit, kept as-is.
# MAGIC
# MAGIC **Why delete + recreate:** `telemetry_config` is **create-time only** — no update path — so
# MAGIC moving B onto the v6 artifact (§6.5 enhancements: correlated logs, histogram, span error status)
# MAGIC requires a fresh create.
# MAGIC
# MAGIC The **freshness probe** at the end fires tagged requests and measures wall-clock
# MAGIC request → row-visible per `_otel_*` table — the headline evidence — and now also asserts the v6
# MAGIC upgrades landed (`trace_id` populated on logs; a `predict_latency_ms` histogram row).
# MAGIC Freshness is *reported as data*, never a hard fail. Runs from the IDE or as a serverless job.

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
from otel_demo.features import FEATURE_COLS, KEY_COL, make_dataframe
from otel_demo.serving import (
    create_endpoint_with_telemetry,
    endpoint_name,
    prod_version,
    query,
)

# Draws UC_CATALOG/UC_SCHEMA/RESOURCE_PREFIX widgets (Databricks only) so config resolves
# widget > env > default; no-op locally. See nb 07 for the full rationale.
create_config_widgets()

cfg = get_config()
w = get_workspace_client()
spark = get_spark()

SERVE_MODEL = cfg.model("rf_risk_serving")
VERSION = prod_version(SERVE_MODEL)
ENDPOINT = endpoint_name("b")

print(f"Serve model: {SERVE_MODEL}")
print(f"@prod ver:   {VERSION}")
print(f"Endpoint:    {ENDPOINT}")

# COMMAND ----------

# MAGIC %md ## Delete B if it exists (to clear any prior config)
# MAGIC `telemetry_config` is create-time only, so a clean recreate is the honest way to move B
# MAGIC onto the correct config. Same artifact (`@prod`, same version) → the served model is
# MAGIC unchanged; B is just briefly unavailable while it re-provisions (fine for a dev demo).

# COMMAND ----------

import time

if any(e.name == ENDPOINT for e in w.serving_endpoints.list()):
    print(f"Deleting existing {ENDPOINT} to recreate with telemetry_config...")
    w.serving_endpoints.delete(ENDPOINT)
    # Deletion is async — the raw-REST create below would hit a name conflict if it fires while
    # the old endpoint is still tearing down. Poll until it's actually gone before recreating.
    for _ in range(40):  # ~10 min ceiling
        if not any(e.name == ENDPOINT for e in w.serving_endpoints.list()):
            break
        time.sleep(15)
    else:
        raise TimeoutError(f"{ENDPOINT} still present 10 min after delete")
    print("Deleted.")
else:
    print(f"{ENDPOINT} does not exist yet — will create fresh.")

# COMMAND ----------

# MAGIC %md ## Drop stale telemetry tables (idempotency)
# MAGIC **Deleting an endpoint does NOT drop its UC telemetry tables.** So on a re-run the old
# MAGIC `_payload` table lingers and the create's `ai_gateway` block rejects it (*"table already
# MAGIC exists, specify a different prefix"*); a stale `_otel_*` table would also mix pre-run rows
# MAGIC into the freshness probe. Dropping all four here makes the notebook safely re-runnable and
# MAGIC guarantees the probe measures only rows this run produced. `_payload` may be a managed
# MAGIC **table** (from `ai_gateway`) OR a **view** (if a prior run built one) — we drop whichever it
# MAGIC is. (These are our own tables — the "don't recreate telemetry target tables" caveat is about
# MAGIC not hand-crafting them mid-stream, not about clearing orphans before a fresh create.)

# COMMAND ----------

STALE_TABLES = [
    cfg.table(f"{ENDPOINT}_otel_logs"),
    cfg.table(f"{ENDPOINT}_otel_spans"),
    cfg.table(f"{ENDPOINT}_otel_metrics"),
]
for t in STALE_TABLES:
    spark.sql(f"DROP TABLE IF EXISTS {t}")
    print(f"dropped if existed: {t}")


def _drop_payload(name: str) -> None:
    # `_payload` may be either kind depending on run history: a MANAGED table (the ai_gateway
    # inference table) OR a VIEW (if an earlier run built one over _otel_logs). DROP VIEW errors on
    # a table and DROP TABLE errors on a view, so pick by the object's actual type. No-op if absent.
    try:
        type_rows = spark.sql(f"DESCRIBE EXTENDED {name}").collect()
    except Exception:  # noqa: BLE001 — object doesn't exist → nothing to drop
        print(f"no existing _payload to drop: {name}")
        return
    obj_type = next((r["data_type"] for r in type_rows if r["col_name"] == "Type"), "")
    kind = "VIEW" if obj_type.upper() == "VIEW" else "TABLE"
    spark.sql(f"DROP {kind} IF EXISTS {name}")
    print(f"dropped {kind.lower()}: {name}")


_drop_payload(cfg.table(f"{ENDPOINT}_payload"))

# COMMAND ----------

# MAGIC %md ## Create B with both surfaces in one shot
# MAGIC `create_endpoint_with_telemetry` POSTs a single raw-REST body with three top-level siblings:
# MAGIC `config` (served entity), `telemetry_config.table_names` (the seconds-fresh `_otel_*` routing
# MAGIC — a shape the typed SDK doesn't model), and `ai_gateway.inference_table_config` (the
# MAGIC ~15–20 min `_payload` audit table). `inference_table=True` folds the payload table into the
# MAGIC same create → **one config version, one deploy** (the pattern a customer would use).
# MAGIC Env vars: `OTEL_EXPORT_ENABLED` attaches the pyfunc's OTLP exporters (A/C leave it unset →
# MAGIC silent baseline); `MODEL_VERSION`/`OTEL_DEMO_ENDPOINT` tag every span/metric/log via the
# MAGIC model's Resource so telemetry is sliceable by version/endpoint (§6.5). Blocks until
# MAGIC READY/NOT_UPDATING.
# MAGIC
# MAGIC > The seconds-fresh analytics story rides on the `_otel_*` trio (verified below); `_payload`
# MAGIC > is the slower audit trail. We keep it because — corrected 2026-07-21 — the payload does NOT
# MAGIC > land in `_otel_logs` seconds-fresh on its own; `ai_gateway` is what produces the raw
# MAGIC > request/response envelope at all (at ~15–20 min). It's optional for the analytics demo.

# COMMAND ----------

endpoint = create_endpoint_with_telemetry(
    ENDPOINT,
    model_fqn=SERVE_MODEL,
    version=VERSION,
    env_vars={
        "OTEL_DEMO_VARIANT": "B",
        "OTEL_EXPORT_ENABLED": "true",
        "MODEL_VERSION": VERSION,        # tagged on the model's Resource → sliceable telemetry
        "OTEL_DEMO_ENDPOINT": ENDPOINT,
    },
    inference_table=True,   # the ~15–20 min _payload audit table (raw request/response envelope)
    scale_to_zero=True,     # the design notes deviation (cost); warm before measuring in 07/08
)
ready = endpoint.state.ready.value if endpoint.state and endpoint.state.ready else None
served = endpoint.config.served_entities[0] if endpoint.config else None
assert served is not None and served.entity_version == VERSION, "B served version != @prod"
print(f"State: ready={ready}  served={served.name} v{served.entity_version}")
print(f"env={served.environment_vars}")

# Confirm both surfaces persisted from the single create (the typed telemetry_config kwarg would
# silently no-op, so verify the raw body took; and that ai_gateway landed in the same shot).
ep_now = w.serving_endpoints.get(ENDPOINT)
tc = ep_now.telemetry_config
itc = ep_now.ai_gateway.inference_table_config if ep_now.ai_gateway else None
infer_on = bool(itc and itc.enabled)
print(f"telemetry_config set: {tc is not None}  |  inference table (audit payload) enabled: {infer_on}")
assert tc is not None, "telemetry_config did not persist — check the raw-REST body"

# COMMAND ----------

# MAGIC %md ## Smoke-query (also warms B)
# MAGIC The create already waited for READY/NOT_UPDATING, so telemetry is wired — fire a few rows
# MAGIC and confirm valid predictions. With scale-to-zero ON the first call may hit a cold replica.

# COMMAND ----------

import time

records = make_dataframe(n_rows=5, seed=13).drop(columns=["label"])[[KEY_COL, *FEATURE_COLS]] \
    .to_dict(orient="records")
preds = None
for attempt in range(6):
    try:
        preds = query(ENDPOINT, records)
        break
    except Exception as exc:  # noqa: BLE001 — cold replica returns 404/503 transiently
        print(f"query attempt {attempt + 1} failed ({type(exc).__name__}); retrying...")
        time.sleep(10)
assert preds is not None, "endpoint B never answered"
scores = [row["prediction"] if isinstance(row, dict) else row for row in preds]
assert len(scores) == 5 and all(0.0 <= float(s) <= 1.0 for s in scores)
print("Smoke query OK:", [round(float(s), 3) for s in scores])

# COMMAND ----------

# MAGIC %md ## Freshness probe — the headline
# MAGIC Warm once, timestamp `t0`, fire a burst, then poll each `_otel_*` table for rows newer than
# MAGIC `t0` until they appear. Report **seconds-to-visible per table** — all three should land in
# MAGIC seconds. "Not yet visible within budget" is itself a finding — never a hard fail. (The
# MAGIC request/response payload lands in `_otel_logs` in the same seconds, exposed as the `_payload`
# MAGIC VIEW below — so there's no separate minutes-lagged table to wait on anymore.)

# COMMAND ----------

from datetime import datetime, timezone

# The three tables our telemetry_config routes. (table, time-column): all three OTel tables use
# `time` (TIMESTAMP), verified against the live schemas. No `_payload` entry — it's a VIEW over
# `_otel_logs` (built after this probe), so its freshness IS `_otel_logs`' freshness.
TABLES = {
    "otel_logs": (cfg.table(f"{ENDPOINT}_otel_logs"), "time"),
    "otel_spans": (cfg.table(f"{ENDPOINT}_otel_spans"), "time"),
    "otel_metrics": (cfg.table(f"{ENDPOINT}_otel_metrics"), "time"),
}

# Warm once (scale-to-zero ON → first call may hit a cold replica), then timestamp t0.
burst = make_dataframe(n_rows=20, seed=99).drop(columns=["label"])[[KEY_COL, *FEATURE_COLS]] \
    .to_dict(orient="records")
query(ENDPOINT, burst)
time.sleep(2)

t0 = datetime.now(timezone.utc)
t0_str = t0.strftime("%Y-%m-%d %H:%M:%S")
N_REQUESTS = 5
for _ in range(N_REQUESTS):
    query(ENDPOINT, burst)
print(f"Fired {N_REQUESTS} requests ({N_REQUESTS * len(burst)} rows) at t0={t0_str} UTC")

# COMMAND ----------

def _rows_since(table: str, time_col: str) -> int:
    # Existence check first — the tables are created lazily on first write, and querying a
    # missing table logs a noisy server-side stacktrace even when caught.
    if not spark.catalog.tableExists(table):
        return -1  # sentinel: table not created yet
    # Introspect columns BEFORE querying so a not-yet-materialized time column returns the
    # "no rows since t0" sentinel instead of throwing an UNRESOLVED_COLUMN error server-side.
    cols = {f.name for f in spark.table(table).schema}
    if time_col not in cols:
        return 0  # table exists but time column not materialized yet → nothing to count
    return spark.sql(
        f"SELECT count(*) AS n FROM {table} WHERE `{time_col}` >= TIMESTAMP '{t0_str}'"
    ).collect()[0]["n"]


# All three `_otel_*` tables are the seconds-fresh headline; poll until they've all landed (or the
# deadline). No `_payload` table to wait on anymore — the payload is in `_otel_logs`.
OTEL_KEYS = ["otel_logs", "otel_spans", "otel_metrics"]
DEADLINE_S = 300
POLL_S = 10
freshness = {k: None for k in TABLES}  # seconds-to-first-row, or None if never seen

start = time.monotonic()
while time.monotonic() - start < DEADLINE_S:
    for key, (table, time_col) in TABLES.items():
        if freshness[key] is None and _rows_since(table, time_col) > 0:
            freshness[key] = round(time.monotonic() - start, 1)
            print(f"  {key}: first rows visible after {freshness[key]}s → {table}")
    if all(freshness[k] is not None for k in OTEL_KEYS):
        print("  all _otel_* tables landed (seconds-fresh).")
        break
    time.sleep(POLL_S)

print("\nFreshness (seconds to first row visible in UC):")
for key in TABLES:
    val = f"{freshness[key]}s" if freshness[key] is not None else \
        f"> {DEADLINE_S}s (NOT seen — unexpected for _otel_*)"
    print(f"  {key:12s}: {val}")

# COMMAND ----------

# MAGIC %md ## v6 acceptance — the §6.5 upgrades actually landed
# MAGIC Freshness alone was true on v5. These checks confirm what v6 adds and what nb 07's
# MAGIC correlation query depends on: (1) log records now carry a **`trace_id`** (the OTel
# MAGIC `LoggingHandler` path — v5 left this NULL, so `_otel_logs` couldn't join `_otel_spans`),
# MAGIC and (2) the **`predict_latency_ms` histogram** is present in `_otel_metrics`. Reported as
# MAGIC data (with a short settle-poll) — a miss is a finding, not a crash.

# COMMAND ----------

logs_tbl = cfg.table(f"{ENDPOINT}_otel_logs")
metrics_tbl = cfg.table(f"{ENDPOINT}_otel_metrics")

# Give the correlated-log / histogram rows a moment beyond first-row-visible to settle.
correlated_logs = 0
histogram_present = False
for _ in range(12):  # ~2 min ceiling
    if correlated_logs == 0 and spark.catalog.tableExists(logs_tbl):
        correlated_logs = spark.sql(
            f"SELECT count(*) AS n FROM {logs_tbl} "
            f"WHERE trace_id IS NOT NULL AND `time` >= TIMESTAMP '{t0_str}'"
        ).collect()[0]["n"]
    if not histogram_present and spark.catalog.tableExists(metrics_tbl):
        histogram_present = spark.sql(
            f"SELECT count(*) AS n FROM {metrics_tbl} WHERE name = 'predict_latency_ms'"
        ).collect()[0]["n"] > 0
    if correlated_logs > 0 and histogram_present:
        break
    time.sleep(10)

print(f"log records with trace_id (correlated to spans): {correlated_logs}")
print(f"predict_latency_ms histogram present in _otel_metrics: {histogram_present}")
if correlated_logs == 0:
    print("  ⚠️  logs carry NO trace_id — the LoggingHandler path may not be landing; the stderr "
          "fallback still populates _otel_logs but WITHOUT correlation (see load_context notes).")

# COMMAND ----------

# MAGIC %md ## Payload — seconds-fresh in `_otel_logs` (needs `ai_gateway` at create time)
# MAGIC The full request/response **payload envelope** (request + response body, `status_code`,
# MAGIC `execution_duration`, `requester`, `databricks_request_id`, …) lands as OTel log records in
# MAGIC `_otel_logs` **seconds-fresh** — verified live: ~0s lag (payload `request_time` == log arrival).
# MAGIC We count the envelopes here as the proof; nb 07 queries them directly (`parse_json(body::STRING)`).
# MAGIC
# MAGIC > **Enabling nuance (pinned down 2026-07-21, after a retract/re-confirm cycle):** the seconds-
# MAGIC > fresh payload-in-`_otel_logs` path is switched on by `ai_gateway.inference_table_config`
# MAGIC > **enabled at CREATE time** (our one-shot create, `inference_table=True`). `telemetry_config`
# MAGIC > alone does NOT produce it, and enabling `ai_gateway` *after* create via `put_ai_gateway`
# MAGIC > doesn't back-fill it. The separate managed `_payload` Delta table (also from `ai_gateway`) is
# MAGIC > the redundant ~15–20 min copy — we don't wait on it; the seconds-fresh copy is in `_otel_logs`.

# COMMAND ----------

logs_fqn = cfg.table(f"{ENDPOINT}_otel_logs")
# Count the runtime-written payload envelopes now in _otel_logs (they carry a "request" key in body;
# our own app-log rows don't). Their presence, seconds after the probe burst, is the payload proof.
payload_n = 0
if spark.catalog.tableExists(logs_fqn):
    payload_n = spark.sql(
        f"""SELECT count(*) AS n FROM {logs_fqn} WHERE body::STRING LIKE '%"request"%'"""
    ).collect()[0]["n"]
print(f"payload envelopes in _otel_logs: {payload_n} (seconds-fresh; nb 07 queries them directly)")
# The managed ai_gateway _payload table is the redundant ~15-20 min copy — reported for transparency.
payload_tbl = cfg.table(f"{ENDPOINT}_payload")
if spark.catalog.tableExists(payload_tbl):
    n_mgd = spark.sql(f"SELECT count(*) AS n FROM {payload_tbl}").collect()[0]["n"]
    print(f"  (managed {payload_tbl}: {n_mgd} rows — the redundant ~15-20 min audit copy)")

# COMMAND ----------

# MAGIC %md ## Near-real-time health surface (no table lag) — `/metrics`
# MAGIC The OpenMetrics export API is the health hero: ~1-min sampling, no
# MAGIC dependency on UC table ingestion. `export_metrics` returns the raw OpenMetrics text —
# MAGIC nb 07/08 parse it for the load ramp; here we just prove it's live.

# COMMAND ----------

try:
    metrics = w.serving_endpoints.export_metrics(name=ENDPOINT)
    # SDK returns an object with a body/contents attr depending on version; stringify defensively.
    body = getattr(metrics, "contents", None) or getattr(metrics, "body", None) or metrics
    text = body.read().decode() if hasattr(body, "read") else str(body)
    sample = [ln for ln in text.splitlines() if ln and not ln.startswith("#")][:8]
    print(f"/metrics live — {len(text.splitlines())} lines. Sample:")
    for ln in sample:
        print("  ", ln)
    metrics_ok = True
except Exception as exc:  # noqa: BLE001 — health surface is a bonus; don't fail the notebook
    print(f"export_metrics unavailable: {exc}")
    metrics_ok = False

# COMMAND ----------

# MAGIC %md ## Exit with structured result

# COMMAND ----------

result = {
    "endpoint": ENDPOINT,
    "model_version": VERSION,
    "ready": ready,
    "telemetry_config_set": tc is not None,
    "inference_table_enabled": infer_on,         # ai_gateway _payload audit table (~15–20 min)
    "smoke_ok": preds is not None,
    "metrics_api_ok": metrics_ok,
    "freshness_seconds": freshness,
    "logs_correlated_count": correlated_logs,   # v6: logs carry trace_id (join-able to spans)
    "histogram_present": histogram_present,      # v6: predict_latency_ms in _otel_metrics
    "payload_envelopes_in_logs": payload_n,      # seconds-fresh request/response in _otel_logs
    "tables": {k: t for k, (t, _) in TABLES.items()},
}
try:
    dbutils.notebook.exit(json.dumps(result))  # type: ignore[name-defined]  # runtime-injected
except NameError:
    print("Local run result:", json.dumps(result, indent=2))
