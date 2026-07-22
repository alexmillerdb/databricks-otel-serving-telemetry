# Databricks notebook source
# MAGIC %md
# MAGIC # 02 · Feature Store + Lakebase
# MAGIC
# MAGIC Stand up everything Lakebase the demo needs:
# MAGIC
# MAGIC 1. **FE feature table** — promote `entity_features_raw` (from `01`) to a Unity
# MAGIC    Catalog feature table with a **StringType** `entity_id` PK (never a timestamp PK
# MAGIC    → sidesteps the serving-hang bug, the design notes).
# MAGIC 2. **FE online store** — Lakebase-backed; publish the feature table for sub-ms
# MAGIC    FeatureLookup reads shared by all three endpoints.
# MAGIC 3. **Self-managed Lakebase project** — Variant C's `serving_logs` sink, with a
# MAGIC    `production` branch and a disposable `loadtest` branch.
# MAGIC 4. **Index + ANALYZE + EXPLAIN** on `serving_logs` (the dev/prod indexing-parity artifact).
# MAGIC 5. **Pooled-connection smoke test** — prove the driver-side pool works (cold TLS/auth
# MAGIC    dwarfs the insert; a warm pool is what makes writes fast).
# MAGIC
# MAGIC Runs from the IDE (serverless Databricks Connect) or as a serverless job.

# COMMAND ----------

# MAGIC %md ## Install newer libs
# MAGIC `w.postgres` (Autoscaling Lakebase) needs `databricks-sdk>=0.81`, newer than env
# MAGIC v5's 0.67. FE + psycopg for the online store and pooled writes. No-op locally where
# MAGIC the `featurestore`/`lakebase` groups are already installed.

# COMMAND ----------

# MAGIC %pip install -q "databricks-feature-engineering>=0.16" "databricks-sdk>=0.81" "psycopg[binary,pool]>=3.2"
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

from otel_demo import create_config_widgets, get_config, get_lakebase_config, get_spark, get_workspace_client
from otel_demo.features import KEY_COL

# Draws UC_CATALOG/UC_SCHEMA/RESOURCE_PREFIX widgets (Databricks only) so config resolves
# widget > env > default; no-op locally. See nb 07 for the full rationale.
create_config_widgets()

cfg = get_config()
lb = get_lakebase_config()
spark = get_spark()
w = get_workspace_client()

RAW_TABLE = cfg.table("entity_features_raw")
FEATURE_TABLE = cfg.table("entity_features")
ONLINE_TABLE = cfg.table("entity_features_online")
print(f"Feature table: {FEATURE_TABLE}")
print(f"Online store:  {lb.online_store}")
print(f"LB project:    {lb.project_id}")

# COMMAND ----------

# MAGIC %md ## 1 · Feature table (StringType PK, NOT NULL, CDF)
# MAGIC `create_table` promotes the raw Delta table into a UC feature table. NOT NULL on
# MAGIC the key + CDF are prerequisites should we later switch the online publish to a
# MAGIC live sync mode; harmless for the SNAPSHOT publish below.

# COMMAND ----------

from databricks.feature_engineering import FeatureEngineeringClient

fe = FeatureEngineeringClient(model_registry_uri="databricks-uc")

feature_df = spark.table(RAW_TABLE).drop("label")  # features only; label stays in raw

# Idempotent: create the feature table only if it doesn't already exist.
if not spark.catalog.tableExists(FEATURE_TABLE):
    fe.create_table(
        name=FEATURE_TABLE,
        primary_keys=[KEY_COL],
        df=feature_df,
        description="Entity features for the OTel serving telemetry demo (StringType PK).",
    )
else:
    fe.write_table(name=FEATURE_TABLE, df=feature_df, mode="merge")

spark.sql(f"ALTER TABLE {FEATURE_TABLE} ALTER COLUMN {KEY_COL} SET NOT NULL")
spark.sql(f"ALTER TABLE {FEATURE_TABLE} SET TBLPROPERTIES (delta.enableChangeDataFeed = true)")
print(f"Feature table ready: {spark.table(FEATURE_TABLE).count():,} rows")

# COMMAND ----------

# MAGIC %md ## 2 · Online store + publish
# MAGIC FE manages the Lakebase behind the online store. `ensure_online_store` creates it
# MAGIC only if absent (first create ~5 min). We publish SNAPSHOT — the demo's features are
# MAGIC static, so a one-time copy avoids an always-on sync pipeline. (Telemetry freshness,
# MAGIC not feature freshness, is what this demo measures.)

# COMMAND ----------

from otel_demo.lakebase import ensure_online_store

online_store = ensure_online_store(fe, name=lb.online_store, capacity="CU_1")

fe.publish_table(
    online_store=online_store,
    source_table_name=FEATURE_TABLE,
    online_table_name=ONLINE_TABLE,
    publish_mode="SNAPSHOT",
)
print(f"Published {FEATURE_TABLE} → {ONLINE_TABLE} (SNAPSHOT)")

# COMMAND ----------

# MAGIC %md ## 3 · Self-managed Lakebase project + branches
# MAGIC Variant C's `serving_logs` sink lives in a project we own. Scale-to-zero is disabled
# MAGIC on the endpoint (the design notes — cold starts pollute latency). A copy-on-write `loadtest`
# MAGIC branch (48h TTL) isolates the Phase-1 stress ramp from baseline data.

# COMMAND ----------

from otel_demo.lakebase import ensure_branch, ensure_project, read_write_endpoint

ensure_project(lb.project_id, w=w)
ensure_branch(
    lb.project_id, lb.loadtest_branch, source=lb.branch, ttl_seconds=172_800, w=w
)

ep = read_write_endpoint(lb.project_id, lb.branch, w=w)
print(f"Endpoint:    {ep.path}")
print(f"Host:        {ep.host}")
print(f"Pooled host: {ep.pooled_host}")

# COMMAND ----------

# MAGIC %md ## 4 · `serving_logs` schema, index, ANALYZE, EXPLAIN
# MAGIC Own the index from the start and confirm the planner uses it — pre-empts the
# MAGIC dev/prod seq-scan regression. The `EXPLAIN` output is the demo artifact.
# MAGIC
# MAGIC The planner only prefers an index once the table is large enough that a seq scan
# MAGIC is the more expensive plan, so we seed a realistic row count *then* ANALYZE — that
# MAGIC is exactly the dev/prod parity trap (an empty dev table hides the regression).
# MAGIC
# MAGIC > **IaC note:** a production-hardened setup grants to UC-group-backed Postgres roles, not
# MAGIC > per-user. Here the table is owned by the running identity; the group-backed-role step is
# MAGIC > the production hardening layer, documented not built.

# COMMAND ----------

from otel_demo.lakebase import get_connection_pool

# Pool on the driver against the DIRECT host. The server-side -pooler host
# rejects our rotating OAuth tokens (SASL), so a client-side pool is the right pattern;
# get_connection_pool mints a fresh token per physical connection to ride the 1h TTL.
pg_user = w.current_user.me().user_name
pool = get_connection_pool(ep.host, ep.path, user=pg_user, dbname=lb.database)

DDL = """
CREATE TABLE IF NOT EXISTS serving_logs (
    log_id       BIGSERIAL PRIMARY KEY,
    entity_id    TEXT NOT NULL,
    prediction   DOUBLE PRECISION,
    features     JSONB,
    endpoint     TEXT,
    request_ts   TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS serving_logs_entity_ts_idx
    ON serving_logs (entity_id, request_ts DESC);
"""

with pool.connection() as conn:
    conn.execute(DDL)
    # Seed a realistic volume so the planner's cost model reflects prod, not an empty
    # dev table. generate_series → one indexed lookup key spread across many rows.
    # Idempotent: only seed when the table is near-empty (re-runs don't keep growing it).
    if conn.execute("SELECT count(*) FROM serving_logs").fetchone()[0] < 1000:
        conn.execute(
            """
            INSERT INTO serving_logs (entity_id, prediction, endpoint)
            SELECT 'ent_' || lpad((g % 20000)::text, 6, '0'), random(), 'seed'
            FROM generate_series(1, 50000) AS g
            """
        )
    conn.execute("ANALYZE serving_logs")
    plan = conn.execute(
        "EXPLAIN SELECT * FROM serving_logs WHERE entity_id = %s "
        "ORDER BY request_ts DESC LIMIT 10",
        ("ent_000001",),
    ).fetchall()

plan_text = "\n".join(row[0] for row in plan)
print(plan_text)
uses_index = "Index" in plan_text and "Seq Scan" not in plan_text
print(f"\nIndex scan (not seq scan): {uses_index}")

# COMMAND ----------

# MAGIC %md ## 5 · Pooled write smoke test
# MAGIC Insert + read-back through the warm pool, and time it. The point: with a
# MAGIC pooled connection the insert is single-digit-ms; the expensive part (TLS/auth) was
# MAGIC paid once at pool build, not per request.

# COMMAND ----------

import json
import time

sample = {"f0": 0.1, "f1": -0.4}
t0 = time.perf_counter()
with pool.connection() as conn:
    row = conn.execute(
        "INSERT INTO serving_logs (entity_id, prediction, features, endpoint) "
        "VALUES (%s, %s, %s, %s) RETURNING log_id, request_ts",
        ("ent_000001", 0.87, json.dumps(sample), "smoke-test"),
    ).fetchone()
insert_ms = (time.perf_counter() - t0) * 1000

with pool.connection() as conn:
    count = conn.execute(
        "SELECT count(*) FROM serving_logs WHERE entity_id = %s", ("ent_000001",)
    ).fetchone()[0]

print(f"Inserted log_id={row[0]} at {row[1]} in {insert_ms:.1f} ms (pooled)")
print(f"Rows for ent_000001: {count}")
pool.close()

# COMMAND ----------

# MAGIC %md ## Exit with structured result

# COMMAND ----------

result = {
    "feature_table": FEATURE_TABLE,
    "online_store": lb.online_store,
    "online_table": ONLINE_TABLE,
    "project_id": lb.project_id,
    "endpoint_path": ep.path,
    "host": ep.host,
    "pooled_host": ep.pooled_host,
    "loadtest_branch": lb.loadtest_branch,
    "index_scan_ok": uses_index,
    "pooled_insert_ms": round(insert_ms, 1),
}
try:
    dbutils.notebook.exit(json.dumps(result))  # type: ignore[name-defined]  # runtime-injected
except NameError:
    print("Local run result:", json.dumps(result, indent=2))
