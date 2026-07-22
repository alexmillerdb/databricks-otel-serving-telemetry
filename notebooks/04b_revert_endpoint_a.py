# Databricks notebook source
# MAGIC %md
# MAGIC # 04b · Revert endpoint A to a pure no-logging baseline
# MAGIC
# MAGIC While exploring the Serving UI, AI Gateway *usage tracking* + *inference tables and
# MAGIC telemetry* got enabled on `otel_serving_demo_a`. But **A is the control** — its P50/P99
# MAGIC is the baseline that B's telemetry overhead and C's sink overhead are measured against
# MAGIC. If A logs, the comparison is no longer "logging path only." This notebook
# MAGIC restores A to no logging.
# MAGIC
# MAGIC Two halves must be cleared, and they behave differently:
# MAGIC - **`ai_gateway`** (usage tracking / inference-table toggle) — clearable on a live
# MAGIC   endpoint via `put_ai_gateway` (~20–40s). Handled by `revert_baseline`.
# MAGIC - **`telemetry_config`** (the `<endpoint>_payload` table) — **create-time only**, no update
# MAGIC   path. If set, the honest fix is **delete + recreate** A clean.
# MAGIC
# MAGIC The notebook inspects A's live state and does whichever is needed (idempotent — a no-op
# MAGIC if A is already clean). Runs from the IDE or as a serverless job.

# COMMAND ----------

# MAGIC %pip install -q "databricks-sdk>=0.81" "mlflow>=3.12"
# MAGIC %restart_python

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

from otel_demo import create_config_widgets, get_config, get_workspace_client
from otel_demo.features import FEATURE_COLS, KEY_COL, make_dataframe
from otel_demo.serving import ensure_endpoint, endpoint_name, prod_version, query, revert_baseline

# Draws UC_CATALOG/UC_SCHEMA/RESOURCE_PREFIX widgets (Databricks only) so config resolves
# widget > env > default; no-op locally. See nb 07 for the full rationale.
create_config_widgets()

cfg = get_config()
w = get_workspace_client()
SERVE_MODEL = cfg.model("rf_risk_serving")
ENDPOINT = endpoint_name("a")
print(f"Endpoint: {ENDPOINT}")

# COMMAND ----------

# MAGIC %md ## Inspect A's live logging state

# COMMAND ----------

ep = w.serving_endpoints.get(ENDPOINT)
ag = ep.ai_gateway
usage_on = bool(ag and ag.usage_tracking_config and ag.usage_tracking_config.enabled)
ag_infer_on = bool(ag and ag.inference_table_config and ag.inference_table_config.enabled)
telemetry_on = ep.telemetry_config is not None

print(f"ai_gateway.usage_tracking: {usage_on}")
print(f"ai_gateway.inference_table: {ag_infer_on}")
print(f"telemetry_config set:       {telemetry_on}")
if telemetry_on:
    print(f"  payload table: {ep.telemetry_config.inference_table_config.name}")

# COMMAND ----------

# MAGIC %md ## Clear the `ai_gateway` half (live update, if set)

# COMMAND ----------

if usage_on or ag_infer_on:
    revert_baseline(ENDPOINT, w=w)
    print("ai_gateway usage tracking / inference tables disabled.")
else:
    print("ai_gateway already clean — nothing to do.")

# COMMAND ----------

# MAGIC %md ## Clear `telemetry_config` (delete + recreate, if set)
# MAGIC `telemetry_config` has no update path, so if it's set we recreate A clean. Same artifact
# MAGIC (`@prod`, same version) → the baseline model is unchanged; A is just briefly unavailable
# MAGIC while it re-provisions (fine for a dev demo).

# COMMAND ----------

VERSION = prod_version(SERVE_MODEL)

if telemetry_on:
    print(f"Deleting {ENDPOINT} to clear telemetry_config...")
    w.serving_endpoints.delete(ENDPOINT)
    print("Recreating clean (no telemetry, no usage tracking)...")
    # ensure_endpoint creates a pure baseline: served entity + traffic + the variant tag only.
    # No telemetry_config (this helper never sets it) and no ai_gateway block (put_ai_gateway
    # is never called on a fresh create), so A comes back a clean control.
    ep = ensure_endpoint(
        ENDPOINT,
        model_fqn=SERVE_MODEL,
        version=VERSION,
        env_vars={"OTEL_DEMO_VARIANT": "A"},
        scale_to_zero=True,
    )
    print("Recreated.")
else:
    print("telemetry_config already clear — no recreate needed.")
    ep = w.serving_endpoints.get(ENDPOINT)

# COMMAND ----------

# MAGIC %md ## Assert A is a pure baseline again

# COMMAND ----------

ep = w.serving_endpoints.get(ENDPOINT)
ag = ep.ai_gateway
usage_final = bool(ag and ag.usage_tracking_config and ag.usage_tracking_config.enabled)
telemetry_final = ep.telemetry_config is not None
print(f"Final: telemetry_config={telemetry_final} usage_tracking={usage_final}")
assert not telemetry_final, "telemetry_config still set on baseline A"
assert not usage_final, "usage tracking still on for baseline A"
print("Endpoint A is a pure no-logging baseline again.")

# COMMAND ----------

# MAGIC %md ## Smoke query

# COMMAND ----------

import time

records = make_dataframe(n_rows=5, seed=11).drop(columns=["label"])[[KEY_COL, *FEATURE_COLS]] \
    .to_dict(orient="records")
preds = None
for attempt in range(6):
    try:
        preds = query(ENDPOINT, records)
        break
    except Exception as exc:  # noqa: BLE001 — cold replica returns 404/503 transiently
        print(f"query attempt {attempt + 1} failed ({type(exc).__name__}); retrying...")
        time.sleep(10)
assert preds is not None, "endpoint never answered after revert"
scores = [row["prediction"] if isinstance(row, dict) else row for row in preds]
assert len(scores) == 5 and all(0.0 <= float(s) <= 1.0 for s in scores)
print("Smoke query OK:", [round(float(s), 3) for s in scores])

# COMMAND ----------

result = {
    "endpoint": ENDPOINT,
    "telemetry_cleared": not telemetry_final,
    "usage_tracking_off": not usage_final,
    "recreated": telemetry_on,
    "smoke_ok": preds is not None,
}
try:
    dbutils.notebook.exit(json.dumps(result))  # type: ignore[name-defined]  # runtime-injected
except NameError:
    print("Local run result:", json.dumps(result, indent=2))
