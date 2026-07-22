# Databricks notebook source
# MAGIC %md
# MAGIC # 04 · Endpoint A — baseline (no logging)
# MAGIC
# MAGIC Stand up the **first of three** serving endpoints. All three serve the *same*
# MAGIC artifact `rf_risk_serving@prod` (nb `03`) and differ only by config — so latency
# MAGIC deltas across A/B/C are attributable to the logging path alone.
# MAGIC
# MAGIC **Variant A is the control:** no tracing export, no Lakebase sink. Just predict +
# MAGIC FeatureLookup-free scoring. Its P50/P99 is the baseline that B's trace overhead and
# MAGIC C's sink overhead get measured against (nb `07/08`).
# MAGIC
# MAGIC Runs from the IDE (CLI profile) or as a serverless job.

# COMMAND ----------

# MAGIC %md ## Install libs
# MAGIC The SDK's `serving` module (create/update endpoints) needs `databricks-sdk>=0.81`,
# MAGIC newer than env v5's 0.67. `mlflow>=3.12` to resolve the `@prod` version. No-op locally.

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

from otel_demo import create_config_widgets, get_config
from otel_demo.features import FEATURE_COLS, KEY_COL, make_dataframe
from otel_demo.serving import endpoint_name, ensure_endpoint, prod_version, query

# Draws UC_CATALOG/UC_SCHEMA/RESOURCE_PREFIX widgets (Databricks only) so config resolves
# widget > env > default; no-op locally. See nb 07 for the full rationale.
create_config_widgets()

cfg = get_config()
SERVE_MODEL = cfg.model("rf_risk_serving")
VERSION = prod_version(SERVE_MODEL)
ENDPOINT = endpoint_name("a")

print(f"Serve model: {SERVE_MODEL}")
print(f"@prod ver:   {VERSION}")
print(f"Endpoint:    {ENDPOINT}")

# COMMAND ----------

# MAGIC %md ## Create (or update) the baseline endpoint
# MAGIC `OTEL_DEMO_VARIANT=A` tags telemetry; **no `LOG_SINK`** → the pyfunc's Lakebase path
# MAGIC stays dormant; **no `telemetry_config`** → nothing persisted to UC. This is the pure
# MAGIC control. First create takes ~5–15 min (`create_and_wait` blocks until READY).
# MAGIC
# MAGIC > **Re-run this after re-logging a new `@prod` version** (e.g. the §6.5 v6 upgrade): `VERSION`
# MAGIC > resolves `@prod` dynamically, so `ensure_endpoint` does a zero-downtime
# MAGIC > `update_config_and_wait` onto the new version — keeping A byte-identical to B so the A↔B
# MAGIC > latency delta stays the logging path only, never a code difference. (A keeps exporters OFF,
# MAGIC > so it needs no `MODEL_VERSION`/`OTEL_DEMO_ENDPOINT` tags — those only matter for exported
# MAGIC > telemetry, which A doesn't emit.)
# MAGIC
# MAGIC > **Scale-to-zero is ON here — a deliberate deviation from the design notes** (which says OFF so
# MAGIC > cold starts don't pollute latency). Chosen to avoid paying for an always-on dev
# MAGIC > endpoint between sessions. **Consequence:** nb `07/08` MUST warm the endpoint (fire
# MAGIC > throwaway requests) and exclude cold-start latency before measuring, or the baseline
# MAGIC > numbers are dishonest.

# COMMAND ----------

endpoint = ensure_endpoint(
    ENDPOINT,
    model_fqn=SERVE_MODEL,
    version=VERSION,
    env_vars={"OTEL_DEMO_VARIANT": "A"},  # no telemetry_config, no LOG_SINK, no OTEL_EXPORT_ENABLED
    scale_to_zero=True,      # the design notes deviation (cost); warm before measuring in 07/08
)

ready = endpoint.state.ready.value if endpoint.state and endpoint.state.ready else None
served = endpoint.config.served_entities[0] if endpoint.config else None
print(f"State: ready={ready} config_update="
      f"{endpoint.state.config_update.value if endpoint.state and endpoint.state.config_update else None}")
print(f"Served entity: name={served.name if served else None} "
      f"version={served.entity_version if served else None}")

# Assert the served entity actually pins the @prod version we resolved (same-artifact guarantee).
assert served is not None and served.entity_version == VERSION, "served version != @prod version"

# COMMAND ----------

# MAGIC %md ## Smoke query
# MAGIC Fire 5 rows and assert 5 risk probabilities in [0,1]. With scale-to-zero ON the first
# MAGIC call may hit a cold replica (404/503) — retry briefly. This first query also warms the
# MAGIC endpoint for any immediate follow-on.

# COMMAND ----------

import time

records = make_dataframe(n_rows=5, seed=11).drop(columns=["label"])[[KEY_COL, *FEATURE_COLS]] \
    .to_dict(orient="records")

preds = None
last_err = None
for attempt in range(6):  # ~ up to 60s of cold-start retries
    try:
        preds = query(ENDPOINT, records)
        break
    except Exception as exc:  # noqa: BLE001 — cold replica returns 404/503 transiently
        last_err = exc
        print(f"query attempt {attempt + 1} failed ({type(exc).__name__}); retrying...")
        time.sleep(10)

assert preds is not None, f"endpoint never answered: {last_err}"
# predictions come back as [{"prediction": p}, ...] (pyfunc returns a DataFrame)
scores = [row["prediction"] if isinstance(row, dict) else row for row in preds]
assert len(scores) == 5, f"expected 5 predictions, got {len(scores)}"
assert all(0.0 <= float(s) <= 1.0 for s in scores), f"risk probs out of [0,1]: {scores}"
print("Smoke query OK:", [round(float(s), 3) for s in scores])

# COMMAND ----------

# MAGIC %md ## Exit with structured result

# COMMAND ----------

result = {
    "endpoint": ENDPOINT,
    "serve_model": SERVE_MODEL,
    "model_version": VERSION,
    "ready": ready,
    "scale_to_zero": True,
    "smoke_ok": preds is not None,
    "n_preds": len(scores),
}
try:
    dbutils.notebook.exit(json.dumps(result))  # type: ignore[name-defined]  # runtime-injected
except NameError:
    print("Local run result:", json.dumps(result, indent=2))
