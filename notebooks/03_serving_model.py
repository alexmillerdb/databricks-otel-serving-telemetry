# Databricks notebook source
# MAGIC %md
# MAGIC # 03 · The one servable pyfunc (A/B/C share this artifact)
# MAGIC
# MAGIC Wrap the base RandomForest (`rf_risk@prod` from `01`) in a custom pyfunc instrumented
# MAGIC with the **OpenTelemetry SDK** (spans with error status + a `prediction_count` counter +
# MAGIC a `predict_latency_ms` histogram + `logging` through an OTel `LoggingHandler` so logs carry
# MAGIC trace/span IDs and join to spans — the design notes) plus an **env-gated** Lakebase sink, then
# MAGIC register it as
# MAGIC `<catalog>.<schema>.rf_risk_serving@prod`. Endpoints A/B/C (nb `04/05/06`) all serve
# MAGIC **this same version** and differ ONLY by config, so latency deltas are attributable to
# MAGIC the logging path alone.
# MAGIC
# MAGIC - **A (baseline):** no `telemetry_config`, no sink. The OTel exporters don't attach
# MAGIC   (no `OTEL_EXPORT_ENABLED`), so instrumentation is recorded in-process but never sent.
# MAGIC - **B (OTel → UC):** endpoint sets `OTEL_EXPORT_ENABLED` + `telemetry_config.table_names`
# MAGIC   (nb `05`) → spans/metrics/logs land in the seconds-fresh `<prefix>_otel_*` UC tables.
# MAGIC - **C (Lakebase sink):** endpoint sets `LOG_SINK=lakebase` → `predict` also writes each
# MAGIC   request to the pooled `serving_logs` table (nb `02`'s schema).
# MAGIC
# MAGIC **Registered with `env_pack="databricks_model_serving"`** so the OTel deps are packed
# MAGIC for serving. Features arrive in the **request** (`entity_id` + 12 `feature_*` cols) — no
# MAGIC online lookup on the hot path. Runs from the IDE (serverless Connect) or a serverless job.

# COMMAND ----------

# MAGIC %md ## Install libs
# MAGIC `mlflow>=3.12` for logging; the **OpenTelemetry SDK + OTLP/HTTP exporter** are imported
# MAGIC by the instrumented pyfunc at load time (so they must be present to `load_model` for the
# MAGIC smoke test); `databricks-sdk>=0.81` + `psycopg` are needed only by the local Variant-C
# MAGIC smoke test (mint token + pooled write). No-op locally where the deps are already installed.

# COMMAND ----------

# MAGIC %pip install -q "mlflow>=3.12" "databricks-sdk>=0.81" "psycopg[binary,pool]>=3.2" \
# MAGIC   "opentelemetry-sdk>=1.30" "opentelemetry-exporter-otlp-proto-http>=1.30"
# MAGIC %restart_python

# COMMAND ----------

# MAGIC %md ## Make `otel_demo` importable
# MAGIC Adds the repo's `src/` to `sys.path` (no-op locally where it's pip-installed).

# COMMAND ----------

import sys
from pathlib import Path


def _repo_root() -> Path:
    for parent in [Path.cwd(), *Path.cwd().parents]:
        if (parent / "pyproject.toml").exists():
            return parent
    return Path.cwd()


_root = _repo_root()
_src = _root / "src"
if _src.exists() and str(_src) not in sys.path:
    sys.path.insert(0, str(_src))

# COMMAND ----------

import json

import mlflow
import pandas as pd
from mlflow.models.signature import infer_signature
from mlflow.tracking import MlflowClient

from otel_demo import create_config_widgets, get_config, get_workspace_client
from otel_demo.features import FEATURE_COLS, KEY_COL, make_dataframe

# Draws UC_CATALOG/UC_SCHEMA/RESOURCE_PREFIX widgets (Databricks only) so config resolves
# widget > env > default; no-op locally. See nb 07 for the full rationale.
create_config_widgets()

cfg = get_config()
w = get_workspace_client()

BASE_MODEL = cfg.model("rf_risk")
SERVE_MODEL = cfg.model("rf_risk_serving")
# Absolute paths so the models-from-code file + package resolve identically from the IDE
# (CWD = repo root) and in-workspace (CWD = notebook dir).
MODEL_FILE = str(_root / "src" / "otel_demo" / "serving_model.py")
CODE_PATH = str(_root / "src" / "otel_demo")

mlflow.set_registry_uri("databricks-uc")
user = w.current_user.me().user_name
mlflow.set_experiment(f"/Users/{user}/otel_serving_demo")

print(f"Base model:  {BASE_MODEL}@prod")
print(f"Serve model: {SERVE_MODEL}")

# COMMAND ----------

# MAGIC %md ## Build signature + input example
# MAGIC Input = `entity_id` + the 12 `feature_*` columns (features-in-request). Output =
# MAGIC a single `prediction` (risk probability). We compute a real sample output from the
# MAGIC base model so the logged signature is honest.

# COMMAND ----------

sample_input = make_dataframe(n_rows=5, seed=7).drop(columns=["label"])[[KEY_COL, *FEATURE_COLS]]

base_sk = mlflow.sklearn.load_model(f"models:/{BASE_MODEL}@prod")
sample_output = pd.DataFrame({"prediction": base_sk.predict_proba(sample_input[FEATURE_COLS])[:, 1]})

signature = infer_signature(sample_input, sample_output)
print(signature)

# COMMAND ----------

# MAGIC %md ## Log the servable pyfunc, then register with `env_pack`
# MAGIC Models-from-code: `python_model` is a **file path** (logged verbatim — no class
# MAGIC pickling), `code_paths` ships the `otel_demo` package so the model's imports resolve
# MAGIC on the endpoint, and `artifacts` pulls the base model in by its `@prod` alias.
# MAGIC `pip_requirements` is pinned explicitly (CLAUDE.md rule) so serving is reproducible
# MAGIC regardless of the local mlflow version — and includes the **OpenTelemetry SDK/exporter**
# MAGIC (Variant B) and psycopg/sdk (Variant C).
# MAGIC
# MAGIC **Log then register in two steps** (not `registered_model_name=` on `log_model`):
# MAGIC `env_pack="databricks_model_serving"` is a kwarg on `mlflow.register_model`, *not*
# MAGIC `log_model`. It packs the serving-runtime deps (incl. OTel) so the endpoint builds a
# MAGIC known-good env — required for the OTel instrumentation to import at serving time.
# MAGIC
# MAGIC **`MLFLOW_LOG_UV_FILES=false`:** logging from inside this uv project would otherwise
# MAGIC ship `uv.lock`/`pyproject.toml` into the model, and MLflow then restores via
# MAGIC `uv sync --frozen` — ignoring `pip_requirements` and trying to editable-build this
# MAGIC repo (which fails, since the repo isn't in the model dir). Disabling it keeps the
# MAGIC pinned `pip_requirements` as the single source of truth.

# COMMAND ----------

import os

os.environ["MLFLOW_LOG_UV_FILES"] = "false"

pip_requirements = [
    f"mlflow=={mlflow.__version__}",
    "scikit-learn==1.6.1",
    "pandas==2.2.3",
    "numpy==2.1.3",
    "databricks-sdk>=0.81",
    "psycopg[binary,pool]>=3.2",
    # Variant B: the pyfunc imports these at module load (serving_model.py). The OTLP *log*
    # exporter (LoggingHandler path, §6.5) ships in the same otlp-proto-http wheel — no extra dep.
    "opentelemetry-sdk>=1.30",
    "opentelemetry-exporter-otlp-proto-http>=1.30",
]

with mlflow.start_run(run_name="rf_risk_serving") as run:
    info = mlflow.pyfunc.log_model(
        name="model",
        python_model=MODEL_FILE,
        artifacts={"base_model": f"models:/{BASE_MODEL}@prod"},
        code_paths=[CODE_PATH],
        signature=signature,
        input_example=sample_input,
        pip_requirements=pip_requirements,
    )
print(f"Logged {info.model_uri}")

# Register separately so we can pass env_pack (packs the serving-runtime deps for a
# reproducible endpoint env — required for the OTel deps to import at serving time).
reg = mlflow.register_model(
    info.model_uri, SERVE_MODEL, env_pack="databricks_model_serving"
)
print(f"Registered {SERVE_MODEL} v{reg.version} (env_pack=databricks_model_serving)")

# COMMAND ----------

# MAGIC %md ## Pre-deploy validation (rebuild env in a subprocess)
# MAGIC `mlflow.models.predict(env_manager="uv")` rebuilds the model's env from
# MAGIC `pip_requirements` and runs `predict` — catching dependency / signature / code_paths
# MAGIC drift **before** any endpoint does. This is the packaging test.

# COMMAND ----------

mlflow.models.predict(
    model_uri=info.model_uri,
    input_data=sample_input,
    env_manager="uv",
)
print("Pre-deploy validation passed (env rebuilt, predict ran).")

# COMMAND ----------

# MAGIC %md ## Promote `@prod`
# MAGIC Stages are deprecated in UC — repoint the movable `@prod` alias at the new version.

# COMMAND ----------

client = MlflowClient(registry_uri="databricks-uc")
client.set_registered_model_alias(SERVE_MODEL, "prod", reg.version)
print(f"{SERVE_MODEL} v{reg.version} → @prod")

# COMMAND ----------

# MAGIC %md ## Smoke test — three modes, one artifact
# MAGIC Reload the model fresh per mode so `load_context` re-reads the env, proving A/B/C
# MAGIC behavior at the artifact level before the endpoints exist. The model is loaded via
# MAGIC `models:/@prod` (not the run URI) so this also confirms the alias resolves.

# COMMAND ----------

import os

SERVE_URI = f"models:/{SERVE_MODEL}@prod"
smoke = {}

# --- Mode A: baseline (no tracing export, no sink) --------------------------
for v in ("LOG_SINK", "OTEL_DEMO_VARIANT", "LAKEBASE_USER"):
    os.environ.pop(v, None)
os.environ["OTEL_DEMO_VARIANT"] = "A-smoke"

model_a = mlflow.pyfunc.load_model(SERVE_URI)
pred_a = model_a.predict(sample_input)
assert list(pred_a.columns) == ["prediction"], pred_a.columns
assert len(pred_a) == len(sample_input)
assert pred_a["prediction"].between(0, 1).all(), "risk probs must be in [0,1]"
smoke["baseline_ok"] = True
print("A (baseline):", pred_a["prediction"].round(3).tolist())

# COMMAND ----------

# --- Mode B: OTel instrumentation → assert predict works with exporters attached ---
# B's real proof (spans/metrics/logs actually landing in the <prefix>_otel_* UC tables) can
# only be verified against the live endpoint, so it lives in nb 05's freshness probe. Here we
# assert the *artifact-level* contract: with the export flag set (as the endpoint sets it), the
# instrumented model loads and predicts correctly. `OTEL_EXPORTER_OTLP_ENDPOINT` points the
# exporter at a black hole so its background threads never actually connect during this local
# smoke — predict must still return valid probabilities regardless (exports are off-path).
os.environ["OTEL_DEMO_VARIANT"] = "B-smoke"
os.environ["OTEL_EXPORT_ENABLED"] = "true"
os.environ.setdefault("OTEL_EXPORTER_OTLP_ENDPOINT", "http://localhost:4318")

model_b = mlflow.pyfunc.load_model(SERVE_URI)
pred_b = model_b.predict(sample_input)
assert list(pred_b.columns) == ["prediction"], pred_b.columns
assert pred_b["prediction"].between(0, 1).all(), "risk probs must be in [0,1]"
smoke["otel_predict_ok"] = True
print("B (OTel): predict OK with exporters attached:", pred_b["prediction"].round(3).tolist())

# Restore baseline env so Mode C starts clean.
os.environ.pop("OTEL_EXPORT_ENABLED", None)
os.environ.pop("OTEL_EXPORTER_OTLP_ENDPOINT", None)

# COMMAND ----------

# MAGIC %md ## Mode B (cont.) — assert the telemetry *shape*, not just that predict runs
# MAGIC The load-based smoke above proves the instrumented artifact predicts. This guard proves the
# MAGIC **§6.5 telemetry contract** the v6 artifact exists to deliver — using the same in-process
# MAGIC harness as nb `03b` (no cloud): every `prediction` log record carries its `predict` span's
# MAGIC `trace_id`/`span_id` (so `_otel_logs` joins `_otel_spans`), the `predict_latency_ms`
# MAGIC histogram records, and a sink failure flips the `lakebase_sink` span to ERROR while
# MAGIC inference still returns. If this fails, do **not** promote — the endpoint would ship
# MAGIC uncorrelated telemetry (the v5 regression). The real UC-table landing is nb 05's probe.

# COMMAND ----------

import otel_demo.serving_model as sm
from opentelemetry.trace import StatusCode

from otel_demo.local_otel import (
    StubBase,
    assert_histogram_recorded,
    assert_logs_correlated,
    install_local_exporters,
)

cap = install_local_exporters(sm)
_probe = sm.ServingModel()
_probe.base = StubBase()  # deterministic shape — no UC base-model reload needed for the guard
_probe.variant = "B-shapecheck"
_probe.pool = None
_probe.predict(None, sample_input)

n_corr = assert_logs_correlated(cap)
assert_histogram_recorded(cap, "predict_latency_ms")
smoke["otel_logs_correlated"] = n_corr
smoke["otel_histogram_ok"] = True
print(f"B (OTel shape): {n_corr} log records correlated to their span; histogram recorded")

# Error path: a sink failure must be ERROR-on-span but swallowed (never a 500).
err_cap = install_local_exporters(sm)


class _BoomPool:
    def connection(self):
        raise RuntimeError("simulated lakebase down")


_probe_c = sm.ServingModel()
_probe_c.base = StubBase()
_probe_c.variant = "C-shapecheck"
_probe_c.pool = _BoomPool()
_out_c = _probe_c.predict(None, sample_input)  # must NOT raise
assert len(_out_c) == len(sample_input)
_sink_span = {s.name: s for s in err_cap.spans.get_finished_spans()}["lakebase_sink"]
assert _sink_span.status.status_code == StatusCode.ERROR, "sink failure should mark span ERROR"
smoke["otel_sink_error_status_ok"] = True
print("B (OTel shape): sink failure → span ERROR, swallowed (inference still returned)")

# COMMAND ----------

# --- Mode C: Lakebase sink → assert a new serving_logs row ------------------
# Conditional but loud: only runs when nb 02's Lakebase env is present (host + endpoint
# path). Locally that comes from `.env`; skipped otherwise with a clear message.
from otel_demo.config import get_lakebase_config

lb = get_lakebase_config()
if lb.host and lb.endpoint_path:
    from otel_demo.lakebase import get_connection_pool

    os.environ["LOG_SINK"] = "lakebase"
    os.environ["OTEL_DEMO_VARIANT"] = "C-smoke"

    model_c = mlflow.pyfunc.load_model(SERVE_URI)
    _ = model_c.predict(sample_input)

    # Verify from an independent pooled connection (don't reach into the model's pool).
    pg_user = os.environ.get("LAKEBASE_USER") or w.current_user.me().user_name
    with get_connection_pool(lb.host, lb.endpoint_path, user=pg_user, dbname=lb.database, w=w) as vpool:
        with vpool.connection() as conn:
            n = conn.execute(
                "SELECT count(*) FROM serving_logs WHERE endpoint = %s", ("C-smoke",)
            ).fetchone()[0]
    assert n >= len(sample_input), f"expected >= {len(sample_input)} sink rows, got {n}"
    smoke["sink_ok"] = True
    smoke["sink_rows"] = n
    print(f"C (sink): {n} rows in serving_logs for endpoint='C-smoke'")
    os.environ.pop("LOG_SINK", None)
else:
    smoke["sink_ok"] = "skipped"
    print("C (sink): SKIPPED — set LAKEBASE_HOST + LAKEBASE_ENDPOINT (from nb 02) to run.")

# COMMAND ----------

# MAGIC %md ## Exit with structured result

# COMMAND ----------

result = {
    "serve_model": SERVE_MODEL,
    "model_version": reg.version,
    "base_model": f"{BASE_MODEL}@prod",
    **smoke,
}
try:
    dbutils.notebook.exit(json.dumps(result))  # type: ignore[name-defined]  # runtime-injected
except NameError:
    print("Local run result:", json.dumps(result, indent=2))
