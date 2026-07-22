# Databricks notebook source
# MAGIC %md
# MAGIC # 01 · Train + register the base model
# MAGIC
# MAGIC Train a scikit-learn **RandomForest binary classifier** (risk probability) on a
# MAGIC deterministic synthetic dataset, register it to Unity Catalog as `<catalog>.<schema>.rf_risk`,
# MAGIC and alias the new version `@prod`. Also writes the raw feature Delta table that
# MAGIC notebook `02` wraps as a Feature Store table.
# MAGIC
# MAGIC This is the **base** model. Notebook `03` wraps it in the servable pyfunc (online
# MAGIC FeatureLookup + tracing + optional Lakebase sink) that all three endpoints serve.
# MAGIC
# MAGIC Runs unmodified from the IDE (serverless Databricks Connect) or in-workspace.

# COMMAND ----------

# MAGIC %md ## Make `otel_demo` importable
# MAGIC Adds the repo's `src/` to `sys.path` (no-op locally where it's pip-installed). Walks
# MAGIC up from the CWD to the dir containing `pyproject.toml`, which the bundle syncs too.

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

from otel_demo import create_config_widgets, get_config, get_spark
from otel_demo.features import FEATURE_COLS, LABEL_COL, make_dataframe

# Draws UC_CATALOG/UC_SCHEMA/RESOURCE_PREFIX widgets (Databricks only) so config resolves
# widget > env > default; no-op locally. See nb 07 for the full rationale.
create_config_widgets()

cfg = get_config()
spark = get_spark()

MODEL_NAME = cfg.model("rf_risk")
RAW_TABLE = cfg.table("entity_features_raw")
print(f"Model:      {MODEL_NAME}")
print(f"Raw table:  {RAW_TABLE}")

# COMMAND ----------

# MAGIC %md ## Ensure the schema exists

# COMMAND ----------

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {cfg.full_schema}")

# COMMAND ----------

# MAGIC %md ## Generate synthetic data
# MAGIC StringType `entity_id` PK, 12 numeric features, noisy binary `label`.
# MAGIC Written to Delta so notebook `02` can wrap it as a Feature Store feature table.

# COMMAND ----------

pdf = make_dataframe(n_rows=20_000, seed=42)
spark.createDataFrame(pdf).write.mode("overwrite").option(
    "overwriteSchema", "true"
).saveAsTable(RAW_TABLE)
print(f"Wrote {len(pdf):,} rows to {RAW_TABLE}")
pdf.head()

# COMMAND ----------

# MAGIC %md ## Train the RandomForest classifier

# COMMAND ----------

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    pdf[FEATURE_COLS], pdf[LABEL_COL], test_size=0.2, random_state=42, stratify=pdf[LABEL_COL]
)

model = RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

val_auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
print(f"Validation AUC: {val_auc:.4f}")

# COMMAND ----------

# MAGIC %md ## Register to Unity Catalog + alias `@prod`
# MAGIC `set_registry_uri("databricks-uc")` is required or the model lands in the deprecated
# MAGIC workspace registry. We log an explicit signature + input example so the servable
# MAGIC pyfunc in `03` and the endpoints get a correct schema.

# COMMAND ----------

import mlflow
from mlflow.models.signature import infer_signature
from mlflow.tracking import MlflowClient

mlflow.set_registry_uri("databricks-uc")
mlflow.set_experiment(
    f"/Users/{spark.sql('SELECT current_user()').collect()[0][0]}/otel_serving_demo"
)

signature = infer_signature(X_test, model.predict_proba(X_test)[:, 1])

with mlflow.start_run(run_name="rf_risk") as run:
    mlflow.log_metric("val_auc", val_auc)
    mlflow.log_params({"n_estimators": 200, "max_depth": 8})
    info = mlflow.sklearn.log_model(
        model,
        name="model",
        signature=signature,
        input_example=X_test.head(5),
        registered_model_name=MODEL_NAME,
    )

client = MlflowClient(registry_uri="databricks-uc")
client.set_registered_model_alias(MODEL_NAME, "prod", info.registered_model_version)
print(f"Registered {MODEL_NAME} v{info.registered_model_version} → @prod")

# COMMAND ----------

# MAGIC %md ## Smoke test — reload `@prod` and predict

# COMMAND ----------

reloaded = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@prod")
preds = reloaded.predict(X_test.head(5))
print("Sample predictions:", preds)
assert len(preds) == 5, "expected 5 predictions"
print("Smoke test passed.")

# COMMAND ----------

# MAGIC %md ## Exit with structured result
# MAGIC Lets a serverless job pull `{model_version, val_auc, rows}` from the run output.

# COMMAND ----------

import json

result = {
    "model": MODEL_NAME,
    "model_version": info.registered_model_version,
    "val_auc": round(val_auc, 4),
    "rows": len(pdf),
}
try:
    dbutils.notebook.exit(json.dumps(result))  # type: ignore[name-defined]  # dbutils is runtime-injected
except NameError:
    print("Local run result:", result)  # running under Databricks Connect from the IDE
