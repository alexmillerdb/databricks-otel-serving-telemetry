# Databricks notebook source
# MAGIC %md
# MAGIC # 00 · Environment check
# MAGIC
# MAGIC Smoke-test that the demo environment resolves the same way from the IDE and inside
# MAGIC a Databricks notebook. Run top-to-bottom; every cell should print, none should raise.
# MAGIC
# MAGIC - **From the IDE:** run against serverless via Databricks Connect (uses `.env`).
# MAGIC - **In a notebook:** the runtime is auto-detected; `.env` is skipped.

# COMMAND ----------

# MAGIC %md ## Make `otel_demo` importable
# MAGIC The `src/` package isn't installed inside the workspace, so add the repo root to
# MAGIC `sys.path`. Locally, `uv pip install -e .` already makes it importable and this is a
# MAGIC no-op. `_repo_root()` walks up from the CWD to the dir containing `pyproject.toml`.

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

from otel_demo import create_config_widgets, get_config, get_spark, get_workspace_client, is_databricks

# Draws UC_CATALOG/UC_SCHEMA/RESOURCE_PREFIX widgets (Databricks only) so config resolves
# widget > env > default; no-op locally. See nb 07 for the full rationale.
create_config_widgets()

cfg = get_config()
print(f"Running on Databricks: {is_databricks()}")
print(f"Catalog.schema:        {cfg.full_schema}")
print(f"Resource prefix:       {cfg.prefix}")
print(f"Profile (IDE only):    {cfg.profile}")
print(f"Example table FQN:     {cfg.table('serving_logs')}")

# COMMAND ----------

# MAGIC %md ## Workspace client — confirm auth resolves

# COMMAND ----------

w = get_workspace_client()
me = w.current_user.me()
print(f"Authenticated as: {me.user_name}")

# COMMAND ----------

# MAGIC %md ## Spark — active session (notebook) or serverless Connect (IDE)

# COMMAND ----------

spark = get_spark()
print(spark.sql("SELECT current_catalog(), current_user()").collect()[0])

# COMMAND ----------

# MAGIC %md
# MAGIC If all three cells printed without error, the environment is wired correctly and
# MAGIC we can start building the demo (see the `README` for the notebook sequence).
