# CLAUDE.md

Project guidance for Claude Code. See `README.md` for the overview and `docs/FINDINGS.md`
for the technical findings.

## What this is

A demo proving Databricks' real-time serving-telemetry story for traditional ML
(scikit-learn RandomForest / pyfunc). Serving endpoints serve the **same model** so latency
deltas are attributable to the logging path only:

- **A — baseline:** no logging (control latency).
- **B — OTel → UC:** OpenTelemetry SDK spans/metrics/logs, persisted to UC in seconds via the
  endpoint's `telemetry_config`. The default demo is **A vs B**.
- **C — Lakebase sink (optional):** pooled Postgres write, replicated to UC via Lakehouse Sync.
  Code exists but the endpoint is not part of the default demo.

See `README.md` for architecture and the notebook sequence, `docs/FINDINGS.md` for gotchas.

## Environment

- **Python 3.12.3**, managed with **uv**. Versions in `pyproject.toml` mirror Databricks
  **Serverless environment version 5** so IDE ≈ serverless ≈ serving runtime
  (`databricks-connect==18.0.7`, `scikit-learn==1.6.1`, `pandas==2.2.3`, `numpy==2.1.3`,
  `pyarrow==21.0.0`, `databricks-sdk>=0.67`). **mlflow is pinned to latest (`>=3.12`)** by
  decision — always set explicit `pip_requirements` when logging models so serving stays
  reproducible regardless of the local mlflow version.
- If you bump a pinned lib, re-check it against env v5's release notes first:
  https://docs.databricks.com/aws/en/release-notes/serverless/environment-version/five

### Setup

```bash
uv sync --group dev            # base + dev tools; add --group lakebase --group loadtest as needed
cp .env.example .env           # then edit
```

### Runs in two places, unmodified

Code must run **from the IDE against Databricks compute** and **inside Databricks
notebooks** with no edits. Achieve this only through the helpers in `otel_demo`:

- `is_databricks()` — detects the runtime via `DATABRICKS_RUNTIME_VERSION`.
- `get_config()` — loads `.env` **only** when local (python-dotenv); on Databricks reads
  env vars / defaults. Never call `load_dotenv` elsewhere.
- `get_spark()` — active session in a notebook; serverless Databricks Connect locally.
- `get_workspace_client()` — ambient auth on-cluster; CLI profile locally.

Never hardcode a host, catalog, schema, or token. Route everything through `get_config()`.

## Conventions

- **Notebooks are `.py` files** in `notebooks/`, using the Databricks source format:
  first line `# Databricks notebook source`, cells split by `# COMMAND ----------`,
  magics as `# MAGIC %md`. They render as notebooks in the workspace and run in the IDE.
  Number them by build order (`00_env_check.py`, `01_...`).
- Shared logic lives in `src/otel_demo/`; notebooks orchestrate and call into it.
- Auth is via a `~/.databrickscfg` CLI profile (set `DATABRICKS_CONFIG_PROFILE` in `.env`) or
  ambient auth on-cluster. UC target and prefix come from `.env` (`UC_CATALOG` / `UC_SCHEMA` /
  `RESOURCE_PREFIX`); defaults are `main.otel_serving_demo`. Never hardcode a host/catalog/token.
- Keep code clean and minimal — no speculative abstraction. Match existing style.

## Databricks CLI skills

Databricks skills are installed for this project (`.claude/skills/`, via
`databricks aitools install`). Prefer them for Databricks work — relevant here:
`databricks-model-serving`, `databricks-ml-training`, `databricks-lakebase`,
`databricks-unity-catalog`, `databricks-mlflow-evaluation`, `databricks-python-sdk`,
`databricks-core`. Refresh with `databricks aitools update`.

## Product-claim discipline

Freshness/latency/limit numbers and GA-status claims should trace to live Databricks docs.
Before any external artifact, re-verify against the current documentation — see the citation
list in `docs/FINDINGS.md`.
