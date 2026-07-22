"""Environment-aware configuration.

One rule: the same code runs from the IDE (against Databricks compute) and inside a
Databricks notebook, with zero edits.

- Locally, settings come from a ``.env`` file (loaded via python-dotenv) or the shell.
- On Databricks, notebooks already run inside the workspace, so ``.env`` is neither
  present nor needed — we detect that and skip loading it. Catalog/schema/prefix resolve
  **notebook widget > env var > documented default**, so a notebook can retarget them with
  a widget (call :func:`create_config_widgets` once) — no code edits, no import-order traps.
"""

from __future__ import annotations

import os
from dataclasses import dataclass


def is_databricks() -> bool:
    """True when running inside a Databricks runtime (notebook, job, or serving)."""
    return "DATABRICKS_RUNTIME_VERSION" in os.environ


def _load_dotenv() -> None:
    """Load ``.env`` when running locally. No-op on Databricks."""
    if is_databricks():
        return
    from dotenv import load_dotenv

    # override=False → real env vars win over .env, matching 12-factor expectations.
    load_dotenv(override=False)


# The overridable settings and their documented demo defaults. Resolution order (_resolve):
# notebook widget (Databricks only) > env var > default. Widgets are what let a notebook
# point at a different catalog/schema/prefix without editing code — and they survive
# `%restart_python` (unlike an os.environ set in an earlier cell).
_SETTINGS: dict[str, str] = {
    "UC_CATALOG": "main",
    "UC_SCHEMA": "otel_serving_demo",
    "RESOURCE_PREFIX": "otel_serving_demo",
}


def _dbutils():
    """Return the runtime ``dbutils`` on Databricks, else ``None`` (widget reads then no-op)."""
    try:
        from databricks.sdk.runtime import dbutils

        return dbutils
    except Exception:  # noqa: BLE001 — not on a Databricks runtime / dbutils unavailable
        return None


def _resolve(key: str) -> str:
    """Resolve one setting: notebook widget (Databricks) > env var > documented default."""
    if is_databricks():
        dbu = _dbutils()
        if dbu is not None:
            try:
                val = dbu.widgets.get(key)
                if val:  # an empty widget means "not set" → fall through to env/default
                    return val
            except Exception:  # noqa: BLE001 — widget not created yet; fall through
                pass
    return os.environ.get(key, _SETTINGS[key])


def create_config_widgets() -> None:
    """Expose catalog / schema / prefix as notebook widgets (no-op off Databricks).

    Call once near the top of a notebook, before :func:`get_config`. Each widget defaults to
    its **already-resolved** value (``_resolve``: existing widget > env > demo default), so a
    non-empty widget wins and you can retarget the whole notebook at another catalog by typing
    in the widget and re-running — no code edits, no import-ordering traps.

    Defaulting to ``_resolve(key)`` (not the bare demo default) is load-bearing when the notebook
    runs as a **job**: DABs pushes the job-level ``parameters`` (bound to the bundle
    ``catalog``/``schema``/``prefix`` vars) down as widgets, so the widget already holds the job
    value before this runs. Re-declaring it with ``_resolve(key)`` re-affirms that value instead
    of resetting it to ``main`` — correct regardless of how the runtime treats a widget re-declare.
    Idempotent; safe to re-run.
    """
    if not is_databricks():
        return
    dbu = _dbutils()
    if dbu is None:
        return
    for key in _SETTINGS:
        dbu.widgets.text(key, _resolve(key), key)


@dataclass(frozen=True)
class Config:
    """Resolved settings shared across the demo."""

    catalog: str
    schema: str
    prefix: str
    profile: str | None  # Databricks CLI profile; None on-cluster (uses ambient auth).
    host: str | None

    @property
    def full_schema(self) -> str:
        return f"{self.catalog}.{self.schema}"

    def table(self, name: str) -> str:
        """Fully-qualified table name, e.g. cfg.table('serving_logs')."""
        return f"{self.catalog}.{self.schema}.{name}"

    def model(self, name: str) -> str:
        """Fully-qualified UC model name, e.g. cfg.model('rf_risk')."""
        return f"{self.catalog}.{self.schema}.{name}"


def get_config() -> Config:
    """Build the demo config, resolving each setting widget > env > default (see ``_resolve``).

    Deliberately **not** cached: re-reading is cheap, and caching froze the first call's result
    for the whole Python session — so an ``os.environ`` set or a widget change in a later cell
    was silently ignored. Now every call reflects the current widgets/env.
    """
    _load_dotenv()
    return Config(
        # Resolves widget > env > default. Set a widget (create_config_widgets) or UC_CATALOG
        # in .env to override; the default is a generic catalog present in most workspaces.
        catalog=_resolve("UC_CATALOG"),
        schema=_resolve("UC_SCHEMA"),
        prefix=_resolve("RESOURCE_PREFIX"),
        # DATABRICKS_CONFIG_PROFILE is the SDK's own env var — reuse it, don't invent one.
        profile=None if is_databricks() else os.environ.get("DATABRICKS_CONFIG_PROFILE"),
        host=None if is_databricks() else os.environ.get("DATABRICKS_HOST"),
    )


@dataclass(frozen=True)
class LakebaseConfig:
    """Lakebase settings for the two Lakebase surfaces:

    - ``online_store`` — the Feature Engineering-managed online store (feature reads,
      shared by all three endpoints).
    - the self-managed Autoscaling Postgres project below — Variant C's ``serving_logs``
      sink. ``endpoint_path`` is empty until notebook 02 provisions the project and
      records the resolved endpoint id back into the environment.
    """

    online_store: str  # DNS-safe (hyphens, no underscores)
    project_id: str
    branch: str
    loadtest_branch: str
    endpoint_path: str  # projects/<p>/branches/<b>/endpoints/<e>; empty until provisioned
    host: str
    database: str

    @property
    def project_path(self) -> str:
        return f"projects/{self.project_id}"

    def branch_path(self, branch: str | None = None) -> str:
        return f"{self.project_path}/branches/{branch or self.branch}"


def get_lakebase_config() -> LakebaseConfig:
    """Resolve Lakebase settings. Names default to the resource prefix so the two
    surfaces stay consistent with the rest of the demo. Uncached and prefix-aware for the
    same reason as ``get_config`` — the ``RESOURCE_PREFIX`` widget/env override applies here too."""
    _load_dotenv()
    dns_prefix = _resolve("RESOURCE_PREFIX").replace("_", "-")
    return LakebaseConfig(
        online_store=os.environ.get("FE_ONLINE_STORE", f"{dns_prefix}-online"),
        project_id=os.environ.get("LAKEBASE_PROJECT_ID", dns_prefix),
        branch=os.environ.get("LAKEBASE_BRANCH", "production"),
        loadtest_branch=os.environ.get("LAKEBASE_LOADTEST_BRANCH", "loadtest"),
        endpoint_path=os.environ.get("LAKEBASE_ENDPOINT", ""),
        host=os.environ.get("LAKEBASE_HOST", ""),
        database=os.environ.get("LAKEBASE_DATABASE", "databricks_postgres"),
    )
