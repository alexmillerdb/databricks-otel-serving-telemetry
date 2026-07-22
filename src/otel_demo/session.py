"""Spark session and workspace client factories that work in both environments.

- In a Databricks notebook, ``spark`` already exists — we return the active session.
- From the IDE, we build a serverless Databricks Connect session using the configured
  CLI profile (env v5 parity: databricks-connect 18.0.7 → serverless).
"""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING

from .config import get_config, is_databricks

if TYPE_CHECKING:
    from databricks.sdk import WorkspaceClient
    from pyspark.sql import SparkSession


@lru_cache(maxsize=1)
def get_spark() -> "SparkSession":
    """Return the active Spark session (notebook) or a serverless Connect session (IDE)."""
    if is_databricks():
        from pyspark.sql import SparkSession

        return SparkSession.builder.getOrCreate()

    # Local: serverless Databricks Connect. `serverless()` needs no cluster id.
    from databricks.connect import DatabricksSession

    cfg = get_config()
    builder = DatabricksSession.builder.serverless(True)
    if cfg.profile:
        builder = builder.profile(cfg.profile)
    return builder.getOrCreate()


@lru_cache(maxsize=1)
def get_workspace_client() -> "WorkspaceClient":
    """Return a WorkspaceClient. Uses ambient auth on-cluster, the CLI profile locally."""
    from databricks.sdk import WorkspaceClient

    if is_databricks():
        return WorkspaceClient()
    cfg = get_config()
    return WorkspaceClient(profile=cfg.profile) if cfg.profile else WorkspaceClient()
