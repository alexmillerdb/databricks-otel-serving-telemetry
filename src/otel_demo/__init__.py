"""Real-time serving telemetry demo — shared helpers.

Import surface kept intentionally small:
    from otel_demo import get_config, get_spark, get_workspace_client, is_databricks
"""

from .config import (
    Config,
    LakebaseConfig,
    create_config_widgets,
    get_config,
    get_lakebase_config,
    is_databricks,
)
from .session import get_spark, get_workspace_client

__all__ = [
    "Config",
    "LakebaseConfig",
    "create_config_widgets",
    "get_config",
    "get_lakebase_config",
    "is_databricks",
    "get_spark",
    "get_workspace_client",
]
