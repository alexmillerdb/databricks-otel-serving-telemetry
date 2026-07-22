"""Lakebase (Autoscaling Postgres) helpers for the demo.

Two Lakebase surfaces:
- The Feature Engineering **online store** — provisioned via ``ensure_online_store``
  (FE manages the underlying Lakebase). Feeds FeatureLookup for all three endpoints.
- A **self-managed Autoscaling project** — provisioned via ``ensure_project`` — that
  hosts Variant C's ``serving_logs`` sink. We own its branches, roles, and indexes.

All ``ensure_*`` helpers are idempotent (safe to re-run). They use the SDK's
``w.postgres`` module (Autoscaling), which needs ``databricks-sdk>=0.81`` — newer than
serverless env v5's bundled 0.67, so notebooks ``%pip install`` the bump.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from .session import get_workspace_client

if TYPE_CHECKING:
    from databricks.sdk import WorkspaceClient
    from psycopg_pool import ConnectionPool

# Scale-to-zero OFF for the demo — cold starts would pollute latency numbers.
_MIN_CU = 1.0
_MAX_CU = 4.0
# Recycle connections comfortably under the 1h OAuth token TTL. An established
# connection stays valid past token expiry (Postgres only checks the token at auth
# time), so this is hygiene, not a hard requirement — but it keeps fresh tokens flowing.
_MAX_CONN_LIFETIME_S = 1800.0


# --- Feature Engineering online store ---------------------------------------


def ensure_online_store(fe, name: str, capacity: str = "CU_1"):
    """Return the FE online store, creating it if absent.

    ``get_online_store`` returns ``None`` (does not raise) when the store is missing,
    so we branch on None rather than try/except (a common trap — see the FE gotchas).
    """
    store = fe.get_online_store(name=name)
    if store is None:
        fe.create_online_store(name=name, capacity=capacity)
        store = _wait_for_online_store(fe, name)
    return store


def _wait_for_online_store(fe, name: str, timeout_s: int = 900):
    """Poll until the newly-created online store reaches AVAILABLE."""
    import time

    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        store = fe.get_online_store(name=name)
        # DatabricksOnlineStore.State: STARTING → AVAILABLE (also STOPPED/UPDATING/...).
        if store is not None and "AVAILABLE" in str(getattr(store, "state", "")).upper():
            return store
        time.sleep(15)
    raise TimeoutError(f"online store {name} not ready after {timeout_s}s")


# --- Self-managed Autoscaling project ---------------------------------------


def ensure_project(project_id: str, *, w: "WorkspaceClient" | None = None):
    """Return the Lakebase project, creating it if absent. Idempotent.

    The initial endpoint is created with scale-to-zero disabled (``no_suspension``) so
    baseline latency isn't polluted by cold starts.
    """
    from databricks.sdk.service import postgres as pg

    w = w or get_workspace_client()
    existing = next((p for p in w.postgres.list_projects() if p.project_id == project_id), None)
    if existing is not None:
        return existing

    op = w.postgres.create_project(
        project_id=project_id,
        project=pg.Project(
            spec=pg.ProjectSpec(display_name=project_id),
            initial_endpoint_spec=pg.InitialEndpointSpec(
                autoscaling_limit_min_cu=_MIN_CU,
                autoscaling_limit_max_cu=_MAX_CU,
                no_suspension=True,
            ),
        ),
    )
    op.wait()
    return w.postgres.get_project(name=f"projects/{project_id}")


def ensure_branch(project_id: str, branch_id: str, *, source: str, ttl_seconds: int,
                  w: "WorkspaceClient" | None = None):
    """Return a copy-on-write branch, creating it if absent. Idempotent.

    ``source`` is the source branch id (e.g. ``production``). ``ttl_seconds`` bounds the
    branch lifetime (max 30 days); the loadtest branch is disposable.
    """
    from databricks.sdk.errors import NotFound
    from databricks.sdk.service import postgres as pg

    w = w or get_workspace_client()
    branch_path = f"projects/{project_id}/branches/{branch_id}"
    try:
        return w.postgres.get_branch(name=branch_path)
    except NotFound:
        pass

    # ttl is a protobuf Duration (the SDK calls .ToJsonString() on it), not a string.
    ttl = pg.Duration()
    ttl.FromSeconds(ttl_seconds)
    op = w.postgres.create_branch(
        parent=f"projects/{project_id}",
        branch_id=branch_id,
        branch=pg.Branch(
            spec=pg.BranchSpec(
                source_branch=f"projects/{project_id}/branches/{source}",
                ttl=ttl,
            )
        ),
    )
    op.wait()
    return w.postgres.get_branch(name=branch_path)


@dataclass(frozen=True)
class EndpointInfo:
    """A branch's read-write endpoint.

    ``host`` is the direct endpoint — **use this** with a client-side (driver) pool.
    ``pooled_host`` is Lakebase's server-side pooler (the ``-pooler`` host); it rejects
    the short-lived OAuth tokens we use (SASL auth fails — transaction-mode poolers
    don't support rotating SCRAM credentials), so it's surfaced for completeness only.
    The demo pools on the driver against ``host`` (the design notes's "pool on the driver").
    """

    path: str
    host: str
    pooled_host: str


def read_write_endpoint(
    project_id: str, branch_id: str, *, w: "WorkspaceClient" | None = None
) -> EndpointInfo:
    """Return the read-write endpoint (path, direct host, pooled host) of a branch."""
    from databricks.sdk.service import postgres as pg

    w = w or get_workspace_client()
    branch_path = f"projects/{project_id}/branches/{branch_id}"
    for ep in w.postgres.list_endpoints(parent=branch_path):
        if ep.status and ep.status.endpoint_type == pg.EndpointType.ENDPOINT_TYPE_READ_WRITE:
            hosts = ep.status.hosts
            return EndpointInfo(
                path=ep.name,
                host=hosts.host,
                pooled_host=hosts.read_write_pooled_host or hosts.host,
            )
    raise LookupError(f"no read-write endpoint on {branch_path}")


# --- Pooled connections (the design notes, §8: pool on the driver) -------------------


def generate_token(endpoint_path: str, *, w: "WorkspaceClient" | None = None) -> str:
    """Mint a short-lived (1h) Postgres OAuth token for an endpoint. Never persisted."""
    w = w or get_workspace_client()
    return w.postgres.generate_database_credential(endpoint=endpoint_path).token


def get_connection_pool(
    host: str,
    endpoint_path: str,
    *,
    user: str,
    dbname: str = "databricks_postgres",
    min_size: int = 1,
    max_size: int = 8,
    w: "WorkspaceClient" | None = None,
) -> "ConnectionPool":
    """Build a token-refreshing pooled psycopg connection to Lakebase.

    Pooling on the driver is the #1 Lakebase caveat: cold TLS/auth setup
    dwarfs the insert cost, so a warm pool is what makes the write path fast.

    Lakebase OAuth tokens live 1h, so a token minted once at build time would fail auth
    on any connection opened later (e.g. a >1h load test). We solve that at the source:
    a fresh token is minted **per physical connection** via ``connection_class`` — an
    already-open connection stays valid regardless of token expiry. Combined with
    ``check`` (pre-ping, catches stale conns after scale-to-zero wake-ups) and
    ``max_lifetime`` (recycle so fresh tokens keep flowing), the pool self-heals with
    no background refresh thread to manage.

    Pass the **direct** ``host`` (``EndpointInfo.host``): Lakebase's server-side pooler
    rejects our rotating OAuth tokens (SASL), so driver-side pooling against the direct
    host is the correct pattern.
    """
    import psycopg
    from psycopg_pool import ConnectionPool

    ws = w or get_workspace_client()

    class _TokenRefreshingConnection(psycopg.Connection):
        @classmethod
        def connect(cls, conninfo: str = "", **kwargs):
            kwargs["password"] = generate_token(endpoint_path, w=ws)
            return super().connect(conninfo, **kwargs)

    conninfo = f"host={host} dbname={dbname} user={user} sslmode=require"
    pool = ConnectionPool(
        conninfo=conninfo,
        connection_class=_TokenRefreshingConnection,
        min_size=min_size,
        max_size=max_size,
        max_lifetime=_MAX_CONN_LIFETIME_S,
        check=ConnectionPool.check_connection,  # pre-ping stale conns (scale-to-zero)
        open=True,
    )
    return pool
