"""Serving-endpoint helpers shared by notebooks 04/04b/05/06/07/08.

The three demo endpoints (A/B/C) serve the **same** artifact (``rf_risk_serving@prod``)
and differ only by config, so the create → wait → query logic lives here once and each
notebook just passes different ``env_vars`` / telemetry settings. Keeping it in the
package (not copied across notebooks) is what stops A/B/C from drifting apart — the same
rule as ``features.py`` and ``lakebase.py``.

**Two independent telemetry mechanisms** (verified 2026-07-17; see
``docs/FINDINGS.md``). Do not conflate them — Variant B uses
BOTH; A/C use neither:

- ``telemetry_config.table_names`` → ``<prefix>_otel_logs/_spans/_metrics``, **seconds-fresh**.
  This is a **create-time, REST-only** shape (a top-level sibling to ``config``) that the typed
  ``TelemetryConfig`` dataclass does *not* model at any SDK version — passing it as the typed
  ``telemetry_config=`` create kwarg is silently ignored. So ``create_endpoint_with_telemetry``
  POSTs the raw body via ``api_client.do``.
- ``ai_gateway.inference_table_config`` (``put_ai_gateway``) → ``<prefix>_payload``, the full
  request/response audit table, **~15–20 min** lag. Works on an already-created endpoint
  (``enable_inference_tables``).

All helpers work from the IDE (CLI profile) and on-cluster (ambient auth) via
``get_workspace_client``. The SDK's ``serving`` module needs ``databricks-sdk>=0.81``
(newer than env v5's 0.67), so notebooks ``%pip`` the bump.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

from .config import get_config
from .session import get_workspace_client

if TYPE_CHECKING:
    from databricks.sdk import WorkspaceClient
    from databricks.sdk.service.serving import PutAiGatewayResponse, ServingEndpointDetailed


def endpoint_name(variant: str, cfg=None) -> str:
    """Endpoint name for a variant, e.g. ``otel_serving_demo_a``.

    One naming source for all three endpoints so nb 04/05/06 (and the telemetry/load-test
    notebooks that query them) can't disagree on the name.
    """
    cfg = cfg or get_config()
    return f"{cfg.prefix}_{variant.lower()}"


def prod_version(model_fqn: str) -> str:
    """Resolve the ``@prod`` version of a UC model.

    All three endpoints pin this exact version (not the moving alias) so they provably
    serve the *same* artifact — the premise that makes A/B/C latency deltas attributable
    to the logging path alone.
    """
    from mlflow.tracking import MlflowClient

    mv = MlflowClient(registry_uri="databricks-uc").get_model_version_by_alias(model_fqn, "prod")
    return mv.version


def _served_model_name(model_fqn: str, version: str) -> str:
    """The served-model name the platform derives from entity + version.

    The traffic route must reference this exact string or it silently routes 0% (a
    documented trap). Shared by the typed and raw-REST create paths so they can't diverge.
    """
    return f"{model_fqn.split('.')[-1]}-{version}"


def ensure_endpoint(
    name: str,
    *,
    model_fqn: str,
    version: str,
    env_vars: dict[str, str] | None = None,
    workload_size: str = "Small",
    workload_type: str = "CPU",
    scale_to_zero: bool = True,
    w: "WorkspaceClient | None" = None,
) -> "ServingEndpointDetailed":
    """Create the endpoint, or update its config if it already exists. Idempotent.

    Handles the served entity + traffic route + env vars. This is the path for A (baseline)
    and C (which needs only ``LOG_SINK`` in ``env_vars``). Variant B, which needs the
    create-time ``telemetry_config`` REST shape, uses ``create_endpoint_with_telemetry``
    instead. Returns once READY / NOT_UPDATING (the ``*_and_wait`` calls block, default 20 min).
    """
    from databricks.sdk.service.serving import (
        EndpointCoreConfigInput,
        Route,
        ServedEntityInput,
        ServingModelWorkloadType,
        TrafficConfig,
    )

    w = w or get_workspace_client()

    served_entity = ServedEntityInput(
        entity_name=model_fqn,
        entity_version=version,
        workload_size=workload_size,  # a plain string ("Small"/"Medium"/"Large")
        # workload_type is an enum (the SDK calls .value on it), not a bare string.
        workload_type=ServingModelWorkloadType(workload_type),
        scale_to_zero_enabled=scale_to_zero,
        environment_vars=env_vars or None,
    )
    traffic_config = TrafficConfig(
        routes=[Route(served_model_name=_served_model_name(model_fqn, version), traffic_percentage=100)]
    )

    if any(e.name == name for e in w.serving_endpoints.list()):
        # Zero-downtime config swap (env_vars / version).
        return w.serving_endpoints.update_config_and_wait(
            name=name, served_entities=[served_entity], traffic_config=traffic_config
        )
    return w.serving_endpoints.create_and_wait(
        name=name,
        config=EndpointCoreConfigInput(
            name=name, served_entities=[served_entity], traffic_config=traffic_config
        ),
    )


def create_endpoint_with_telemetry(
    name: str,
    *,
    model_fqn: str,
    version: str,
    env_vars: dict[str, str] | None = None,
    inference_table: bool = True,
    usage_tracking: bool = True,
    workload_size: str = "Small",
    workload_type: str = "CPU",
    scale_to_zero: bool = True,
    cfg=None,
    w: "WorkspaceClient | None" = None,
) -> "ServingEndpointDetailed":
    """Create Variant B with BOTH telemetry surfaces in a single CREATE — one config version.

    Three blocks go in one raw-REST POST, all top-level siblings:
    - ``config`` — served entity + traffic route (+ ``env_vars``).
    - ``telemetry_config.table_names`` — the seconds-fresh ``_otel_logs/_spans/_metrics`` routing.
      A **create-time, REST-only** shape the typed SDK never models (the typed ``telemetry_config=``
      kwarg is silently ignored), which is why the whole body is hand-built.
    - ``ai_gateway.inference_table_config`` — the ~15–20 min ``_payload`` audit table (+ usage
      tracking). This *can* be set post-create via ``put_ai_gateway`` (see ``enable_inference_tables``),
      but folding it into the create means **one config version / one deployment** instead of
      create-then-gateway's two — the pattern a customer would actually use. ``inference_table=False``
      skips it (e.g. to reproduce the two-step deploy for the timeline contrast).

    Both telemetry shapes are create-time-or-idempotent-only in different ways, so callers with an
    existing B must delete + recreate (nb 05). ``do`` has no ``*_and_wait``, so we poll
    ``serving_endpoints.get`` until READY / NOT_UPDATING. The three ``_otel_*`` FQNs are named
    explicitly to match the demo's convention and what the nb 05 freshness probe queries.
    """
    cfg = cfg or get_config()
    w = w or get_workspace_client()

    served_entity: dict[str, Any] = {
        "name": _served_model_name(model_fqn, version),
        "entity_name": model_fqn,
        "entity_version": version,
        "workload_size": workload_size,
        "workload_type": workload_type,
        "scale_to_zero_enabled": scale_to_zero,
    }
    if env_vars:
        served_entity["environment_vars"] = env_vars

    body: dict[str, Any] = {
        "name": name,
        "config": {
            "served_entities": [served_entity],
            "traffic_config": {
                "routes": [
                    {"served_model_name": served_entity["name"], "traffic_percentage": 100}
                ]
            },
        },
        # Top-level sibling to `config` — the seconds-fresh telemetry routing. You name the
        # three target tables; they're created lazily on first write (managed Delta only).
        "telemetry_config": {
            "table_names": {
                "logs_table": cfg.table(f"{name}_otel_logs"),
                "metrics_table": cfg.table(f"{name}_otel_metrics"),
                "traces_table": cfg.table(f"{name}_otel_spans"),
            }
        },
    }
    if inference_table:
        # Also a top-level sibling — the ~15-20 min _payload audit table, in the SAME create so
        # there's one config version, not a second deploy. Field names match the typed
        # AiGatewayInferenceTableConfig.as_dict() shape.
        body["ai_gateway"] = {
            "inference_table_config": {
                "enabled": True,
                "catalog_name": cfg.catalog,
                "schema_name": cfg.schema,
                "table_name_prefix": name,
            },
            "usage_tracking_config": {"enabled": usage_tracking},
        }

    w.api_client.do("POST", "/api/2.0/serving-endpoints", body=body)

    # api_client.do has no *_and_wait; poll until the endpoint finishes provisioning.
    # Compare enum .value exactly — `"READY" in str(st.ready)` is a trap: str(NOT_READY) is
    # "EndpointStateReady.NOT_READY" and .value is "NOT_READY", both of which *contain* "READY",
    # so a substring check passes even when the endpoint is not ready.
    deadline = time.monotonic() + 20 * 60
    while time.monotonic() < deadline:
        ep = w.serving_endpoints.get(name)
        st = ep.state
        ready = bool(st and st.ready and st.ready.value == "READY")
        settled = bool(st and st.config_update and st.config_update.value == "NOT_UPDATING")
        if ready and settled:
            return ep
        time.sleep(15)
    raise TimeoutError(f"endpoint {name} not READY/NOT_UPDATING within 20 min")


def enable_inference_tables(
    name: str,
    *,
    usage_tracking: bool = True,
    cfg=None,
    w: "WorkspaceClient | None" = None,
) -> "PutAiGatewayResponse":
    """Enable the AI Gateway ``_payload`` inference table on an **already-created** endpoint.

    Maps to ``put_ai_gateway(inference_table_config=...)`` — the ~15–20 min full request/response
    audit table (``<endpoint>_payload``), distinct from the seconds-fresh ``_otel_*`` tables.

    **nb 05 no longer uses this** — it folds the same ``ai_gateway`` block into the single
    ``create_endpoint_with_telemetry`` call so B comes up with one config version / one deploy. This
    helper is kept for the post-create path: toggling ``_payload`` on an endpoint you don't want to
    recreate (``put_ai_gateway`` applies in ~20–40s), and as the mirror of ``revert_baseline``.
    Sampling is 100% (the AI Gateway config exposes no sampling knob in SDK 0.120; demo default anyway).
    """
    from databricks.sdk.service.serving import (
        AiGatewayInferenceTableConfig,
        AiGatewayUsageTrackingConfig,
    )

    cfg = cfg or get_config()
    w = w or get_workspace_client()
    return w.serving_endpoints.put_ai_gateway(
        name=name,
        inference_table_config=AiGatewayInferenceTableConfig(
            enabled=True,
            catalog_name=cfg.catalog,
            schema_name=cfg.schema,
            table_name_prefix=name,
        ),
        usage_tracking_config=AiGatewayUsageTrackingConfig(enabled=usage_tracking),
    )


def revert_baseline(name: str, *, w: "WorkspaceClient | None" = None) -> "PutAiGatewayResponse":
    """Disable the ``ai_gateway`` block (usage tracking + inference tables) on an endpoint.

    Used to restore Variant A to a pure no-logging control after the UI toggle was set on it.
    ``put_ai_gateway`` DOES work on an existing endpoint (~20–40s), unlike ``telemetry_config``
    — so this clears the ``ai_gateway`` half. The top-level ``telemetry_config`` half can't be
    cleared via any update call (create-only), so the caller must delete+recreate the endpoint
    if ``telemetry_config`` is also set (nb 04b decides which is needed from the live state).
    """
    from databricks.sdk.service.serving import (
        AiGatewayInferenceTableConfig,
        AiGatewayUsageTrackingConfig,
    )

    w = w or get_workspace_client()
    return w.serving_endpoints.put_ai_gateway(
        name=name,
        usage_tracking_config=AiGatewayUsageTrackingConfig(enabled=False),
        inference_table_config=AiGatewayInferenceTableConfig(enabled=False),
    )


def query(
    name: str, records: list[dict[str, Any]], *, w: "WorkspaceClient | None" = None
) -> list:
    """Query an endpoint with dataframe records; return the ``predictions`` list.

    The pyfunc returns a ``{"prediction": ...}`` DataFrame, so responses come back under
    ``predictions``. Reused by the nb 04 smoke test and the nb 07/08 warm-up + load driver.
    """
    w = w or get_workspace_client()
    resp = w.serving_endpoints.query(name=name, dataframe_records=records)
    return resp.predictions


# --- Near-real-time health surface: the /metrics OpenMetrics API -----------
# No dependency on UC table ingestion (~1-min sampling), so it's how nb 07/08 show health
# "move" during the load ramp without waiting on Delta — the explicit no-Datadog proof.


def fetch_metrics_text(name: str, *, w: "WorkspaceClient | None" = None) -> str:
    """Return the raw OpenMetrics text from ``GET /serving-endpoints/<name>/metrics``.

    The SDK's ``export_metrics`` returns an object whose payload attr varies by version
    (``contents`` / ``body`` / a readable stream), so we stringify defensively — the exact
    idiom nb 05 proved live, lifted here so nb 07/08 reuse it instead of re-deriving it.
    """
    w = w or get_workspace_client()
    metrics = w.serving_endpoints.export_metrics(name=name)
    body = getattr(metrics, "contents", None) or getattr(metrics, "body", None) or metrics
    return body.read().decode() if hasattr(body, "read") else str(body)


def _parse_sample(line: str) -> tuple[str, str, float] | None:
    """Parse one OpenMetrics sample line → ``(metric_name, labels, value)`` or None.

    Line shape is ``name{labels} value [timestamp]`` (labels optional). Returns the raw label
    string (unparsed) so callers can pull out specific labels like ``le=`` themselves.
    """
    line = line.strip()
    if not line or line.startswith("#"):
        return None
    if "{" in line:
        metric_name, _, rest = line.partition("{")
        labels, _, tail = rest.partition("}")
        fields = tail.split()
    else:
        fields = line.split()
        metric_name, labels, fields = fields[0], "", fields[1:]
    if not fields:
        return None
    try:
        return metric_name, labels, float(fields[0])
    except ValueError:
        return None


def parse_metrics(text: str) -> dict[str, float]:
    """Parse OpenMetrics text into a flat ``{signal: value}`` dict (the design notes signals).

    Handles the two shapes the serving ``/metrics`` API actually emits (verified live):
    plain **gauges** (``cpu_usage_percentage``, ``mem_usage_percentage``, ``request_count_total``,
    ``request_4xx/5xx_count_total``, ``provisioned_concurrent_requests_total``) are copied through;
    ``request_latency_ms`` is a **Prometheus histogram** (``_bucket{le=…}`` + ``_count`` + ``_sum``).

    We emit ``request_latency_ms_avg`` (``sum/count``) and ``request_latency_ms_count`` only — we do
    **NOT** derive P50/P99 from this histogram. Its smallest bucket is 0–2000 ms (verified live), so
    for this sub-second workload every request lands in the first bucket and any interpolation would
    invent a ~1000 ms+ "P50" (and a single cold-start sample in a 1-min window skews even the avg to
    tens of seconds). Real latency percentiles come from **client-side timing** (``load_fan_out``,
    nb 08) and the **span ``predict_ms`` / ``predict_latency_ms`` histogram** (nb 07) — both of which
    resolve at ms granularity. This function is for the CPU/mem/concurrency/error-count health
    signals; treat ``request_latency_ms_avg`` as a coarse, cold-start-sensitive gauge, not a P50.

    **Returns only what's present:** an idle / scaled-to-zero endpoint emits just the
    ``request_*_count_total`` gauges; CPU/mem/latency/concurrency appear only once replicas are warm
    and serving. Callers treat missing keys as "not sampled yet" and should check warmth
    (``provisioned_concurrent_requests_total > 0``) before trusting the values (nb 08 does this).
    """
    out: dict[str, float] = {}
    lat_count = lat_sum = None
    for line in text.splitlines():
        parsed = _parse_sample(line)
        if parsed is None:
            continue
        name, _labels, value = parsed
        if name == "request_latency_ms_count":
            lat_count = value
        elif name == "request_latency_ms_sum":
            lat_sum = value
        elif name == "request_latency_ms_bucket":
            continue  # coarse buckets (0-2000ms first bin) — not usable for sub-second percentiles
        else:
            out[name] = value  # plain gauge (last sample wins)

    if lat_count and lat_count > 0:
        # avg is honest arithmetic (sum/count) but coarse + cold-start-sensitive; NOT a percentile.
        out["request_latency_ms_avg"] = round((lat_sum or 0.0) / lat_count, 2)
        out["request_latency_ms_count"] = lat_count
    return out


def metrics_are_warm(health: dict[str, float]) -> bool:
    """True when a parsed ``/metrics`` snapshot reflects a warm, serving endpoint.

    Scale-to-zero (ON in this demo) recycles replicas between load steps; a snapshot taken while
    cold reads 0 provisioned concurrency and stale/absent CPU-mem, so its numbers aren't
    representative. nb 08 gates recording on this so cold snapshots are marked skipped, not quoted.
    """
    return health.get("provisioned_concurrent_requests_total", 0) > 0


def warm_endpoint(
    name: str,
    records: list[dict[str, Any]],
    *,
    attempts: int = 8,
    sleep_s: float = 10.0,
    w: "WorkspaceClient | None" = None,
) -> list:
    """Fire ``records`` until the endpoint answers, retrying transient cold-replica errors.

    With scale-to-zero ON (this demo's cost trade-off, the design notes deviation), the first call after
    idle hits a cold replica that returns 404/503. nb 04 and nb 05 each inlined this retry loop;
    nb 07/08 MUST warm + exclude cold-start latency before measuring, so it lives here once.
    Returns the predictions from the first successful call; raises if it never answers.
    """
    w = w or get_workspace_client()
    last_err: Exception | None = None
    for attempt in range(attempts):
        try:
            return query(name, records, w=w)
        except Exception as exc:  # noqa: BLE001 — cold replica returns 404/503 transiently
            last_err = exc
            time.sleep(sleep_s)
    raise RuntimeError(f"endpoint {name} never answered after {attempts} attempts: {last_err}")


def load_fan_out(
    name: str,
    records: list[dict[str, Any]],
    *,
    target_qps: float,
    duration_s: float,
    workers: int = 16,
    variant: str | None = None,
    w: "WorkspaceClient | None" = None,
) -> list[dict[str, Any]]:
    """Drive ``name`` at ~``target_qps`` for ``duration_s`` via a thread pool; return per-call samples.

    Each sample is ``{"t_submit", "latency_ms", "status", "variant"}`` where ``status`` is
    ``"ok"`` or an error label (``"4xx"``/``"5xx"``/exception class) classified from the response.
    Reuses ``query`` (SDK auth), so it runs identically from the IDE and a serverless job — no new
    infra vs. Locust. Requests are I/O-bound (network), so a thread pool reaches the ~200 QPS
    ceiling (well under the 2500-QPS OTel degradation limit) without multi-process load
    generation. Pacing is best-effort: one request is submitted every ``1/target_qps`` seconds up to
    the deadline; if the pool is saturated the effective QPS plateaus (report actual, not target).
    """
    from concurrent.futures import ThreadPoolExecutor

    w = w or get_workspace_client()
    interval = 1.0 / target_qps if target_qps > 0 else 0.0
    samples: list[dict[str, Any]] = []

    def _one() -> dict[str, Any]:
        t_submit = time.monotonic()
        t0 = time.perf_counter()
        try:
            query(name, records, w=w)
            status = "ok"
        except Exception as exc:  # noqa: BLE001 — classify, don't crash the ramp
            code = getattr(exc, "status_code", None) or getattr(
                getattr(exc, "response", None), "status_code", None
            )
            if code and 400 <= int(code) < 500:
                status = "4xx"
            elif code and 500 <= int(code) < 600:
                status = "5xx"
            else:
                status = type(exc).__name__
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {"t_submit": t_submit, "latency_ms": latency_ms, "status": status, "variant": variant}

    deadline = time.monotonic() + duration_s
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = []
        while time.monotonic() < deadline:
            futures.append(pool.submit(_one))
            if interval:
                time.sleep(interval)
        for f in futures:
            samples.append(f.result())
    return samples
