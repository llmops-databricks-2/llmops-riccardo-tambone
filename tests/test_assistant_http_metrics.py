"""Verify HTTP metrics coverage, privacy, and telemetry configuration."""

import json
from pathlib import Path
from typing import Never
from unittest.mock import MagicMock, patch

import pytest
import yaml
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route
from starlette.testclient import TestClient

from autographrs.assistant.http_metrics import HttpMetricsMiddleware, create_metrics_provider
from autographrs.assistant.web import create_user_app

ROOT = Path(__file__).resolve().parents[1]


def test_http_middleware_counts_status_and_hides_unknown_paths() -> None:
    """Capture successful and failed routes without recording arbitrary URL content."""
    duration = MagicMock()

    async def successful(_request: Request) -> JSONResponse:
        return JSONResponse({"ok": True})

    async def failing(_request: Request) -> Never:
        raise RuntimeError("failure")

    app = Starlette(
        routes=[Route("/api/chat", successful), Route("/private/{item}", failing)],
        middleware=[Middleware(HttpMetricsMiddleware, duration=duration)],
    )
    with TestClient(app, raise_server_exceptions=False) as client:
        assert client.get("/api/chat?secret=hidden").status_code == 200
        assert client.get("/private/sensitive").status_code == 500
    records = [call.args for call in duration.record.call_args_list]
    assert len(records) == 2
    assert records[0][0] >= 0
    assert records[0][1] == {
        "http.route": "/api/chat",
        "http.request.method": "GET",
        "http.response.status_code": 200,
    }
    assert records[1][1]["http.route"] == "<other>"
    assert records[1][1]["http.response.status_code"] == 500
    assert "secret" not in repr(records) and "sensitive" not in repr(records)


def test_real_histogram_contains_one_measurement_per_request() -> None:
    """Verify exported histogram count and status attributes with the actual OTel SDK."""
    reader = InMemoryMetricReader()
    provider = MeterProvider(metric_readers=[reader])
    duration = provider.get_meter("test").create_histogram("app.http.request.duration", unit="s")

    async def endpoint(_request: Request) -> JSONResponse:
        return JSONResponse({})

    app = Starlette(
        routes=[Route("/api/chat", endpoint)], middleware=[Middleware(HttpMetricsMiddleware, duration=duration)]
    )
    with TestClient(app) as client:
        assert client.get("/api/chat").status_code == 200
        assert client.get("/api/chat").status_code == 200
    data = reader.get_metrics_data()
    assert data is not None
    points = data.resource_metrics[0].scope_metrics[0].metrics[0].data.data_points
    assert len(points) == 1
    assert points[0].count == 2
    assert points[0].attributes["http.response.status_code"] == 200
    provider.shutdown()


def test_metrics_cover_rejected_requests_and_shutdown() -> None:
    """Capture authentication rejections at the outer App boundary and close the provider."""
    workspace = MagicMock()
    provider, histogram = MagicMock(), MagicMock()
    with (
        patch("autographrs.assistant.web.create_metrics_provider", return_value=(provider, histogram)),
        TestClient(create_user_app(workspace)) as client,
    ):
        assert client.post("/api/chat", json={}).status_code == 401
    assert histogram.record.call_args.args[1] == {
        "http.route": "/api/chat",
        "http.request.method": "POST",
        "http.response.status_code": 401,
    }
    provider.shutdown.assert_called_once_with()


def test_collector_absent_leaves_metrics_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    """Local or non-instrumented instances do not create an exporter."""
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)
    assert create_metrics_provider() is None


def test_telemetry_and_dashboard_are_environment_scoped() -> None:
    """All three Apps export metrics separately and the dashboard filters by service."""
    resource = yaml.safe_load((ROOT / "resources" / "bibliographic_assistant.yml").read_text(encoding="utf-8"))
    destination = resource["resources"]["apps"]["bibliographic_assistant"]["telemetry_export_destinations"]
    assert destination == [
        {
            "unity_catalog": {
                "logs_table": "${var.monitoring_catalog}.${var.monitoring_schema}.app_otel_logs",
                "metrics_table": "${var.monitoring_catalog}.${var.monitoring_schema}.app_otel_metrics",
                "traces_table": "${var.monitoring_catalog}.${var.monitoring_schema}.app_otel_spans",
            }
        }
    ]
    dashboard = json.loads((ROOT / "resources" / "dashboards" / "assistant_monitoring.lvdash.json").read_text("utf-8"))
    dataset = next(item for item in dashboard["datasets"] if item["name"] == "http_metrics")
    query = "".join(dataset["queryLines"])
    assert "app_otel_metrics" in query and "app.http.request.duration" in query
    assert "service_name" in query and "current_catalog()" in query
    layout = dashboard["pages"][0]["layout"]
    assert any(item["widget"]["name"] == "http_summary" for item in layout)
    time_filter = next(item["widget"] for item in layout if item["widget"]["name"] == "time_filter")
    assert {item["query"]["datasetName"] for item in time_filter["queries"]} == {"assistant_traces", "http_metrics"}
