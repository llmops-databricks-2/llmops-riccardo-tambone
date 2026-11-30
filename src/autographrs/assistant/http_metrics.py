"""HTTP metrics for requests reaching the App, without recording request contents."""

import os
import time

from loguru import logger
from opentelemetry.exporter.otlp.proto.grpc.metric_exporter import OTLPMetricExporter
from opentelemetry.metrics import Histogram as MetricHistogram
from opentelemetry.sdk.metrics import Histogram, MeterProvider
from opentelemetry.sdk.metrics.export import AggregationTemporality, PeriodicExportingMetricReader
from starlette.types import ASGIApp, Message, Receive, Scope, Send

ROUTES = frozenset({"/", "/ui.js", "/ui.css", "/api/collection", "/api/chat", "/api/graph", "/api/graph/paper"})


def create_metrics_provider() -> tuple[MeterProvider, MetricHistogram] | None:
    """Create an independent delta metrics exporter only when the App collector is configured."""
    if not os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT"):
        if os.getenv("DATABRICKS_APP_NAME"):
            logger.warning("HTTP metrics disabled: Databricks App telemetry collector endpoint is not configured")
        return None
    exporter = OTLPMetricExporter(preferred_temporality={Histogram: AggregationTemporality.DELTA})
    reader = PeriodicExportingMetricReader(exporter, export_interval_millis=30000)
    provider = MeterProvider(metric_readers=[reader])
    duration = provider.get_meter("autographrs.http").create_histogram(
        "app.http.request.duration", unit="s", description="HTTP request duration"
    )
    return provider, duration


class HttpMetricsMiddleware:
    """Measure status and latency for requests entering the process."""

    def __init__(self, app: ASGIApp, duration: MetricHistogram) -> None:
        self.app = app
        self.duration = duration

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Record one measurement per request without paths containing user input."""
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        started = time.perf_counter()
        status = 500

        async def send_response(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
            await send(message)

        try:
            await self.app(scope, receive, send_response)
        finally:
            path = scope.get("path", "")
            method = scope.get("method", "UNKNOWN")
            self.duration.record(
                time.perf_counter() - started,
                {
                    "http.route": path if path in ROUTES else "<other>",
                    "http.request.method": method if method in {"GET", "POST", "PUT", "PATCH", "DELETE"} else "OTHER",
                    "http.response.status_code": status,
                },
            )
