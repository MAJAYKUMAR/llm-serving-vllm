"""Optional OpenTelemetry tracing.

Enabled by setting OTEL_EXPORTER_OTLP_ENDPOINT (e.g.
http://otel-collector:4318). Without it, tracing is a no-op and the
OpenTelemetry packages are not required. Request IDs in logs remain
the correlation key either way.
"""

from __future__ import annotations

import os

from app.core.logging import get_logger

logger = get_logger(__name__)


def install_tracing(app, service_name: str) -> bool:
    """Instrument the app when an OTLP endpoint is configured."""
    endpoint = os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT")
    if not endpoint:
        return False
    try:
        from opentelemetry import trace
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
            OTLPSpanExporter,
        )
        from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
    except ImportError:
        logger.warning(
            "OTEL_EXPORTER_OTLP_ENDPOINT is set but OpenTelemetry "
            "packages are not installed; tracing disabled"
        )
        return False

    provider = TracerProvider(
        resource=Resource.create({"service.name": service_name})
    )
    provider.add_span_processor(
        BatchSpanProcessor(OTLPSpanExporter(endpoint=f"{endpoint}/v1/traces"))
    )
    trace.set_tracer_provider(provider)
    FastAPIInstrumentor.instrument_app(app)
    logger.info("OpenTelemetry tracing enabled endpoint=%s", endpoint)
    return True
