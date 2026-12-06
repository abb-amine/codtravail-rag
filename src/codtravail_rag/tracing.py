"""Traçage OpenTelemetry : un span par étape du pipeline RAG.

Export par défaut en JSONL (``results/traces.jsonl``), lisible sans backend.
Un export OTLP/HTTP et un export console sont également disponibles.
"""

from __future__ import annotations

import json
import logging
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    ConsoleSpanExporter,
    SimpleSpanProcessor,
    SpanExporter,
    SpanExportResult,
)

log = logging.getLogger(__name__)

_PROVIDER: TracerProvider | None = None
_TRACER: trace.Tracer | None = None
_EXPORTER_PATH: Path | None = None


class JsonlSpanExporter(SpanExporter):
    """Écrit un objet JSON par span terminé (une ligne par span)."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def export(self, spans) -> SpanExportResult:
        try:
            with open(self.path, "a", encoding="utf-8") as fh:
                for span in spans:
                    ctx = span.get_span_context()
                    parent = span.parent
                    record = {
                        "trace_id": format(ctx.trace_id, "032x"),
                        "span_id": format(ctx.span_id, "016x"),
                        "parent_span_id": (
                            format(parent.span_id, "016x") if parent else None
                        ),
                        "name": span.name,
                        "start_unix_nano": span.start_time,
                        "end_unix_nano": span.end_time,
                        "duration_ms": round(
                            ((span.end_time or 0) - (span.start_time or 0)) / 1e6, 3
                        ),
                        "status": span.status.status_code.name,
                        "attributes": dict(span.attributes or {}),
                    }
                    fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            return SpanExportResult.SUCCESS
        except Exception as exc:  # noqa: BLE001
            log.warning("Export de trace échoué: %s", exc)
            return SpanExportResult.FAILURE

    def shutdown(self) -> None:
        return None


def setup_tracing(cfg) -> None:
    """Initialise le TracerProvider global (idempotent)."""
    global _PROVIDER, _TRACER, _EXPORTER_PATH
    if _PROVIDER is not None or not cfg.tracing.enabled:
        return
    provider = TracerProvider(
        resource=Resource.create({"service.name": cfg.tracing.service_name})
    )
    exporter_name = cfg.tracing.exporter
    if exporter_name == "jsonl":
        path = Path(cfg.tracing.jsonl_path)
        if not path.is_absolute():
            from .config import _path

            path = _path(cfg.tracing.jsonl_path)
        _EXPORTER_PATH = path
        provider.add_span_processor(SimpleSpanProcessor(JsonlSpanExporter(path)))
    elif exporter_name == "console":
        provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))
    elif exporter_name == "otlp":
        try:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
                OTLPSpanExporter,
            )

            provider.add_span_processor(
                SimpleSpanProcessor(
                    OTLPSpanExporter(endpoint=cfg.tracing.otlp_endpoint)
                )
            )
        except ImportError:
            log.warning(
                "Exporter OTLP absent (pip install opentelemetry-exporter-otlp) : "
                "repli JSONL."
            )
            path = Path(cfg.tracing.jsonl_path)
            _EXPORTER_PATH = path
            provider.add_span_processor(SimpleSpanProcessor(JsonlSpanExporter(path)))
    trace.set_tracer_provider(provider)
    _PROVIDER = provider
    _TRACER = provider.get_tracer(cfg.tracing.service_name)


def get_tracer() -> trace.Tracer | None:
    return _TRACER


def flush_tracing() -> None:
    if _PROVIDER is not None:
        try:
            _PROVIDER.force_flush()
        except Exception:  # noqa: BLE001
            pass


def _clean(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, (list, tuple)):
        return ",".join(str(v) for v in value)
    return str(value)


class StageTimer:
    """Chronomètre par étape + spans OpenTelemetry, partagés par requête."""

    def __init__(self, tracer: trace.Tracer | None = None, attrs: dict | None = None):
        self.tracer = tracer
        self.timings: dict[str, float] = {}
        self.attrs = attrs or {}

    @contextmanager
    def stage(self, name: str, **attributes: Any) -> Iterator[None]:
        started = time.perf_counter()
        span = self.tracer.start_span(name) if self.tracer else None
        try:
            yield
        finally:
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            self.timings[name] = round(elapsed_ms, 2)
            if span is not None:
                for key, value in {**self.attrs, **attributes}.items():
                    span.set_attribute(key, _clean(value))
                span.set_attribute("duration_ms", round(elapsed_ms, 3))
                span.end()

    def total_ms(self) -> float:
        return round(sum(self.timings.values()), 2)

    def slowest(self) -> tuple[str, float]:
        if not self.timings:
            return ("", 0.0)
        name = max(self.timings, key=self.timings.get)
        return name, self.timings[name]


def summarize_traces(path: str | Path) -> dict:
    """Agrège un fichier de traces : durée moyenne/max par nom de span."""
    path = Path(path)
    if not path.exists():
        return {}
    agg: dict[str, dict[str, Any]] = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            try:
                span = json.loads(line)
            except json.JSONDecodeError:
                continue
            entry = agg.setdefault(
                span["name"], {"count": 0, "total_ms": 0.0, "max_ms": 0.0}
            )
            entry["count"] += 1
            entry["total_ms"] += span["duration_ms"]
            entry["max_ms"] = max(entry["max_ms"], span["duration_ms"])
    for entry in agg.values():
        entry["mean_ms"] = round(entry["total_ms"] / entry["count"], 2)
        entry["total_ms"] = round(entry["total_ms"], 2)
        entry["max_ms"] = round(entry["max_ms"], 2)
    return dict(
        sorted(agg.items(), key=lambda kv: kv[1]["mean_ms"], reverse=True)
    )
