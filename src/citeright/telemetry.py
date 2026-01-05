"""Telemetry stub replaced by pinned OTel GenAI adapter."""

class TelemetryManager:
    capture_content = False
    def __init__(self, **kw): pass
    def current_trace_id(self) -> str: return "0" * 32
    def start_genai_span(self, **kw):
        from contextlib import nullcontext
        return nullcontext()
    def record_usage(self, *a, **kw): pass
