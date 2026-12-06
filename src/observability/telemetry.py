"""Thread-safe runtime telemetry collector for LLM tokens, node latencies, and tool counters.

Data Flow:
    ``with collect_run_telemetry(system_name=..., session_id=...) as telemetry:``
      -> ``llm.py`` calls ``record_llm_call(...)`` on every Gemini API invocation
      -> ``graph.py`` / baselines call ``time_node(node_name)`` around each logical step
      -> ``rag_server.py`` / ``memory_server.py`` call ``record_tool_event(...)``
      -> produces a validated ``RunTelemetry`` summary used by ``scripts/run_benchmarks.py`` and
         mirrored into Langfuse root span metadata.

Design Rationale:
    ``HarnessState.current_token_estimate`` tracks *Working Memory footprint* (heuristic state size
    for Auto-Compaction), whereas academic benchmarking requires *cumulative LLM billing tokens*
    (``input_tokens + output_tokens`` across Planner, Sub-agents, Verification Judge, Compactor,
    Synthesizer, and Distiller) plus wall-clock latency. Storing an active collector in both a
    ``ContextVar`` and a thread-safe fallback slot ensures parallel ``Send`` worker threads in
    LangGraph reliably aggregate into the parent run's telemetry without race conditions.
"""

from __future__ import annotations

import contextvars
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class LLMCallMetric(BaseModel):
    """Telemetry record for a single Gemini API invocation."""

    model_config = ConfigDict(extra="forbid")

    operation: str = Field(default="llm_call")
    model: str
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    latency_ms: float = Field(default=0.0, ge=0.0)


class RunTelemetry(BaseModel):
    """Aggregated telemetry for one end-to-end query execution (Baseline or Proposed Harness)."""

    model_config = ConfigDict(extra="forbid")

    system_name: str = Field(default="proposed_harness")
    session_id: str = Field(default="default_session")
    trace_id: str | None = Field(default=None)
    trace_url: str | None = Field(default=None)
    total_input_tokens: int = Field(default=0, ge=0)
    total_output_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    llm_calls_count: int = Field(default=0, ge=0)
    retrieval_calls: int = Field(default=0, ge=0)
    memory_reads: int = Field(default=0, ge=0)
    memory_writes: int = Field(default=0, ge=0)
    compaction_count: int = Field(default=0, ge=0)
    raw_tokens_discarded: int = Field(default=0, ge=0)
    peak_working_memory_tokens: int = Field(default=0, ge=0)
    steps_count: int = Field(default=0, ge=0)
    end_to_end_latency_ms: float = Field(default=0.0, ge=0.0)
    node_latencies_ms: dict[str, float] = Field(default_factory=dict)
    llm_calls: list[LLMCallMetric] = Field(default_factory=list)


class _TelemetryCollector:
    """Internal lock-protected accumulator backing ``RunTelemetry``."""

    def __init__(self, system_name: str, session_id: str) -> None:
        self._lock = threading.Lock()
        self.data = RunTelemetry(system_name=system_name, session_id=session_id)

    def add_llm_call(
        self,
        *,
        model: str,
        input_tokens: int,
        output_tokens: int,
        latency_ms: float,
        operation: str = "llm_call",
    ) -> None:
        in_tok = max(0, int(input_tokens))
        out_tok = max(0, int(output_tokens))
        with self._lock:
            self.data.llm_calls.append(
                LLMCallMetric(
                    operation=operation,
                    model=model,
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    latency_ms=round(max(0.0, latency_ms), 2),
                )
            )
            self.data.total_input_tokens += in_tok
            self.data.total_output_tokens += out_tok
            self.data.total_tokens = self.data.total_input_tokens + self.data.total_output_tokens
            self.data.llm_calls_count += 1

    def add_node_timing(self, node_name: str, elapsed_ms: float, count_as_step: bool = True) -> None:
        with self._lock:
            prev = self.data.node_latencies_ms.get(node_name, 0.0)
            self.data.node_latencies_ms[node_name] = round(prev + max(0.0, elapsed_ms), 2)
            if count_as_step:
                self.data.steps_count += 1

    def add_tool_event(
        self, kind: Literal["retrieval", "memory_read", "memory_write"]
    ) -> None:
        with self._lock:
            if kind == "retrieval":
                self.data.retrieval_calls += 1
            elif kind == "memory_read":
                self.data.memory_reads += 1
            elif kind == "memory_write":
                self.data.memory_writes += 1

    def update_harness_stats(
        self,
        *,
        compaction_count: int = 0,
        raw_tokens_discarded: int = 0,
        working_memory_tokens: int = 0,
        trace_id: str | None = None,
        trace_url: str | None = None,
    ) -> None:
        with self._lock:
            self.data.compaction_count = max(self.data.compaction_count, compaction_count)
            self.data.raw_tokens_discarded = max(
                self.data.raw_tokens_discarded, raw_tokens_discarded
            )
            self.data.peak_working_memory_tokens = max(
                self.data.peak_working_memory_tokens, working_memory_tokens
            )
            if trace_id:
                self.data.trace_id = trace_id
            if trace_url:
                self.data.trace_url = trace_url

    def snapshot(self) -> RunTelemetry:
        with self._lock:
            return self.data.model_copy(deep=True)


_active_collector_var: contextvars.ContextVar[_TelemetryCollector | None] = contextvars.ContextVar(
    "active_telemetry_collector", default=None
)
_fallback_lock = threading.Lock()
_fallback_collector: _TelemetryCollector | None = None


def _get_collector() -> _TelemetryCollector | None:
    collector = _active_collector_var.get()
    if collector is not None:
        return collector
    with _fallback_lock:
        return _fallback_collector


@contextmanager
def collect_run_telemetry(
    system_name: str = "proposed_harness",
    session_id: str = "default_session",
) -> Iterator[_TelemetryCollector]:
    """Capture all LLM calls, tool invocations, and node timings within the enclosed block."""
    global _fallback_collector
    collector = _TelemetryCollector(system_name=system_name, session_id=session_id)
    token = _active_collector_var.set(collector)
    with _fallback_lock:
        prev_fallback = _fallback_collector
        _fallback_collector = collector
    t0 = time.perf_counter()
    try:
        yield collector
    finally:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        with collector._lock:
            collector.data.end_to_end_latency_ms = round(elapsed_ms, 2)
        with _fallback_lock:
            _fallback_collector = prev_fallback
        _active_collector_var.reset(token)


def record_llm_call(
    *,
    model: str,
    input_tokens: int,
    output_tokens: int,
    latency_ms: float,
    operation: str = "llm_call",
) -> None:
    """Record an LLM API call into the active ``RunTelemetry`` collector if one is running."""
    collector = _get_collector()
    if collector is not None:
        collector.add_llm_call(
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=latency_ms,
            operation=operation,
        )


def record_tool_event(kind: Literal["retrieval", "memory_read", "memory_write"]) -> None:
    """Increment retrieval or memory tool counters on the active ``RunTelemetry`` collector."""
    collector = _get_collector()
    if collector is not None:
        collector.add_tool_event(kind)


@contextmanager
def time_node_execution(node_name: str, *, count_as_step: bool = True) -> Iterator[None]:
    """Measure wall-clock execution time of a graph node or baseline step."""
    t0 = time.perf_counter()
    try:
        yield
    finally:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        collector = _get_collector()
        if collector is not None:
            collector.add_node_timing(node_name, elapsed_ms, count_as_step=count_as_step)
