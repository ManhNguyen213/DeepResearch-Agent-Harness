"""System 1 Baseline: Single-turn Hybrid RAG (inherited from GR1).

Data Flow:
    ``user_query`` -> single MCP ``hybrid_search(query, top_k)`` call -> stuff raw chunks into one
    prompt -> single Gemini ``generate_text`` call -> ``SystemRunOutput``.

Design Rationale:
    Represents the non-agentic GR1 baseline: no query decomposition, no multi-step tool loop, no
    anti-poisoning verification gate, and no cross-session memory. Uses the exact same
    ``hybrid_search`` retriever and ``gemini-3.8-flash`` LLM gateway as the Proposed Harness for
    a controlled apples-to-apples comparison.
"""

from __future__ import annotations

import logging

from src.baselines.schemas import SystemRunOutput, extract_cited_chunk_ids
from src.config import get_settings
from src.harness.compactor import ContextBudgetController
from src.harness.llm import generate_text, has_valid_gemini_key
from src.harness.tools import hybrid_search
from src.observability.telemetry import _get_collector, collect_run_telemetry, time_node_execution
from src.observability.tracing import (
    get_active_trace_info,
    observe,
    record_generation_metrics,
    trace_harness_session,
    update_span_io,
)
from src.schemas.evidence import RetrievedChunk

logger = logging.getLogger(__name__)


@observe(
    name="baseline-1-hybrid-rag",
    as_type="chain",
    capture_input=False,
    capture_output=False,
)
def _execute_single_turn_rag(
    user_query: str,
    session_id: str,
    top_k: int = 8,
    use_llm: bool | None = None,
) -> tuple[str, list[str], int]:
    settings = get_settings()
    with time_node_execution("single_turn_retrieve_and_generate"):
        raw_dicts = hybrid_search(query=user_query, top_k=top_k)
        chunks = [RetrievedChunk.model_validate(d) for d in raw_dicts]
        retrieved_ids = [c.chunk_id for c in chunks]

        context_block = "\n\n".join(
            f"[chunk_id={c.chunk_id} | published_date={c.published_date or 'unknown'} | "
            f"title={c.document_title}]\n{c.content}"
            for c in chunks
        )
        prompt = (
            f"Question: {user_query}\n\n"
            f"Retrieved Context Chunks:\n{context_block}\n\n"
            "Write a comprehensive, accurate answer grounded strictly in the retrieved chunks "
            "above. Cite supporting chunks inline using [chunk_id]."
        )
        working_tokens = ContextBudgetController.estimate_tokens(prompt)
        should_call_llm = use_llm if use_llm is not None else has_valid_gemini_key(settings)

        report = ""
        if should_call_llm and chunks:
            try:
                res = generate_text(
                    prompt,
                    system_instruction=(
                        "You are a Hybrid RAG question-answering assistant. Answer accurately "
                        "using only the provided chunks and cite sources inline as [chunk_id]."
                    ),
                    settings=settings,
                )
                report = res.value
                record_generation_metrics(
                    name="baseline-rag-generation",
                    model=res.model,
                    input_data={"user_query": user_query, "retrieved_chunk_ids": retrieved_ids},
                    output_data={"final_report": report},
                    input_tokens=res.input_tokens or working_tokens,
                    output_tokens=res.output_tokens
                    or ContextBudgetController.estimate_tokens(report),
                )
            except (RuntimeError, ValueError, OSError) as exc:
                logger.warning("Baseline RAG LLM call failed (%s); using extractive fallback.", exc)
                report = ""

        if not report:
            snippets = [f"- {c.content[:220].strip()} [{c.chunk_id}]" for c in chunks[:4]]
            report = (
                f"### Baseline Hybrid RAG Answer\n\n**Query:** {user_query}\n\n"
                + ("\n".join(snippets) if snippets else "No chunks retrieved.")
            )

        trace_id, trace_url = get_active_trace_info()
        collector = _get_collector()
        if collector is not None:
            collector.update_harness_stats(
                working_memory_tokens=working_tokens,
                trace_id=trace_id,
                trace_url=trace_url,
            )
        update_span_io(
            input_data={"user_query": user_query, "session_id": session_id, "top_k": top_k},
            output_data={
                "final_report": report,
                "retrieved_chunk_ids": retrieved_ids,
                "working_memory_tokens": working_tokens,
            },
        )
        return report, retrieved_ids, working_tokens


def run_baseline_rag(
    user_query: str,
    *,
    session_id: str = "baseline_rag_session",
    top_k: int = 8,
    use_llm: bool | None = None,
) -> SystemRunOutput:
    """Run System 1 (Single-turn Hybrid RAG GR1) and return ``SystemRunOutput``."""
    with (
        collect_run_telemetry(system_name="baseline_rag", session_id=session_id) as collector,
        trace_harness_session(
            session_id=session_id,
            trace_name="baseline-1-hybrid-rag",
            tags=["gr2-benchmark", "baseline-rag"],
            metadata={"system": "baseline_rag", "query": user_query},
        ),
    ):
        report, retrieved_ids, working_tokens = _execute_single_turn_rag(
            user_query=user_query,
            session_id=session_id,
            top_k=top_k,
            use_llm=use_llm,
        )

    cited = extract_cited_chunk_ids(report)
    if not cited:
        cited = retrieved_ids[:3]
    return SystemRunOutput(
        system_name="baseline_rag",
        session_id=session_id,
        user_query=user_query,
        final_report=report,
        cited_chunk_ids=cited,
        retrieved_chunk_ids=retrieved_ids,
        working_memory_tokens=working_tokens,
        steps_count=1,
        compaction_triggered=False,
        telemetry=collector.snapshot(),
    )
