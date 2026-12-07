"""LangGraph StateGraph orchestrator for the 4-Layer Deep Research Agent Harness.

Data Flow:
    START -> ``context_controller`` (loads Procedural Memory & runs Auto-Compaction if >= 70% budget)
          -> ``planner`` (checks Temporal Semantic Memory & decomposes query into 2-4 ``SubQueryTask``;
             on later rounds re-plans only the sub-queries the gate could not ground)
          -> [conditional fan-out via ``Send("subagent_worker", task)`` x N in parallel]
          -> ``verification_gate`` (2-tier citation + entailment check; sets ``needs_more_research``)
          -> loop back to ``context_controller`` while ungrounded sub-queries remain (bounded by
             ``max_research_iterations``), else ``memory_commit`` (writes verified claims to Tier 2)
          -> ``synthesizer`` -> ``learn`` (episode log + procedural rule distillation) -> END.

Design Rationale:
    Using LangGraph's ``Send`` API with the ``merge_or_clear_evidence_cards`` reducer runs each
    ``SubQueryTask`` in an isolated ``subagent_worker`` node invocation. Raw retrieved chunks
    (~3,000-5,000 tokens per sub-query) are discarded inside ``IsolatedSubAgentWorker``, and only
    compact ``StructuredEvidenceCard`` objects (~300 tokens) are merged into ``HarnessState``.
"""

import logging
import re
from typing import Any, Literal

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from src.config import get_settings
from src.harness import tools
from src.harness.committer import MemoryCommitter
from src.harness.compactor import ContextBudgetController
from src.harness.distiller import SessionDistiller
from src.harness.llm import generate_text, has_valid_gemini_key
from src.harness.planner import QueryPlanner
from src.harness.subagent import IsolatedSubAgentWorker
from src.harness.verifier import VerificationGate
from src.observability.telemetry import (
    RunTelemetry,
    _get_collector,
    collect_run_telemetry,
    time_node_execution,
)
from src.observability.tracing import (
    attach_otel_context,
    capture_otel_context,
    get_active_trace_info,
    observe,
    record_generation_metrics,
    trace_harness_session,
    update_span_io,
)
from src.schemas.state import (
    CLEAR_CARDS_SENTINEL,
    HarnessState,
    SubQueryTask,
    grounded_evidence_cards,
)

logger = logging.getLogger(__name__)

_TEXT_CMD_RE = re.compile(r"\\(?:text|textbf|textrm|mathrm|mathbf)\{([^{}]*)\}")
_FRAC_CMD_RE = re.compile(r"\\frac\{([^{}]+)\}\{([^{}]+)\}")
_DISPLAY_MATH_RE = re.compile(r"\$\$\s*(.*?)\s*\$\$", re.DOTALL)


def normalize_financial_markdown(text: str) -> str:
    """Convert stray LaTeX math syntax into clean plain-Markdown formulas while preserving '$' currency."""
    if not text:
        return text
    cleaned = text
    for _ in range(3):
        cleaned = _TEXT_CMD_RE.sub(r"\1", cleaned)
    for _ in range(3):
        cleaned = _FRAC_CMD_RE.sub(r"(\1) / (\2)", cleaned)

    cleaned = _DISPLAY_MATH_RE.sub(
        lambda m: f"\n```text\n{m.group(1).strip()}\n```\n",
        cleaned,
    )
    replacements = (
        ("\\left(", "("),
        ("\\right)", ")"),
        ("\\left[", "["),
        ("\\right]", "]"),
        ("\\times", " * "),
        ("\\cdot", " * "),
        ("\\div", " / "),
        ("\\approx", "≈"),
        ("\\leq", "<="),
        ("\\geq", ">="),
        ("\\le", "<="),
        ("\\ge", ">="),
        ("\\%", "%"),
        ("\\$", "$"),
    )
    for src, dst in replacements:
        cleaned = cleaned.replace(src, dst)
    cleaned = re.sub(r"\\\s*\[(.*?)\\\s*\]", lambda m: f"`{m.group(1).strip()}`", cleaned, flags=re.DOTALL)
    cleaned = re.sub(r"\\\s*\((.*?)\\\s*\)", lambda m: f"`{m.group(1).strip()}`", cleaned)
    return cleaned.strip()


def build_harness_graph(
    *,
    token_budget_limit: int | None = None,
    compaction_threshold: float | None = None,
    top_k_per_subquery: int = 5,
    use_llm: bool | None = None,
) -> StateGraph:
    """Construct the explicit LangGraph StateGraph for the Deep Research Agent Harness."""
    settings = get_settings()
    compactor = ContextBudgetController(
        token_budget_limit=token_budget_limit or settings.token_budget_limit,
        compaction_threshold=compaction_threshold or settings.compaction_threshold,
        use_llm=use_llm,
    )
    planner = QueryPlanner(use_llm=use_llm)
    subagent_worker = IsolatedSubAgentWorker(top_k=top_k_per_subquery, use_llm=use_llm)
    verifier = VerificationGate(
        grounding_threshold=settings.grounding_confidence_threshold,
        use_llm=use_llm,
        # Late-bound so tests (and a future real MCP client) can swap the tool gateway function.
        chunk_fetcher=lambda chunk_id: tools.get_chunk_by_id(chunk_id),
    )
    committer = MemoryCommitter()
    distiller = SessionDistiller(use_llm=use_llm)

    parent_otel_ctx: list[Any] = [None]

    def context_controller_node(state: HarnessState) -> dict[str, Any]:
        parent_otel_ctx[0] = capture_otel_context()
        with time_node_execution("context_controller"):
            compacted = compactor.compact_state(state)
            was_compacted = len(compacted.snapshots) > len(state.snapshots)
            return {
                "procedural_rules": compacted.procedural_rules,
                "snapshots": compacted.snapshots,
                "scratchpad": compacted.scratchpad,
                "evidence_cards": CLEAR_CARDS_SENTINEL if was_compacted else compacted.evidence_cards,
                "current_token_estimate": compacted.current_token_estimate,
            }

    def planner_node(state: HarnessState) -> dict[str, Any]:
        parent_otel_ctx[0] = capture_otel_context()
        with time_node_execution("planner"):
            plan_updates = planner.plan(state)
            updated_state = state.model_copy(update=plan_updates)
            plan_updates["current_token_estimate"] = compactor.compute_state_tokens(updated_state)
            return plan_updates

    def dispatch_subagents(state: HarnessState) -> list[Send] | str:
        """Fan-out pending SubQueryTask items in parallel via LangGraph Send API."""
        pending_tasks = [sq for sq in state.sub_queries if not sq.completed]
        if not pending_tasks:
            return "verification_gate"
        return [Send("subagent_worker", task) for task in pending_tasks]

    def subagent_worker_node(task: SubQueryTask | dict[str, Any] | HarnessState) -> dict[str, Any]:
        """Isolated Sub-agent node invoked via Send('subagent_worker', SubQueryTask).

        No lock is held here: LangGraph runs the ``Send`` branches in parallel threads and the
        retriever / stores are safe for concurrent reads (covered by a regression test).
        """
        with attach_otel_context(parent_otel_ctx[0]), time_node_execution("subagent_worker"):
            if isinstance(task, HarnessState):
                cards = [
                    subagent_worker.execute_isolated(task=sq)
                    for sq in task.sub_queries
                    if not sq.completed
                ]
                return {"evidence_cards": cards}
            sub_task = task if isinstance(task, SubQueryTask) else SubQueryTask.model_validate(task)
            card = subagent_worker.execute_isolated(task=sub_task)
            return {"evidence_cards": [card]}

    def verification_gate_node(state: HarnessState) -> dict[str, Any]:
        with time_node_execution("verification_gate"):
            # Only cards that have not been gated yet: re-verifying old cards each round would
            # duplicate rejected claims and waste judge calls.
            new_cards = [
                c for c in state.evidence_cards if c.sub_query_id not in state.gated_sub_query_ids
            ]
            per_card = verifier.verify_by_card(new_cards)

            rejected: list = []
            card_claims: list = []
            feedback: list[str] = []
            for card in new_cards:
                card_verified, card_rejected = per_card[card.sub_query_id]
                card_claims.extend(card_verified)
                rejected.extend(card_rejected)
                # A degraded card means "LLM unavailable": retrying cannot help, so do not loop on it.
                if not card_verified and not card.degraded:
                    feedback.append(card.sub_query)

            seen = {(c.entity, c.attribute, c.source_chunk_id) for c in state.verified_claims}
            fresh: list = []
            for c in card_claims:
                key = (c.entity, c.attribute, c.source_chunk_id)
                if key not in seen:
                    seen.add(key)
                    fresh.append(c)
            merged_verified = list(state.verified_claims) + fresh
            needs_more = bool(feedback) and state.iteration_count < settings.max_research_iterations

            completed_sub_queries = [
                sq.model_copy(update={"completed": True}) for sq in state.sub_queries
            ]
            next_state = state.model_copy(
                update={
                    "sub_queries": completed_sub_queries,
                    "verified_claims": merged_verified,
                    "rejected_claims": list(state.rejected_claims) + rejected,
                }
            )
            return {
                "sub_queries": completed_sub_queries,
                "verified_claims": merged_verified,
                "rejected_claims": next_state.rejected_claims,
                "pending_commit_claims": list(state.pending_commit_claims) + fresh,
                "gated_sub_query_ids": list(state.gated_sub_query_ids)
                + [c.sub_query_id for c in new_cards],
                "verification_feedback": feedback if needs_more else [],
                "current_token_estimate": compactor.compute_state_tokens(next_state),
                "needs_more_research": needs_more,
            }

    def memory_commit_node(state: HarnessState) -> dict[str, Any]:
        """Write newly verified claims to Temporal Semantic Memory (the only long-term writer)."""
        with time_node_execution("memory_commit"):
            report = committer.commit(state.pending_commit_claims)
            return {
                "committed_memory_ids": list(state.committed_memory_ids) + report.committed_ids,
                "pending_commit_claims": [],
            }

    def learn_node(state: HarnessState) -> dict[str, Any]:
        """Log the episode and distil a ProceduralRule from successful sessions."""
        with time_node_execution("learn"):
            distiller.distill(state, new_verified=len(state.committed_memory_ids))
            return {"current_token_estimate": state.current_token_estimate}

    @observe(
        name="final-report-synthesis",
        as_type="generation",
        capture_input=False,
        capture_output=False,
    )
    def _synthesize_with_llm(prompt: str, user_query: str, citations: list[str]) -> str:
        result = generate_text(
            prompt,
            system_instruction=(
                "You are the Lead Synthesizer of a Deep Research Agent Harness. "
                "Produce an accurate, well-structured Markdown report grounded strictly in "
                "the provided verified claims and evidence cards with [chunk_id] citations. "
                "Formatting rules: DO NOT use LaTeX math syntax (never write '$$', '\\[', "
                "'\\(', '\\frac', '\\text', or '\\approx'). Write all financial formulas and "
                "calculations in clean plain-text Markdown or inline/fenced code blocks "
                "(e.g., `Quick Ratio = (15,754 - 5,280) / 10,936 = 0.96`) and write currency "
                "values naturally (e.g., `$15,754 million`)."
            ),
            settings=settings,
        )
        cleaned_out = normalize_financial_markdown(result.value) if result.value else ""
        if cleaned_out:
            record_generation_metrics(
                name="final-report-synthesis",
                model=result.model,
                input_data={"user_query": user_query, "citations": citations},
                output_data={"final_report": cleaned_out},
                input_tokens=result.input_tokens or compactor.estimate_tokens(prompt),
                output_tokens=result.output_tokens or compactor.estimate_tokens(cleaned_out),
            )
        return cleaned_out

    @observe(
        name="report-synthesizer",
        as_type="chain",
        capture_input=False,
        capture_output=False,
    )
    def synthesizer_node(state: HarnessState) -> dict[str, Any]:
        with time_node_execution("synthesizer"):
            citations = sorted(
                {c.source_chunk_id for c in state.verified_claims}
                | {cid for snap in state.snapshots for cid in snap.preserved_citations}
            )
            # Only gate-approved evidence may shape the report (summaries are not entailment-checked).
            grounded_cards = grounded_evidence_cards(state.evidence_cards, state.verified_claims)
            should_call_llm = use_llm if use_llm is not None else has_valid_gemini_key()
            report = ""

            if should_call_llm and (grounded_cards or state.verified_claims or state.snapshots):
                cards_digest = "\n".join(
                    f"- [{c.sub_query_id}] {c.sub_query}: {c.summary}" for c in grounded_cards
                )
                snaps_digest = "\n".join(s.condensed_reasoning for s in state.snapshots)
                claims_digest = "\n".join(
                    f"- {c.entity}.{c.attribute}: {c.value}"
                    f"{f' (valid_from={c.valid_from})' if c.valid_from else ''} [{c.source_chunk_id}]"
                    for c in state.verified_claims[:35]
                )
                prompt = (
                    f"Research Question: {state.user_query}\n\n"
                    f"Working Memory Scratchpad & Temporal Status:\n{state.scratchpad or 'None'}\n\n"
                    f"Compacted Snapshots:\n{snaps_digest or 'None'}\n\n"
                    f"Structured Evidence Cards:\n{cards_digest or 'None'}\n\n"
                    f"Verified Claims:\n{claims_digest or 'None'}\n\n"
                    f"Write a structured, well-cited synthesis report answering every part of the "
                    f"research question. When the question asks for a derived financial ratio, "
                    f"percentage, multi-year average, difference, or unit conversion (e.g. USD "
                    f"millions to billions), explicitly compute the formula step-by-step from the "
                    f"verified component figures, state the exact figure and the rounded figure "
                    f"using the precision requested by the question (defaulting to 2 decimal "
                    f"places for ratios and 1 decimal place for percentages), and always evaluate "
                    f"thresholds against the exact figure rather than a coarser rounded value. "
                    f"Do NOT use LaTeX math syntax ('$$', '\\frac', '\\text'); express formulas "
                    f"in plain Markdown or code blocks (e.g. `Ratio = (A - B) / C = 0.96`). "
                    f"Cite all supporting verified sources inline using exact [chunk_id] tags "
                    f"so every multi-hop hop has complete provenance."
                )
                try:
                    report = _synthesize_with_llm(prompt, state.user_query, citations)
                except (RuntimeError, ValueError, OSError) as exc:
                    logger.warning("LLM report synthesis failed (%s); using template report.", exc)
                    report = ""

            if not report:
                card_lines = [
                    f"- **{c.sub_query_id} ({c.sub_query}):** {c.summary}" for c in grounded_cards
                ]
                claim_lines = [
                    f"- {c.entity}.{c.attribute}: {c.value}"
                    f"{f' (valid_from={c.valid_from})' if c.valid_from else ''} [{c.source_chunk_id}]"
                    for c in state.verified_claims[:20]
                ]
                snap_lines = [f"- {s.condensed_reasoning}" for s in state.snapshots]
                findings_section = (
                    "\n".join(snap_lines + card_lines + claim_lines)
                    or "No verified evidence was found for this query."
                )
                report = (
                    f"### Deep Research Synthesis\n\n"
                    f"**Query:** {state.user_query}\n\n"
                    f"**Key Findings:**\n{findings_section}\n\n"
                    f"**Verified Claims ({len(state.verified_claims)}):** "
                    f"Grounded in chunks: {', '.join(citations) if citations else 'None'}."
                )

            token_est = compactor.compute_state_tokens(state)
            update_span_io(
                input_data={
                    "user_query": state.user_query,
                    "verified_claims_count": len(state.verified_claims),
                    "citations": citations,
                },
                output_data={
                    "final_report": report,
                    "current_token_estimate": token_est,
                },
            )
            return {
                "final_report": report,
                "current_token_estimate": token_est,
            }

    def route_after_verification(
        state: HarnessState,
    ) -> Literal["context_controller", "memory_commit"]:
        if state.needs_more_research and state.iteration_count < settings.max_research_iterations:
            return "context_controller"
        return "memory_commit"

    workflow = StateGraph(HarnessState)
    workflow.add_node("context_controller", context_controller_node)
    workflow.add_node("planner", planner_node)
    workflow.add_node("subagent_worker", subagent_worker_node)
    workflow.add_node("verification_gate", verification_gate_node)
    workflow.add_node("memory_commit", memory_commit_node)
    workflow.add_node("synthesizer", synthesizer_node)
    workflow.add_node("learn", learn_node)

    workflow.add_edge(START, "context_controller")
    workflow.add_edge("context_controller", "planner")
    workflow.add_conditional_edges(
        "planner",
        dispatch_subagents,
        ["subagent_worker", "verification_gate"],
    )
    workflow.add_edge("subagent_worker", "verification_gate")
    workflow.add_conditional_edges(
        "verification_gate",
        route_after_verification,
        {
            "context_controller": "context_controller",
            "memory_commit": "memory_commit",
        },
    )
    workflow.add_edge("memory_commit", "synthesizer")
    workflow.add_edge("synthesizer", "learn")
    workflow.add_edge("learn", END)
    return workflow


@observe(
    name="deep-research-main-agent",
    as_type="agent",
    capture_input=False,
    capture_output=False,
)
def _execute_traced_graph(initial_state: HarnessState, **graph_kwargs: Any) -> dict[str, Any]:
    """Internal helper wrapped in an ``agent`` root span."""
    compiled = build_harness_graph(**graph_kwargs).compile()
    result = compiled.invoke(initial_state)
    cards = result.get("evidence_cards", [])
    snapshots = result.get("snapshots", [])
    raw_discarded = sum(getattr(c, "raw_tokens_consumed", 0) for c in cards)
    working_mem_tokens = int(result.get("current_token_estimate", 0))
    trace_id, trace_url = get_active_trace_info()

    collector = _get_collector()
    if collector is not None:
        collector.update_harness_stats(
            compaction_count=len(snapshots),
            raw_tokens_discarded=raw_discarded,
            working_memory_tokens=working_mem_tokens,
            trace_id=trace_id,
            trace_url=trace_url,
        )
        tel_snap = collector.snapshot()
        total_llm_tokens = tel_snap.total_tokens
    else:
        total_llm_tokens = 0

    update_span_io(
        input_data={
            "user_query": initial_state.user_query,
            "session_id": initial_state.session_id,
        },
        output_data={
            "final_report": result.get("final_report", ""),
            "verified_claims_count": len(result.get("verified_claims", [])),
            "rejected_claims_count": len(result.get("rejected_claims", [])),
            "iteration_count": result.get("iteration_count", 0),
            "current_token_estimate": working_mem_tokens,
            "total_llm_tokens": total_llm_tokens,
        },
        metadata={
            "sub_queries_count": len(result.get("sub_queries", [])),
            "evidence_cards_count": len(cards),
            "snapshots_count": len(snapshots),
            "compaction_triggered": len(snapshots) > 0,
            "raw_tokens_discarded": raw_discarded,
        },
    )
    return result


def run_harness_workflow(initial_state: HarnessState, **graph_kwargs: Any) -> dict[str, Any]:
    """Execute the full Deep Research Agent Harness with Langfuse session & trace propagation."""
    with trace_harness_session(
        session_id=initial_state.session_id,
        trace_name="deep-research-harness-run",
        metadata={"initial_query": initial_state.user_query},
    ):
        return _execute_traced_graph(initial_state, **graph_kwargs)


def run_harness_with_telemetry(
    initial_state: HarnessState, **graph_kwargs: Any
) -> tuple[dict[str, Any], RunTelemetry]:
    """Execute the Deep Research Agent Harness and return ``(state_result, RunTelemetry)``."""
    with collect_run_telemetry(
        system_name="proposed_harness", session_id=initial_state.session_id
    ) as collector:
        result = run_harness_workflow(initial_state, **graph_kwargs)
    return result, collector.snapshot()
