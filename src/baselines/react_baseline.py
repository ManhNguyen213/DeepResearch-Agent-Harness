"""System 2 Baseline: Standard ReAct Agent (Monolithic Context, No Memory, No Isolation).

Data Flow:
    Explicit LangGraph ``StateGraph(ReActState)``:
        ``START`` -> ``react_reason`` (reads full ``messages`` history, decides ``search`` vs.
        ``finish``) -> ``tool_search`` (calls ``hybrid_search`` and appends ALL raw retrieved chunks
        verbatim into ``messages``) -> loops back to ``react_reason`` up to ``max_steps`` -> ``END``.

Design Rationale:
    Implements a fair, explicit LangGraph ReAct agent (respecting AGENTS.md Rule 1: no black-box
    ``AgentExecutor``) that uses the exact same ``gemini-3.8-flash`` LLM gateway and ``hybrid_search``
    MCP tool as System 3, WITHOUT:
      1. Sub-agent Context Isolation (all raw chunks accumulate inside the main ``messages`` buffer),
      2. Auto-Compaction (``messages`` grows monotonically across steps and multi-session turns),
      3. Anti-Poisoning Verification Gate, or
      4. 3-Tier Cognitive Memory (must either carry raw transcript history across sessions or
         re-search blindly without ``ACTIVE`` / ``SUPERSEDED`` state resolution).
"""

from __future__ import annotations

import logging
import re
from typing import Any, Literal

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from src.baselines.schemas import SystemRunOutput, extract_cited_chunk_ids
from src.config import get_settings
from src.harness.compactor import ContextBudgetController
from src.harness.llm import generate_structured, has_valid_gemini_key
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


class ReActDecisionSchema(BaseModel):
    """Structured Thought-Action output for one step of the Standard ReAct loop."""

    model_config = ConfigDict(extra="forbid")

    thought: str = Field(..., description="Brief reasoning about what is known and what is still missing")
    action: Literal["search", "finish"] = Field(
        ..., description="Choose 'search' to run another hybrid_search query, or 'finish' to answer"
    )
    search_query: str = Field(
        default="",
        description="Search query string when action == 'search'",
    )
    final_answer: str = Field(
        default="",
        description="Complete well-cited Markdown answer with [chunk_id] citations when action == 'finish'",
    )


class ReActState(BaseModel):
    """Monolithic state for Standard ReAct: raw tool outputs accumulate directly in ``messages``."""

    model_config = ConfigDict(extra="forbid")

    session_id: str = Field(default="react_session")
    user_query: str
    messages: list[dict[str, str]] = Field(default_factory=list)
    pending_search_query: str = Field(default="")
    retrieved_chunk_ids: list[str] = Field(default_factory=list)
    step_count: int = Field(default=0, ge=0)
    turn_searches: int = Field(default=0, ge=0)
    max_steps: int = Field(default=3, ge=1)
    context_budget_limit: int | None = Field(
        default=None,
        ge=256,
        description="Optional symmetric Working Context token cap; evicts oldest messages FIFO when exceeded",
    )
    evicted_messages_count: int = Field(default=0, ge=0)
    done: bool = Field(default=False)
    final_report: str = Field(default="")
    peak_context_tokens: int = Field(default=0, ge=0)


def _messages_token_estimate(messages: list[dict[str, str]]) -> int:
    blob = "\n".join(m.get("content", "") for m in messages)
    return ContextBudgetController.estimate_tokens(blob)


def _truncate_messages_fifo(
    messages: list[dict[str, str]],
    budget_limit: int | None,
) -> tuple[list[dict[str, str]], int]:
    """Enforce a hard Working Context token budget via standard FIFO sliding-window eviction.

    Preserves the active turn's ``USER QUESTION`` prompt and most recent observation while
    dropping the oldest historical messages first (standard behavior of memoryless chat/ReAct
    agents once conversation history exceeds the configured Working Context budget).
    """
    if budget_limit is None or _messages_token_estimate(messages) <= budget_limit:
        return list(messages), 0

    msgs = list(messages)
    evicted = 0

    curr_user_idx = 0
    for idx in range(len(msgs) - 1, -1, -1):
        if msgs[idx].get("role") == "user" and msgs[idx].get("content", "").startswith(
            "USER QUESTION:"
        ):
            curr_user_idx = idx
            break

    # 1. Evict oldest prior-session messages before the current turn's USER QUESTION
    while curr_user_idx > 0 and _messages_token_estimate(msgs) > budget_limit:
        msgs.pop(0)
        curr_user_idx -= 1
        evicted += 1

    # 2. If current turn alone still exceeds budget, drop oldest intermediate step after msgs[0]
    while len(msgs) > 2 and _messages_token_estimate(msgs) > budget_limit:
        msgs.pop(1)
        evicted += 1

    # 3. Hard ceiling: if [user_prompt, latest_msg] still exceeds budget, clip latest_msg text
    if msgs and _messages_token_estimate(msgs) > budget_limit:
        other_tokens = _messages_token_estimate(msgs[:-1])
        allowed_tokens = max(64, budget_limit - other_tokens)
        max_chars = allowed_tokens * 4
        latest_content = msgs[-1].get("content", "")
        if len(latest_content) > max_chars:
            msgs[-1] = {
                **msgs[-1],
                "content": latest_content[:max_chars] + "\n...[truncated to working context budget]",
            }
            evicted += 1

    return msgs, evicted


def _offline_heuristic_queries(user_query: str) -> list[str]:
    clauses = [
        c.strip(" ,.;:?!-")
        for c in re.split(
            r"\b(?:and|vs\.?|versus|compared to|while)\b|[?;]", user_query, flags=re.IGNORECASE
        )
        if len(c.strip()) > 8
    ]
    if len(clauses) >= 2:
        return clauses[:2]
    return [user_query, f"{user_query} detailed figures metrics dates"]


def build_react_baseline_graph(
    *,
    top_k: int = 5,
    max_steps: int = 3,
    context_budget_limit: int | None = None,
    use_llm: bool | None = None,
) -> StateGraph:
    """Build an explicit LangGraph ReAct loop with monolithic ``messages`` context."""
    settings = get_settings()

    @observe(
        name="react-agent-step",
        as_type="generation",
        capture_input=False,
        capture_output=False,
    )
    def react_reason_node(state: ReActState) -> dict[str, Any]:
        with time_node_execution("react_reason"):
            budget = state.context_budget_limit or context_budget_limit
            next_step = state.step_count + 1
            msgs = list(state.messages)
            if state.step_count == 0 and (
                not msgs or msgs[-1].get("content") != f"USER QUESTION: {state.user_query}"
            ):
                msgs.append({"role": "user", "content": f"USER QUESTION: {state.user_query}"})

            msgs, evicted_in = _truncate_messages_fifo(msgs, budget)
            total_evicted = state.evicted_messages_count + evicted_in
            ctx_tokens = _messages_token_estimate(msgs)
            transcript = "\n\n".join(f"[{m['role'].upper()}]\n{m['content']}" for m in msgs)
            peak_tokens = max(state.peak_context_tokens, ctx_tokens)
            force_finish = next_step > max_steps
            should_call_llm = use_llm if use_llm is not None else has_valid_gemini_key(settings)

            decision: ReActDecisionSchema | None = None
            must_search_first = state.turn_searches == 0 and not force_finish
            if should_call_llm:
                if force_finish:
                    mode_hint = (
                        "You have reached the maximum search steps. Set action='finish' and write a "
                        "thorough final_answer with inline [chunk_id] citations based on the observations above."
                    )
                elif must_search_first:
                    mode_hint = (
                        "You have NOT searched the document corpus for the current USER QUESTION yet. "
                        "Do NOT answer from parametric memory. Set action='search' and formulate a "
                        "targeted search_query to retrieve grounded [chunk_id] evidence first."
                    )
                else:
                    mode_hint = (
                        "Decide whether you need another 'search' to cover missing entities, dates, "
                        "or multi-hop links (action='search'), or if you have enough retrieved chunk "
                        "evidence to write the complete answer with [chunk_id] citations (action='finish')."
                    )
                prompt = f"Conversation & Tool Observations:\n{transcript}\n\nInstruction: {mode_hint}"
                try:
                    res = generate_structured(
                        prompt,
                        ReActDecisionSchema,
                        system_instruction=(
                            "You are a Standard ReAct Research Agent. Reason step-by-step over the "
                            "accumulated message transcript, issue targeted search queries via "
                            "action='search', and when ready set action='finish' with a factual "
                            "final_answer citing [chunk_id]."
                        ),
                        settings=settings,
                    )
                    decision = res.value
                    record_generation_metrics(
                        name=f"react-step-{next_step}",
                        model=res.model,
                        input_data={"step": next_step, "context_tokens_est": ctx_tokens},
                        output_data=decision.model_dump(),
                        input_tokens=res.input_tokens or ctx_tokens,
                        output_tokens=res.output_tokens or 64,
                    )
                except (ValidationError, RuntimeError, ValueError, OSError) as exc:
                    logger.warning("ReAct LLM step %d failed (%s); falling back.", next_step, exc)
                    decision = None

            if decision is None:
                heuristics = _offline_heuristic_queries(state.user_query)
                if not force_finish and state.step_count < len(heuristics):
                    q = heuristics[state.step_count]
                    decision = ReActDecisionSchema(
                        thought=f"Heuristic ReAct step {next_step}: searching '{q}'.",
                        action="search",
                        search_query=q,
                    )
                else:
                    obs_lines = [
                        m["content"][:220]
                        for m in msgs
                        if m["role"] == "tool"
                    ]
                    ans = (
                        f"### Standard ReAct Answer\n\n**Query:** {state.user_query}\n\n"
                        + ("\n\n".join(obs_lines[-2:]) if obs_lines else "No tool observations.")
                    )
                    decision = ReActDecisionSchema(
                        thought="Synthesizing from accumulated observations.",
                        action="finish",
                        final_answer=ans,
                    )

            if must_search_first and (decision.action == "finish" or not decision.search_query.strip()):
                decision = decision.model_copy(
                    update={
                        "action": "search",
                        "search_query": decision.search_query.strip() or state.user_query,
                    }
                )

            if force_finish and decision.action == "search":
                decision = decision.model_copy(
                    update={
                        "action": "finish",
                        "final_answer": decision.final_answer or decision.thought,
                    }
                )

            if decision.action == "finish" or not decision.search_query.strip():
                report = decision.final_answer.strip() or decision.thought
                msgs.append({"role": "assistant", "content": report})
                msgs, evicted_out = _truncate_messages_fifo(msgs, budget)
                final_peak = max(peak_tokens, _messages_token_estimate(msgs))
                return {
                    "messages": msgs,
                    "step_count": next_step,
                    "done": True,
                    "final_report": report,
                    "pending_search_query": "",
                    "peak_context_tokens": final_peak,
                    "evicted_messages_count": total_evicted + evicted_out,
                }

            msgs.append(
                {
                    "role": "assistant",
                    "content": f"Thought: {decision.thought}\nAction: hybrid_search('{decision.search_query}')",
                }
            )
            msgs, evicted_out = _truncate_messages_fifo(msgs, budget)
            return {
                "messages": msgs,
                "step_count": next_step,
                "done": False,
                "pending_search_query": decision.search_query.strip(),
                "peak_context_tokens": max(peak_tokens, _messages_token_estimate(msgs)),
                "evicted_messages_count": total_evicted + evicted_out,
            }

    def tool_search_node(state: ReActState) -> dict[str, Any]:
        with time_node_execution("react_tool_search", count_as_step=False):
            budget = state.context_budget_limit or context_budget_limit
            raw_dicts = hybrid_search(query=state.pending_search_query, top_k=top_k)
            chunks = [RetrievedChunk.model_validate(d) for d in raw_dicts]
            raw_obs = "\n\n".join(
                f"[chunk_id={c.chunk_id} | published_date={c.published_date or 'unknown'} | "
                f"title={c.document_title}]\n{c.content}"
                for c in chunks
            )
            msgs = list(state.messages)
            # Standard ReAct anti-pattern: dump entire raw tool output directly into messages!
            msgs.append(
                {
                    "role": "tool",
                    "content": f"Observation for '{state.pending_search_query}':\n{raw_obs}",
                }
            )
            msgs, evicted_obs = _truncate_messages_fifo(msgs, budget)
            merged_ids = list(state.retrieved_chunk_ids)
            for c in chunks:
                if c.chunk_id not in merged_ids:
                    merged_ids.append(c.chunk_id)
            return {
                "messages": msgs,
                "retrieved_chunk_ids": merged_ids,
                "turn_searches": state.turn_searches + 1,
                "pending_search_query": "",
                "peak_context_tokens": max(state.peak_context_tokens, _messages_token_estimate(msgs)),
                "evicted_messages_count": state.evicted_messages_count + evicted_obs,
            }

    def route_react(state: ReActState) -> Literal["tool_search", "__end__"]:
        if state.done or not state.pending_search_query:
            return END
        return "tool_search"

    workflow = StateGraph(ReActState)
    workflow.add_node("react_reason", react_reason_node)
    workflow.add_node("tool_search", tool_search_node)
    workflow.add_edge(START, "react_reason")
    workflow.add_conditional_edges("react_reason", route_react, ["tool_search", END])
    workflow.add_edge("tool_search", "react_reason")
    return workflow


@observe(
    name="baseline-2-standard-react",
    as_type="agent",
    capture_input=False,
    capture_output=False,
)
def _execute_react_workflow(
    initial_state: ReActState,
    *,
    top_k: int = 5,
    max_steps: int = 3,
    context_budget_limit: int | None = None,
    use_llm: bool | None = None,
) -> dict[str, Any]:
    compiled = build_react_baseline_graph(
        top_k=top_k,
        max_steps=max_steps,
        context_budget_limit=context_budget_limit,
        use_llm=use_llm,
    ).compile()
    result = compiled.invoke(initial_state)
    peak_tokens = int(result.get("peak_context_tokens", 0))
    trace_id, trace_url = get_active_trace_info()
    collector = _get_collector()
    if collector is not None:
        collector.update_harness_stats(
            working_memory_tokens=peak_tokens,
            trace_id=trace_id,
            trace_url=trace_url,
        )
    update_span_io(
        input_data={"user_query": initial_state.user_query, "session_id": initial_state.session_id},
        output_data={
            "final_report": result.get("final_report", ""),
            "steps_count": result.get("step_count", 1),
            "peak_context_tokens": peak_tokens,
            "evicted_messages_count": result.get("evicted_messages_count", 0),
            "retrieved_chunk_ids_count": len(result.get("retrieved_chunk_ids", [])),
        },
    )
    return result


def run_baseline_react(
    user_query: str,
    *,
    session_id: str = "baseline_react_session",
    prior_messages: list[dict[str, str]] | None = None,
    top_k: int = 5,
    max_steps: int = 3,
    context_budget_limit: int | None = None,
    use_llm: bool | None = None,
) -> tuple[SystemRunOutput, list[dict[str, str]]]:
    """Run System 2 (Standard ReAct Agent) and return ``(SystemRunOutput, updated_messages)``.

    When ``context_budget_limit`` is set, enforces the exact same Working Context token budget as
    the Proposed Harness via standard FIFO sliding-window message truncation (since Standard ReAct
    lacks Auto-Compaction and 3-Tier Cognitive Memory).
    """
    init_state = ReActState(
        session_id=session_id,
        user_query=user_query,
        messages=list(prior_messages or []),
        max_steps=max_steps,
        context_budget_limit=context_budget_limit,
    )
    with (
        collect_run_telemetry(system_name="standard_react", session_id=session_id) as collector,
        trace_harness_session(
            session_id=session_id,
            trace_name="baseline-2-standard-react",
            tags=["gr2-benchmark", "standard-react"],
            metadata={
                "system": "standard_react",
                "query": user_query,
                "context_budget_limit": context_budget_limit,
            },
        ),
    ):
        result = _execute_react_workflow(
            init_state,
            top_k=top_k,
            max_steps=max_steps,
            context_budget_limit=context_budget_limit,
            use_llm=use_llm,
        )

    report = str(result.get("final_report", ""))
    retrieved_ids = list(result.get("retrieved_chunk_ids", []))
    cited = extract_cited_chunk_ids(report)
    output = SystemRunOutput(
        system_name="standard_react",
        session_id=session_id,
        user_query=user_query,
        final_report=report,
        cited_chunk_ids=cited,
        retrieved_chunk_ids=retrieved_ids,
        working_memory_tokens=int(result.get("peak_context_tokens", 0)),
        steps_count=max(1, int(result.get("step_count", 1))),
        compaction_triggered=False,
        telemetry=collector.snapshot(),
    )
    return output, list(result.get("messages", []))
