"""Baseline systems for Phase 4 3D Experimental Evaluation.

- ``run_baseline_rag``: System 1 — Single-turn Hybrid RAG (GR1 baseline).
- ``run_baseline_react``: System 2 — Standard ReAct Agent (monolithic context, no 3-Tier Memory).
- ``run_proposed_harness``: System 3 — Proposed Agent Harness + Self-Evolving 3-Tier Memory adapter.
"""

from src.baselines.rag_baseline import run_baseline_rag
from src.baselines.react_baseline import build_react_baseline_graph, run_baseline_react
from src.baselines.schemas import SystemRunOutput, extract_cited_chunk_ids
from src.harness.graph import run_harness_with_telemetry
from src.schemas.state import HarnessState


def run_proposed_harness(
    user_query: str,
    *,
    session_id: str = "proposed_harness_session",
    top_k_per_subquery: int = 5,
    token_budget_limit: int | None = None,
    use_llm: bool | None = None,
) -> SystemRunOutput:
    """Run System 3 (Proposed Agent Harness + 3-Tier Memory) wrapped in ``SystemRunOutput``."""
    initial_state = HarnessState(session_id=session_id, user_query=user_query)
    result, telemetry = run_harness_with_telemetry(
        initial_state,
        top_k_per_subquery=top_k_per_subquery,
        token_budget_limit=token_budget_limit,
        use_llm=use_llm,
    )
    verified = result.get("verified_claims", [])
    rejected = result.get("rejected_claims", [])
    cards = result.get("evidence_cards", [])
    snapshots = result.get("snapshots", [])
    report = str(result.get("final_report", ""))

    cited = extract_cited_chunk_ids(report)
    verified_cids = sorted(
        {c.source_chunk_id for c in verified}
        | {cid for s in snapshots for cid in s.preserved_citations}
    )
    if not cited:
        cited = list(verified_cids)

    retrieved_ids: list[str] = []
    for card in cards:
        for cid in card.retrieved_chunk_ids:
            if cid not in retrieved_ids:
                retrieved_ids.append(cid)
    for cid in verified_cids:
        if cid not in retrieved_ids:
            retrieved_ids.append(cid)

    return SystemRunOutput(
        system_name="proposed_harness",
        session_id=session_id,
        user_query=user_query,
        final_report=report,
        cited_chunk_ids=cited,
        retrieved_chunk_ids=retrieved_ids,
        working_memory_tokens=int(result.get("current_token_estimate", 0)),
        steps_count=max(1, int(result.get("iteration_count", 1))),
        compaction_triggered=len(snapshots) > 0,
        verified_claims_count=len(verified),
        rejected_claims_count=len(rejected),
        telemetry=telemetry,
    )


__all__ = [
    "SystemRunOutput",
    "build_react_baseline_graph",
    "extract_cited_chunk_ids",
    "run_baseline_rag",
    "run_baseline_react",
    "run_proposed_harness",
]
