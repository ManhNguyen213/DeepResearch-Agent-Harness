"""Tests for the verification gate (2 tiers), self-correction loop, memory committer and distiller.

All tests are offline: the LLM gateway and the chunk lookup are replaced by fakes.
"""

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from src.harness import tools
from src.harness.committer import MemoryCommitter
from src.harness.distiller import SessionDistiller
from src.harness.graph import build_harness_graph
from src.harness.llm import LLMGatewayError, LLMResult
from src.harness.subagent import IsolatedSubAgentWorker
from src.harness.verifier import ClaimJudgement, JudgementBatch, VerificationGate
from src.mcp_servers import memory_server
from src.schemas.evidence import EvidenceClaim, StructuredEvidenceCard
from src.schemas.state import HarnessState, SubQueryTask

CHUNKS = {
    "c1": {"chunk_id": "c1", "content": "FPT invested 200M USD in AI in 2025.", "published_date": "2025-06-01"},
    "undated": {"chunk_id": "undated", "content": "Some text.", "published_date": None},
}


def _fetch(chunk_id: str) -> dict[str, Any] | None:
    return CHUNKS.get(chunk_id)


def _claim(chunk_id: str = "c1", score: float = 0.95, attr: str = "AI_Capex") -> EvidenceClaim:
    return EvidenceClaim(
        entity="FPT",
        attribute=attr,
        value="200M USD",
        source_chunk_id=chunk_id,
        valid_from="2025-06-01",
        confidence_score=score,
    )


def _card(*claims: EvidenceClaim, degraded: bool = False, sq: str = "sq_1") -> StructuredEvidenceCard:
    return StructuredEvidenceCard(
        sub_query_id=sq,
        sub_query="FPT capex?",
        summary="s",
        claims=list(claims),
        retrieved_chunk_ids=["c1", "undated"],
        degraded=degraded,
    )


def _judge_returns(*scores: float):
    batch = JudgementBatch(
        judgements=[ClaimJudgement(claim_index=i, entailment_score=s) for i, s in enumerate(scores)]
    )
    return lambda *a, **k: LLMResult(batch, 10, 5, "fake-judge")


# ------------------------------------------------------------------ tier 1 / tier 2


def test_tier1_rejects_chunk_missing_from_corpus_even_if_listed_as_retrieved() -> None:
    card = _card(_claim("c1"), _claim("ghost"))
    card = card.model_copy(update={"retrieved_chunk_ids": ["c1", "ghost"]})
    gate = VerificationGate(use_llm=False, chunk_fetcher=_fetch)

    verified, rejected = gate.verify_cards([card])

    assert [c.source_chunk_id for c in verified] == ["c1"]
    assert [c.source_chunk_id for c in rejected] == ["ghost"]


def test_tier1_chunk_lookup_error_fails_closed() -> None:
    def broken(_: str) -> dict[str, Any] | None:
        raise RuntimeError("index down")

    verified, rejected = VerificationGate(use_llm=False, chunk_fetcher=broken).verify_cards(
        [_card(_claim())]
    )
    assert verified == [] and len(rejected) == 1


def test_tier2_judge_score_replaces_self_reported_confidence(monkeypatch: pytest.MonkeyPatch) -> None:
    # Sub-agent claims 0.99 for both, the independent judge supports only the first.
    monkeypatch.setattr("src.harness.verifier.generate_structured", _judge_returns(0.95, 0.20))
    card = _card(_claim(score=0.99, attr="A"), _claim(score=0.99, attr="B"))

    verified, rejected = VerificationGate(use_llm=True, chunk_fetcher=_fetch).verify_cards([card])

    assert [c.attribute for c in verified] == ["A"]
    assert verified[0].confidence_score == 0.95
    assert [c.attribute for c in rejected] == ["B"]
    assert rejected[0].confidence_score == 0.20


def test_tier2_judge_failure_rejects_everything(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*a: Any, **k: Any) -> Any:
        raise LLMGatewayError("503")

    monkeypatch.setattr("src.harness.verifier.generate_structured", boom)
    verified, rejected = VerificationGate(use_llm=True, chunk_fetcher=_fetch).verify_cards(
        [_card(_claim(score=0.99))]
    )
    assert verified == [] and len(rejected) == 1


def test_degraded_card_is_never_judged_or_verified(monkeypatch: pytest.MonkeyPatch) -> None:
    def must_not_run(*a: Any, **k: Any) -> Any:
        raise AssertionError("judge must not be called for degraded cards")

    monkeypatch.setattr("src.harness.verifier.generate_structured", must_not_run)
    verified, rejected = VerificationGate(use_llm=True, chunk_fetcher=_fetch).verify_cards(
        [_card(_claim(score=0.40), degraded=True)]
    )
    assert verified == [] and len(rejected) == 1


# ------------------------------------------------------------------ self-correction loop


def _patch_subagent(monkeypatch: pytest.MonkeyPatch, grounded_from_iteration: int) -> None:
    """Fake worker: empty (non-degraded) cards until ``grounded_from_iteration``, then one claim."""

    def execute(self: IsolatedSubAgentWorker, task: SubQueryTask, raw_chunks: Any = None):
        grounded = task.sub_query_id.startswith("sq_iter") and (
            int(task.sub_query_id.split("_")[1].removeprefix("iter")) >= grounded_from_iteration
        )
        claims = [_claim(attr=f"fact_{task.sub_query_id}")] if grounded else []
        return _card(*claims, sq=task.sub_query_id)

    monkeypatch.setattr(IsolatedSubAgentWorker, "execute_isolated", execute)
    monkeypatch.setattr(tools, "get_chunk_by_id", _fetch)


def test_self_correction_replans_ungrounded_subqueries_then_commits(
    isolated_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_subagent(monkeypatch, grounded_from_iteration=2)
    graph = build_harness_graph(use_llm=False).compile()

    result = graph.invoke(HarnessState(user_query="Compare FPT AI capex in 2024 and 2025"))

    assert result["iteration_count"] == 2
    assert result["needs_more_research"] is False
    assert result["verification_feedback"] == []
    assert len(result["verified_claims"]) == 2
    assert len(result["committed_memory_ids"]) == 2
    assert result["pending_commit_claims"] == []
    stored = memory_server.query_temporal_memory(entity="FPT", active_only=True)
    assert {r["attribute"] for r in stored} == {"fact_sq_iter2_1", "fact_sq_iter2_2"}


def test_self_correction_loop_is_bounded(isolated_env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_subagent(monkeypatch, grounded_from_iteration=999)
    graph = build_harness_graph(use_llm=False).compile()

    result = graph.invoke(HarnessState(user_query="Compare FPT AI capex in 2024 and 2025"))

    from src.config import get_settings

    assert result["iteration_count"] == get_settings().max_research_iterations
    assert result["verified_claims"] == []
    assert result["committed_memory_ids"] == []
    assert result["final_report"]


def test_fabricated_claim_never_reaches_long_term_memory(
    isolated_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def execute(self: IsolatedSubAgentWorker, task: SubQueryTask, raw_chunks: Any = None):
        return _card(_claim("c1", attr="real"), _claim("ghost", attr="fabricated"), sq=task.sub_query_id)

    monkeypatch.setattr(IsolatedSubAgentWorker, "execute_isolated", execute)
    monkeypatch.setattr(tools, "get_chunk_by_id", _fetch)
    graph = build_harness_graph(use_llm=False).compile()

    result = graph.invoke(HarnessState(user_query="Compare FPT AI capex in 2024 and 2025"))

    attrs = {r["attribute"] for r in memory_server.query_temporal_memory(entity="FPT", active_only=False)}
    assert attrs == {"real"}
    assert {c.attribute for c in result["rejected_claims"]} == {"fabricated"}


# ------------------------------------------------------------------ committer / distiller


def test_committer_resolves_date_from_chunk_and_defaults_to_session_date(
    isolated_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tools, "get_chunk_by_id", _fetch)
    no_date_in_claim = _claim("c1", attr="from_chunk").model_copy(update={"valid_from": None})
    undated = _claim("undated", attr="undated").model_copy(update={"valid_from": None})

    report = MemoryCommitter().commit([no_date_in_claim, undated])

    assert len(report.committed_ids) == 2
    assert report.defaulted_date == 1
    rec = memory_server.query_temporal_memory(entity="FPT", attribute="from_chunk")[0]
    assert rec["valid_from"] == "2025-06-01"
    today = datetime.now(UTC).strftime("%Y-%m-%d")
    assert memory_server.query_temporal_memory(entity="FPT", attribute="undated")[0]["valid_from"] == today


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("2017", "2017-01-01"), ("2024-06", "2024-06-01"), ("2024-06-15", "2024-06-15"), ("2024-06-15T10:00Z", "2024-06-15"), ("n/a", None), (None, None)],
)
def test_committer_normalises_partial_dates(raw: str | None, expected: str | None) -> None:
    assert MemoryCommitter._iso_date(raw) == expected


def test_committing_newer_value_supersedes_older(isolated_env: Path) -> None:
    old = _claim(attr="capex").model_copy(update={"value": "100M", "valid_from": "2024-01-01"})
    new = _claim(attr="capex").model_copy(update={"value": "200M", "valid_from": "2025-01-01"})
    MemoryCommitter().commit([old])
    MemoryCommitter().commit([new])

    history = memory_server.query_temporal_memory(entity="FPT", attribute="capex", active_only=False)
    by_value = {r["value"]: r for r in history}
    assert by_value["100M"]["status"] == "SUPERSEDED" and by_value["100M"]["valid_to"] == "2025-01-01"
    assert by_value["200M"]["status"] == "ACTIVE"


def _finished_state(**over: Any) -> HarnessState:
    base: dict[str, Any] = {
        "user_query": "Compare FPT AI capex in 2024 and 2025",
        "sub_queries": [SubQueryTask(sub_query_id="sq_1", query_text="FPT capex 2024", completed=True)],
        "verified_claims": [_claim()],
        "final_report": "report",
        "iteration_count": 2,
        "session_id": "s1",
    }
    base.update(over)
    return HarnessState(**base)


def test_distiller_saves_rule_for_successful_session(isolated_env: Path) -> None:
    result = SessionDistiller(use_llm=False).distill(_finished_state(), new_verified=1)

    assert result is not None and result.rule is not None
    rules = memory_server.get_procedural_rules(query="FPT AI capex")
    assert rules and "retry" in rules[0]["strategy_instruction"]
    episodes = memory_server.get_episodic_store().list_episodes(session_id="s1")
    assert episodes and episodes[0].success is True


def test_distiller_does_not_learn_from_failed_session(isolated_env: Path) -> None:
    result = SessionDistiller(use_llm=False).distill(_finished_state(verified_claims=[]), new_verified=0)

    assert result is not None and result.rule is None
    assert memory_server.get_procedural_rules(query="FPT AI capex") == []
    assert memory_server.get_episodic_store().list_episodes(session_id="s1")[0].success is False


def test_distiller_same_topic_updates_one_rule(isolated_env: Path) -> None:
    distiller = SessionDistiller(use_llm=False)
    distiller.distill(_finished_state(), new_verified=1)
    distiller.distill(_finished_state(iteration_count=1), new_verified=1)

    assert len(memory_server.get_procedural_rules(query="FPT AI capex")) == 1


# ------------------------------------------------------------------ fail-closed judge (H5)


def test_judge_enabled_without_chunk_fetcher_rejects_instead_of_trusting_self_score() -> None:
    gate = VerificationGate(use_llm=True, chunk_fetcher=None)
    verified, rejected = gate.verify_cards([_card(_claim(score=0.99))])
    assert verified == [] and len(rejected) == 1


def test_judge_enabled_with_empty_source_text_rejects() -> None:
    gate = VerificationGate(use_llm=True, chunk_fetcher=lambda cid: {"chunk_id": cid, "content": ""})
    verified, rejected = gate.verify_cards([_card(_claim(score=0.99))])
    assert verified == [] and len(rejected) == 1


# ------------------------------------------------------------------ only grounded evidence in report (H1)


def test_report_excludes_summaries_of_cards_without_verified_claims(
    isolated_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def execute(self: IsolatedSubAgentWorker, task: SubQueryTask, raw_chunks: Any = None):
        if task.sub_query_id == "sq_1":
            card = _card(_claim("c1", attr="real"), sq="sq_1")
            return card.model_copy(update={"summary": "GROUNDED SUMMARY"})
        card = _card(_claim("ghost", attr="fake"), sq=task.sub_query_id)
        return card.model_copy(update={"summary": "HALLUCINATED SUMMARY"})

    monkeypatch.setattr(IsolatedSubAgentWorker, "execute_isolated", execute)
    monkeypatch.setattr(tools, "get_chunk_by_id", _fetch)
    graph = build_harness_graph(use_llm=False).compile()

    report = graph.invoke(HarnessState(user_query="Compare FPT AI capex in 2024 and 2025"))[
        "final_report"
    ]

    assert "GROUNDED SUMMARY" in report
    assert "HALLUCINATED SUMMARY" not in report


def test_degraded_summaries_never_reach_report(isolated_env: Path) -> None:
    report = build_harness_graph(use_llm=False).compile().invoke(
        HarnessState(user_query="FPT AI capex investment 2024 and 2025")
    )["final_report"]
    assert "[DEGRADED heuristic]" not in report
    assert "No verified evidence" in report


# ------------------------------------------------------------------ undated corpus keeps learning (H2)


def test_session_over_undated_chunks_still_commits_and_learns(
    isolated_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    undated_chunk = {"chunk_id": "wiki1", "content": "Transformers use attention.", "published_date": None}

    def execute(self: IsolatedSubAgentWorker, task: SubQueryTask, raw_chunks: Any = None):
        claim = EvidenceClaim(
            entity="Transformer",
            attribute=f"mechanism_{task.sub_query_id}",
            value="attention",
            source_chunk_id="wiki1",
            valid_from=None,
            confidence_score=0.95,
        )
        return StructuredEvidenceCard(
            sub_query_id=task.sub_query_id,
            sub_query=task.query_text,
            summary="s",
            claims=[claim],
            retrieved_chunk_ids=["wiki1"],
        )

    monkeypatch.setattr(IsolatedSubAgentWorker, "execute_isolated", execute)
    monkeypatch.setattr(tools, "get_chunk_by_id", lambda cid: undated_chunk if cid == "wiki1" else None)
    graph = build_harness_graph(use_llm=False).compile()

    result = graph.invoke(HarnessState(user_query="Explain Transformer attention and Transformer layers"))

    assert result["committed_memory_ids"]
    assert memory_server.get_procedural_rules(query="Transformer attention")


# ------------------------------------------------------------------ 3-session temporal scenario (H3)


def _run_session(monkeypatch: pytest.MonkeyPatch, query: str, claim: EvidenceClaim | None, sid: str):
    def execute(self: IsolatedSubAgentWorker, task: SubQueryTask, raw_chunks: Any = None):
        claims = [claim] if claim is not None else []
        return StructuredEvidenceCard(
            sub_query_id=task.sub_query_id,
            sub_query=task.query_text,
            summary="s",
            claims=claims,
            retrieved_chunk_ids=[c.source_chunk_id for c in claims],
            degraded=claim is None,
        )

    monkeypatch.setattr(IsolatedSubAgentWorker, "execute_isolated", execute)
    return build_harness_graph(use_llm=False).compile().invoke(HarnessState(user_query=query, session_id=sid))


def test_three_session_temporal_chain_exposes_history_to_the_planner(
    isolated_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    chunks = {
        "doc_fpt_2024_q1_p05": {"chunk_id": "doc_fpt_2024_q1_p05", "content": "100M USD in 2024", "published_date": "2024-03-01"},
        "doc_fpt_2025_q2_p14": {"chunk_id": "doc_fpt_2025_q2_p14", "content": "200M USD in 2025", "published_date": "2025-06-01"},
    }
    monkeypatch.setattr(tools, "get_chunk_by_id", lambda cid: chunks.get(cid))

    def fact(value: str, chunk: str, date: str) -> EvidenceClaim:
        return EvidenceClaim(entity="FPT", attribute="AI_Capex", value=value, source_chunk_id=chunk, valid_from=date, confidence_score=0.95)

    _run_session(monkeypatch, "Report FPT AI Capex for 2024", fact("100M USD", "doc_fpt_2024_q1_p05", "2024-03-01"), "s1")
    history = memory_server.query_temporal_memory(entity="FPT", attribute="AI_Capex", active_only=False)
    assert [(r["value"], r["status"]) for r in history] == [("100M USD", "ACTIVE")]

    _run_session(monkeypatch, "Report FPT AI Capex for 2025", fact("200M USD", "doc_fpt_2025_q2_p14", "2025-06-01"), "s2")
    history = {r["value"]: r for r in memory_server.query_temporal_memory(entity="FPT", attribute="AI_Capex", active_only=False)}
    assert history["100M USD"]["status"] == "SUPERSEDED" and history["100M USD"]["valid_to"] == "2025-06-01"
    assert history["200M USD"]["status"] == "ACTIVE"

    # Session 3: the comparison question must see BOTH the SUPERSEDED and the ACTIVE fact.
    result = _run_session(monkeypatch, "Compare FPT AI Capex trend between 2024 and 2025", None, "s3")
    seen = {c.value for c in result["verified_claims"]}
    assert {"100M USD", "200M USD"} <= seen
    assert "SUPERSEDED" in result["scratchpad"] and "ACTIVE" in result["scratchpad"]
    assert "(valid_from=2024-03-01)" in result["final_report"]
    assert "(valid_from=2025-06-01)" in result["final_report"]
    s3_episodes = memory_server.get_episodic_store().list_episodes(session_id="s3")
    assert s3_episodes and s3_episodes[0].success is True


def test_non_historical_question_only_sees_active_facts(isolated_env: Path) -> None:
    from src.harness.planner import QueryPlanner

    MemoryCommitter().commit([_claim(attr="capex").model_copy(update={"value": "100M", "valid_from": "2024-01-01"})])
    MemoryCommitter().commit([_claim(attr="capex").model_copy(update={"value": "200M", "valid_from": "2025-01-01"})])

    planner = QueryPlanner(use_llm=False)
    assert not planner.is_historical_query("What is FPT capex now")
    assert planner.is_historical_query("How did FPT capex change")
    assert {f["value"] for f in planner.lookup_temporal_memory("What is FPT capex now")} == {"200M"}


# ------------------------------------------------------------------ semantic attribute matching (H4)


def _store(threshold: float = 0.80):
    from src.memory.embeddings import HashingEmbedder
    from src.memory.temporal_store import TemporalSemanticStore

    return TemporalSemanticStore(
        db_path=":memory:", embedder=HashingEmbedder(dim=256), attribute_similarity_threshold=threshold
    )


def _fact(attr: str, value: str, date: str, mid: str):
    from src.schemas.memory import TemporalFactRecord

    return TemporalFactRecord(
        memory_id=mid, entity="FPT", attribute=attr, value=value, valid_from=date,
        source_chunk_id="c", confidence_score=0.9,
    )


def test_paraphrased_attribute_supersedes_older_fact() -> None:
    store = _store()
    store.commit_fact(_fact("AI_Capex", "200M", "2025-06-01", "old"))
    store.commit_fact(_fact("AI_Infrastructure_Capex", "300M", "2026-01-01", "new"))

    assert store.get_fact_by_id("old").status.value == "SUPERSEDED"
    assert store.get_fact_by_id("old").valid_to == "2026-01-01"
    assert store.get_fact_by_id("new").status.value == "ACTIVE"


def test_unrelated_attribute_is_not_superseded() -> None:
    store = _store()
    store.commit_fact(_fact("AI_Capex", "200M", "2025-06-01", "capex"))
    store.commit_fact(_fact("Revenue_Growth", "22 percent", "2026-01-01", "rev"))

    assert store.get_fact_by_id("capex").status.value == "ACTIVE"
    assert store.get_fact_by_id("rev").status.value == "ACTIVE"


def test_period_specific_attributes_are_independent_facts() -> None:
    store = _store(threshold=0.5)  # even a permissive threshold must not merge different years
    store.commit_fact(_fact("AI_Capex_2024", "100M", "2024-12-31", "y24"))
    store.commit_fact(_fact("AI_Capex_2025", "200M", "2025-12-31", "y25"))

    assert store.get_fact_by_id("y24").status.value == "ACTIVE"
    assert store.get_fact_by_id("y25").status.value == "ACTIVE"


# ------------------------------------------------------------------ distiller / planner polish (M1-M5)


def test_distiller_learns_from_lowercase_query(isolated_env: Path) -> None:
    state = _finished_state(user_query="compare fpt ai capex in 2024 and 2025")
    result = SessionDistiller(use_llm=False).distill(state, new_verified=1)
    assert result is not None and result.rule is not None
    assert "fpt" in result.rule["domain_pattern"]


def test_loading_a_rule_increments_its_usage_count(isolated_env: Path) -> None:
    from src.harness.compactor import ContextBudgetController

    SessionDistiller(use_llm=False).distill(_finished_state(), new_verified=1)
    before = memory_server.get_episodic_store().list_procedural_rules()[0].usage_count

    ContextBudgetController(use_llm=False).compact_state(HarnessState(user_query="FPT AI capex 2024"))

    assert memory_server.get_episodic_store().list_procedural_rules()[0].usage_count == before + 1


def test_planner_retry_prompt_asks_only_for_the_failed_subqueries(
    isolated_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.harness.planner import PlanDecompositionSchema, PlannedSubQueryItem, QueryPlanner

    captured: dict[str, str] = {}

    def fake(prompt: str, *a: Any, **k: Any) -> LLMResult:
        captured["prompt"] = prompt
        plan = PlanDecompositionSchema(
            reasoning="r",
            sub_queries=[PlannedSubQueryItem(query_text=f"q{i}") for i in range(4)],
        )
        return LLMResult(plan, 1, 1, "fake")

    monkeypatch.setattr("src.harness.planner.generate_structured", fake)
    state = HarnessState(
        user_query="Compare A and B",
        iteration_count=1,
        verification_feedback=["failed sub-query one"],
    )
    out = QueryPlanner(use_llm=True).plan(state)

    assert "exactly 1 reformulated" in captured["prompt"]
    assert "2 to 4" not in captured["prompt"]
    assert len([t for t in out["sub_queries"] if not t.completed]) == 1


def test_planner_does_not_repeat_memory_hits_on_retry(isolated_env: Path) -> None:
    from src.harness.planner import QueryPlanner

    MemoryCommitter().commit([_claim(attr="capex")])
    planner = QueryPlanner(use_llm=False)
    first = planner.plan(HarnessState(user_query="What is FPT capex"))
    assert first["scratchpad"].count("Memory Hits:") == 1

    retry_state = HarnessState(
        user_query="What is FPT capex",
        iteration_count=1,
        scratchpad=first["scratchpad"],
        sub_queries=first["sub_queries"],
        verification_feedback=["FPT capex?"],
    )
    second = planner.plan(retry_state)
    assert second["scratchpad"].count("Memory Hits:") == 1


def _rule_draft(pattern: str = "fpt_capex") -> Any:
    from src.harness.distiller import _RuleDraft

    return _RuleDraft(domain_pattern=pattern, strategy_instruction="Search each year separately.")


def test_distiller_uses_llm_rule_when_available(isolated_env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "src.harness.distiller.generate_structured", lambda *a, **k: LLMResult(_rule_draft(), 5, 5, "fake")
    )
    result = SessionDistiller(use_llm=True).distill(_finished_state(), new_verified=1)

    assert result is not None and result.rule["strategy_instruction"] == "Search each year separately."


def test_distiller_falls_back_to_heuristic_when_llm_fails(isolated_env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*a: Any, **k: Any) -> Any:
        raise LLMGatewayError("503")

    monkeypatch.setattr("src.harness.distiller.generate_structured", boom)
    result = SessionDistiller(use_llm=True).distill(_finished_state(), new_verified=1)

    assert result is not None and result.rule is not None
    assert "focused sub-queries" in result.rule["strategy_instruction"]
