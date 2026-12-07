"""Phase 4 Test Suite: Telemetry, Langfuse Tracing Helpers, Datasets A/B, Baselines, and 3D Eval."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scripts.run_benchmarks import export_summary_csv, generate_benchmark_charts
from src.baselines import run_baseline_rag, run_baseline_react, run_proposed_harness
from src.baselines.react_baseline import ReActDecisionSchema
from src.harness import tools
from src.harness.llm import LLMResult
from src.harness.verifier import ClaimJudgement, JudgementBatch, VerificationGate
from src.observability.evaluator import (
    aggregate_benchmark_metrics,
    evaluate_multihop_item,
    evaluate_temporal_turn,
)
from src.observability.telemetry import (
    collect_run_telemetry,
    record_llm_call,
    record_tool_event,
    time_node_execution,
)
from src.observability.tracing import _sanitize_propagated_metadata
from src.schemas.evidence import EvidenceClaim, StructuredEvidenceCard

ROOT = Path(__file__).resolve().parent.parent


def test_run_telemetry_thread_safe_accumulation() -> None:
    """Parallel worker threads aggregate LLM tokens, tool calls, and node timings accurately."""

    def worker(idx: int) -> None:
        with time_node_execution("subagent_worker"):
            record_tool_event("retrieval")
            record_llm_call(
                model="gemini-3.8-flash",
                input_tokens=100 + idx,
                output_tokens=50,
                latency_ms=12.5,
                operation=f"worker_{idx}",
            )

    with collect_run_telemetry(system_name="proposed_harness", session_id="s_test") as collector:
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(worker, range(4)))
        record_tool_event("memory_read")
        record_tool_event("memory_write")

    snap = collector.snapshot()
    assert snap.llm_calls_count == 4
    assert snap.total_input_tokens == (100 + 101 + 102 + 103)
    assert snap.total_output_tokens == 200
    assert snap.total_tokens == 606
    assert snap.retrieval_calls == 4
    assert snap.memory_reads == 1
    assert snap.memory_writes == 1
    assert snap.steps_count == 4
    assert snap.end_to_end_latency_ms >= 0.0
    assert "subagent_worker" in snap.node_latencies_ms


def test_propagated_metadata_truncates_long_strings() -> None:
    """Langfuse v5 OTel baggage requires metadata strings under 200 characters."""
    long_query = "Compare " + ("A" * 260)
    cleaned = _sanitize_propagated_metadata({"query": long_query, "empty": None, "step": 3})
    assert "empty" not in cleaned
    assert cleaned["step"] == "3"
    assert len(cleaned["query"]) <= 190
    assert cleaned["query"].endswith("...")


def test_benchmark_datasets_a_and_b_integrity() -> None:
    """Verify Dataset A (50 multi-hop items) and Dataset B (10 temporal chains) match corpus."""
    corpus_ids: set[str] = set()
    for jf in (ROOT / "data/corpus").glob("*.jsonl"):
        for line in jf.read_text(encoding="utf-8").splitlines():
            if line.strip():
                corpus_ids.add(json.loads(line)["chunk_id"])

    ds_a = json.loads((ROOT / "data/benchmarks/dataset_a_multihop_qa.json").read_text("utf-8"))
    assert len(ds_a) == 50
    for item in ds_a:
        assert item["type"] in ("multi-hop", "cross-doc")
        assert len(item["gold_chunk_ids"]) >= 1
        for cid in item["gold_chunk_ids"]:
            assert cid in corpus_ids, f"Missing gold chunk {cid} in corpus"

    ds_b = json.loads((ROOT / "data/benchmarks/dataset_b_temporal_chains.json").read_text("utf-8"))
    assert len(ds_b) == 10
    total_turns = sum(len(c["turns"]) for c in ds_b)
    assert 30 <= total_turns <= 50
    assert len(ds_b[-1]["turns"]) == 10  # 10-turn extended Context Rot chain
    for chain in ds_b:
        for turn in chain["turns"]:
            for cid in turn["gold_chunk_ids"]:
                assert cid in corpus_ids, f"Missing temporal chunk {cid} in corpus"


def test_three_systems_comparison_and_chart_generation(
    isolated_env: Path, tmp_path: Path
) -> None:
    """Run all 3 systems offline in isolated_env, score 3D metrics, and render PNG charts."""
    query = "Compare FPT_Corporation AI CapEx in 2024 and 2025"

    out_rag = run_baseline_rag(query, session_id="t_rag", top_k=3, use_llm=False)
    out_react, history = run_baseline_react(
        query, session_id="t_react", top_k=3, max_steps=2, use_llm=False
    )
    out_harness = run_proposed_harness(
        query, session_id="t_harness", top_k_per_subquery=3, use_llm=False
    )

    assert out_rag.final_report
    assert out_react.final_report
    assert out_harness.final_report
    assert out_rag.telemetry.retrieval_calls == 1
    assert out_react.telemetry.retrieval_calls >= 1
    assert out_harness.telemetry.retrieval_calls >= 1

    # Multi-turn carryover bloats Standard ReAct's Working Memory compared to Proposed Harness
    out_react_t2, _ = run_baseline_react(
        "What is the latest FPT_Corporation CapEx?",
        session_id="t_react",
        prior_messages=history,
        top_k=3,
        max_steps=2,
        use_llm=False,
    )
    out_harness_t2 = run_proposed_harness(
        "What is the latest FPT_Corporation CapEx?",
        session_id="t_harness",
        top_k_per_subquery=3,
        use_llm=False,
    )
    assert out_react_t2.working_memory_tokens > out_harness_t2.working_memory_tokens

    sample_item = {
        "id": "mh_test",
        "question": query,
        "expected_answer": "FPT_Corporation invested in AI infrastructure in 2024 and 2025.",
        "entities": ["FPT_Corporation"],
        "gold_chunk_ids": out_rag.retrieved_chunk_ids[:1],
    }
    mh_by_sys = {
        "baseline_rag": [
            evaluate_multihop_item(
                sample_item, out_rag, tools.get_chunk_by_id, push_langfuse_scores=False
            )
        ],
        "standard_react": [
            evaluate_multihop_item(
                sample_item, out_react, tools.get_chunk_by_id, push_langfuse_scores=False
            )
        ],
        "proposed_harness": [
            evaluate_multihop_item(
                sample_item, out_harness, tools.get_chunk_by_id, push_langfuse_scores=False
            )
        ],
    }

    turn_spec = {
        "turn_index": 2,
        "session_id": "s2",
        "role": "superseding_update_2025",
        "query": "What is the latest FPT_Corporation CapEx?",
        "expected_active_value": "FPT_Corporation",
        "expected_superseded_values": [],
        "gold_chunk_ids": out_rag.retrieved_chunk_ids[:1],
    }
    tp_by_sys = {
        "baseline_rag": [
            evaluate_temporal_turn(
                "c1", turn_spec, out_rag, tools.get_chunk_by_id, push_langfuse_scores=False
            )
        ],
        "standard_react": [
            evaluate_temporal_turn(
                "c1", turn_spec, out_react_t2, tools.get_chunk_by_id, push_langfuse_scores=False
            )
        ],
        "proposed_harness": [
            evaluate_temporal_turn(
                "c1", turn_spec, out_harness_t2, tools.get_chunk_by_id, push_langfuse_scores=False
            )
        ],
    }

    summaries = aggregate_benchmark_metrics(mh_by_sys, tp_by_sys)
    assert summaries["proposed_harness"].working_memory_savings_pct > 0.0

    csv_file = tmp_path / "summary.csv"
    export_summary_csv(summaries, csv_file)
    assert csv_file.exists()

    charts = generate_benchmark_charts(summaries, tp_by_sys, tmp_path / "charts")
    assert len(charts) == 4
    for chart in charts:
        assert chart.exists() and chart.stat().st_size > 1000


def test_verification_gate_batches_multiple_cards_in_single_llm_call(monkeypatch) -> None:
    """Multiple cards are judged in 1 batched LLM call without duplicating chunk text."""
    calls: list[str] = []

    def fake_judge(prompt: str, *a, **k):
        calls.append(prompt)
        batch = JudgementBatch(
            judgements=[
                ClaimJudgement(claim_index=0, entailment_score=0.95),
                ClaimJudgement(claim_index=1, entailment_score=0.92),
            ]
        )
        return LLMResult(batch, 120, 20, "fake-judge")

    monkeypatch.setattr("src.harness.verifier.generate_structured", fake_judge)
    chunks = {
        "c1": {"chunk_id": "c1", "content": "UNIQUE_MARKER_TEXT_ALPHA"},
        "c2": {"chunk_id": "c2", "content": "UNIQUE_MARKER_TEXT_BETA"},
    }
    card1 = StructuredEvidenceCard(
        sub_query_id="sq_1",
        sub_query="q1",
        summary="s1",
        claims=[
            EvidenceClaim(entity="E1", attribute="a1", value="v1", source_chunk_id="c1", confidence_score=0.9),
            EvidenceClaim(entity="E1", attribute="a2", value="v2", source_chunk_id="c1", confidence_score=0.9),
        ],
        retrieved_chunk_ids=["c1"],
    )
    card2 = StructuredEvidenceCard(
        sub_query_id="sq_2",
        sub_query="q2",
        summary="s2",
        claims=[
            EvidenceClaim(entity="E1", attribute="a1", value="v1", source_chunk_id="c1", confidence_score=0.9),
        ],
        retrieved_chunk_ids=["c1", "c2"],
    )

    per_card = VerificationGate(use_llm=True, chunk_fetcher=chunks.get).verify_by_card([card1, card2])
    assert len(calls) == 1
    assert calls[0].count("UNIQUE_MARKER_TEXT_ALPHA") == 1
    assert len(per_card["sq_1"][0]) == 2
    assert len(per_card["sq_2"][0]) == 1


def test_react_baseline_enforces_at_least_one_search_before_finish(
    isolated_env: Path, monkeypatch
) -> None:
    """Standard ReAct cannot answer from parametric memory without retrieving at least once."""

    def premature_finish(*a, **k):
        return LLMResult(
            ReActDecisionSchema(
                thought="I already know this from pre-training.",
                action="finish",
                final_answer="Parametric answer without search.",
            ),
            50,
            20,
            "fake-react",
        )

    monkeypatch.setattr("src.baselines.react_baseline.generate_structured", premature_finish)
    out, _ = run_baseline_react("Explain BERT", top_k=2, max_steps=2, use_llm=True)
    assert out.telemetry.retrieval_calls >= 1
    assert len(out.retrieved_chunk_ids) >= 1


def test_llm_gateway_transient_backoff_recovers_after_429() -> None:
    """When all fallback models hit 429, gateway backs off using server retry hint and recovers."""
    from types import SimpleNamespace

    from src.harness.llm import _invoke_with_fallback

    sleeps: list[float] = []
    call_count = 0

    def create(**kwargs):
        nonlocal call_count
        call_count += 1
        if call_count <= 3:
            raise RuntimeError("Error code: 429 - Rate limit exceeded. Please retry in 22s.")
        return SimpleNamespace(output_text="recovered", usage=SimpleNamespace())

    fake_client = SimpleNamespace(interactions=SimpleNamespace(create=create))
    interaction, used_model = _invoke_with_fallback(
        fake_client,
        "gemini-3.5-flash-lite",
        {"input": "ping"},
        30.0,
        max_backoff_rounds=2,
        backoff_base_seconds=16.0,
        sleep_fn=sleeps.append,
    )
    assert interaction.output_text == "recovered"
    assert used_model == "gemini-3.5-flash-lite"
    assert len(sleeps) == 1
    assert sleeps[0] >= 23.0


def test_symmetric_working_context_budget_evicts_react_history_while_harness_retains_memory(
    isolated_env: Path,
) -> None:
    """Under a shared Working Context budget, ReAct drops early turns FIFO while Harness retains Tier-2 memory."""
    shared_budget = 1024

    # Seed an early Session-1 verified fact into Temporal Semantic Memory (simulating Harness Session 1)
    tools.commit_temporal_memory(
        entity="FPT_Corporation",
        attribute="ai_capex",
        value="EARLY_TURN1_BASELINE_100M_USD",
        valid_from="2024-03-01",
        source_chunk_id="doc_fpt_01",
        confidence_score=0.95,
    )

    # Seed Standard ReAct's Turn-1 message with the same early marker, then run 4 follow-up turns
    react_history = [
        {"role": "user", "content": "USER QUESTION: Session 1 FPT_Corporation AI CapEx"},
        {"role": "assistant", "content": "Session 1 finding: EARLY_TURN1_BASELINE_100M_USD."},
    ]
    for idx in range(2, 6):
        out_react, react_history = run_baseline_react(
            f"Follow-up session {idx} query on transformer attention and dense vector indexing",
            session_id="sym_budget_react",
            prior_messages=react_history,
            top_k=3,
            max_steps=2,
            context_budget_limit=shared_budget,
            use_llm=False,
        )
        assert out_react.working_memory_tokens <= shared_budget

    # Standard ReAct's FIFO window evicted the Turn-1 marker once follow-up turns exceeded 1024 tokens
    joined_react = "\n".join(m["content"] for m in react_history)
    assert "EARLY_TURN1_BASELINE_100M_USD" not in joined_react

    # Proposed Harness under the identical 1024-token budget retains the Turn-1 fact via Temporal Memory
    out_harness = run_proposed_harness(
        "Compare FPT_Corporation AI CapEx between 2024 and 2025",
        session_id="sym_budget_harness",
        top_k_per_subquery=3,
        token_budget_limit=shared_budget,
        use_llm=False,
    )
    assert out_harness.working_memory_tokens <= shared_budget
    assert "EARLY_TURN1_BASELINE_100M_USD" in out_harness.final_report


def test_normalize_financial_markdown_cleans_latex_and_preserves_currency() -> None:
    """Stray LaTeX commands convert to clean Markdown while '$...' currency remains intact."""
    from src.harness.graph import normalize_financial_markdown

    raw = (
        "3M reported $15,754 million in current assets and $5,280 million in inventories.\n"
        "$$\\text{Quick Ratio} = \\frac{15,754 - 5,280}{10,936} \\approx 0.96$$\n"
        "Verizon cash stood at \\$2,605 million (\\text{FY2022})."
    )
    cleaned = normalize_financial_markdown(raw)
    assert "$$" not in cleaned
    assert "\\frac" not in cleaned
    assert "\\text" not in cleaned
    assert "(15,754 - 5,280) / (10,936)" in cleaned
    assert "$15,754 million in current assets and $5,280 million" in cleaned
    assert "$2,605 million" in cleaned




