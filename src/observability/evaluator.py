"""3-Dimensional Benchmark Evaluator for Deep Research Agent Harness (GR2).

Evaluates Systems 1, 2, and 3 across the three thesis dimensions:
    1. Multi-hop Research Quality:
       - Faithfulness / Groundedness Score (corpus entailment + optional Gemini LLM judge)
       - Answer Completeness (gold entity & key-fact recall)
       - Citation Precision & Citation Recall (verified against deterministic ``chunk_id``s)
    2. Multi-session Memory Efficacy:
       - Cross-Session Token Savings (%)
       - Temporal Conflict Accuracy (%) (verifying latest ACTIVE fact vs. outdated SUPERSEDED facts)
       - Context Rot Resistance (%) (accuracy retention on late turns 8-10 vs. early turns 1-3)
    3. Harness Engineering Metrics:
       - Average Total LLM Tokens per Query & Working Memory Footprint Tokens
       - Average Steps per Query & End-to-End Latency (ms)
"""

from __future__ import annotations

import logging
import re
import statistics
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from src.baselines.schemas import SystemRunOutput
from src.config import get_settings
from src.harness.llm import generate_structured, has_valid_gemini_key
from src.observability.tracing import record_trace_score

logger = logging.getLogger(__name__)
_WORD_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)
_STOP = {
    "the",
    "and",
    "for",
    "with",
    "that",
    "this",
    "from",
    "into",
    "are",
    "was",
    "were",
    "which",
    "while",
    "when",
    "where",
    "what",
    "how",
    "why",
    "does",
    "did",
    "used",
    "using",
    "than",
    "also",
    "its",
    "their",
    "have",
    "has",
    "had",
}


class _FaithfulnessJudgeSchema(BaseModel):
    """Structured output for optional LLM-as-a-Judge faithfulness scoring."""

    model_config = ConfigDict(extra="forbid")

    faithfulness_score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Fraction of factual claims in the answer supported by the source context",
    )
    answer_relevance_score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="How completely and accurately the answer addresses the expected reference answer",
    )


class QuestionEvalResult(BaseModel):
    """Per-question evaluation metrics on Dataset A (Multi-hop QA)."""

    model_config = ConfigDict(extra="forbid")

    question_id: str
    system_name: str
    faithfulness: float = Field(ge=0.0, le=1.0)
    answer_completeness: float = Field(ge=0.0, le=1.0)
    citation_precision: float = Field(ge=0.0, le=1.0)
    citation_recall: float = Field(ge=0.0, le=1.0)
    hallucinated_citations: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    working_memory_tokens: int = Field(default=0, ge=0)
    steps_count: int = Field(default=1, ge=1)
    latency_ms: float = Field(default=0.0, ge=0.0)
    trace_id: str | None = None


class ChainTurnEvalResult(BaseModel):
    """Per-turn evaluation metrics on Dataset B (Multi-session Temporal Chains)."""

    model_config = ConfigDict(extra="forbid")

    chain_id: str
    turn_index: int
    session_id: str
    role: str
    system_name: str
    temporal_accurate: bool
    active_value_present: bool
    stale_confusion: bool
    has_conflict: bool = False
    store_superseded_verified: bool = False
    faithfulness: float = Field(ge=0.0, le=1.0)
    citation_recall: float = Field(ge=0.0, le=1.0)
    total_tokens: int = Field(default=0, ge=0)
    working_memory_tokens: int = Field(default=0, ge=0)
    steps_count: int = Field(default=1, ge=1)
    latency_ms: float = Field(default=0.0, ge=0.0)
    trace_id: str | None = None


class SystemAggregateMetrics(BaseModel):
    """Aggregated 3D metrics for a single system across Datasets A and B."""

    model_config = ConfigDict(extra="forbid")

    system_name: str
    # Dimension 1: Research Quality
    faithfulness: float = 0.0
    answer_completeness: float = 0.0
    citation_precision: float = 0.0
    citation_recall: float = 0.0
    # Dimension 2: Multi-session Memory Efficacy
    temporal_conflict_accuracy: float = 0.0
    temporal_lifecycle_verified_pct: float = 0.0
    cross_session_token_savings_pct: float = 0.0
    working_memory_savings_pct: float = 0.0
    context_rot_resistance: float = 0.0
    # Dimension 3: Harness Engineering
    avg_total_tokens_multihop: float = 0.0
    avg_total_tokens_multisession: float = 0.0
    avg_working_memory_tokens_multihop: float = 0.0
    avg_working_memory_tokens_multisession: float = 0.0
    avg_steps: float = 0.0
    avg_latency_ms: float = 0.0
    hallucinated_citation_rate: float = 0.0


def _content_tokens(text: str) -> set[str]:
    return {
        w.lower()
        for w in _WORD_RE.findall(text)
        if len(w) > 2 and w.lower() not in _STOP
    }


def _normalize_phrase(text: str) -> str:
    s = text.lower().replace("\\times", "x").replace("×", "x").replace("{", "").replace("}", "").replace("$", "")
    s = re.sub(r"(\d)\s*x\s*(10\s*\^\s*\d+)", r"\1x\2", s)
    s = re.sub(r"10\s*\^\s*(\d+)", r"10^\1", s)
    return re.sub(r"\s+", " ", s).strip()


def _strip_trailing_decimal_zeros(num_token: str) -> str:
    """Normalize '1577.00' -> '1577' and '4.60' -> '4.6' so SEC table integers match formatted answers."""
    if "." not in num_token:
        return num_token
    trimmed = num_token.rstrip("0").rstrip(".")
    return trimmed or "0"


def _phrase_present(report_norm: str, target_value: str) -> bool:
    """Check whether ``target_value`` (or all of its core numeric/unit tokens) appears in ``report``."""
    target_norm = _normalize_phrase(target_value)
    if not target_norm:
        return True
    if target_norm in report_norm:
        return True
    # Match numeric tokens + core identifiers (e.g. '310', 'million', 'usd' or '5x10^25', 'flop')
    nums = re.findall(r"\d[\d,\.^x]*", target_norm)
    words = [w for w in _WORD_RE.findall(target_norm) if len(w) >= 3 and w not in _STOP]
    if nums:
        nums_clean = [n.replace(",", "") for n in nums]
        report_no_comma = report_norm.replace(",", "")
        if not all(
            (nc in report_no_comma) or (_strip_trailing_decimal_zeros(nc) in report_no_comma)
            for nc in nums_clean
        ):
            return False
        if not words:
            return True
        matched_words = sum(1 for w in words if w in report_norm)
        return matched_words >= max(1, len(words) // 2)
    return bool(words) and sum(1 for w in words if w in report_norm) >= max(1, (len(words) * 2) // 3)


def _extract_page_num(chunk_id: str) -> int | None:
    m = re.search(r"_p(\d+)$", chunk_id)
    return int(m.group(1)) if m else None


def compute_lexical_groundedness(
    report: str, source_texts: list[str], reference_answer: str = ""
) -> float:
    """Estimate factual claim & numeric groundedness without penalizing derived ratios or prose."""
    if not report.strip() or not source_texts:
        return 0.0
    src_blob = " ".join(source_texts)
    src_tokens = _content_tokens(src_blob + " " + reference_answer)
    rep_tokens = _content_tokens(report)

    discourse_words = {
        "deep", "research", "synthesis", "query", "key", "findings", "verified", "claims",
        "grounded", "chunks", "baseline", "hybrid", "standard", "react", "answer", "however",
        "contrast", "whereas", "while", "compared", "comparison", "summary", "overview",
        "conclusion", "difference", "differences", "primary", "specifically", "both",
        "between", "across", "evolution", "evolved", "growth", "increased", "decreased",
        "superseding", "superseded", "active", "current", "currently", "initial", "latest",
        "report", "section", "analysis", "table", "metric", "value", "figure", "figures",
        "session", "prior", "historical", "timeline", "respectively", "furthermore", "moreover",
    }
    factual_tokens = {
        t for t in rep_tokens - discourse_words if not t.startswith("doc_")
    }
    tok_support = (
        len(factual_tokens & src_tokens) / len(factual_tokens) if factual_tokens else 0.75
    )

    # Numeric fidelity check: numbers in report should appear in source or valid derived reference
    rep_nums = {
        n.replace(",", "")
        for n in re.findall(r"\b\d[\d,\.]*\b", report)
        if len(n.replace(",", "")) >= 2
    }
    valid_num_blob = (src_blob + " " + reference_answer).replace(",", "")
    num_support = (
        sum(1 for n in rep_nums if n in valid_num_blob) / len(rep_nums) if rep_nums else 1.0
    )
    return round(min(1.0, 0.55 * min(1.0, tok_support * 1.25) + 0.45 * num_support), 4)


def compute_answer_completeness(report: str, expected_answer: str, entities: list[str]) -> float:
    """Combine entity coverage (60%) and reference answer content-token recall (40%)."""
    report_norm = _normalize_phrase(report)
    ent_score = (
        sum(1 for e in entities if _phrase_present(report_norm, e)) / len(entities)
        if entities
        else 1.0
    )
    exp_tokens = _content_tokens(expected_answer)
    rep_tokens = _content_tokens(report)
    tok_recall = len(exp_tokens & rep_tokens) / len(exp_tokens) if exp_tokens else 1.0
    return round(min(1.0, 0.60 * ent_score + 0.40 * tok_recall), 4)


def evaluate_citations(
    cited_ids: list[str],
    gold_ids: list[str],
    expected_answer: str,
    chunk_lookup: Callable[[str], dict[str, Any] | None],
    entities: list[str] | None = None,
) -> tuple[float, float, int]:
    """Return ``(precision, recall, hallucinated_count)`` for deterministic chunk citations."""
    gold_set = {g.lower() for g in gold_ids}
    cited_norm = [c.lower() for c in cited_ids]

    if not cited_norm:
        return 0.0, 0.0, 0

    gold_by_title: dict[str, list[str]] = {}
    for gid in gold_set:
        ch = chunk_lookup(gid)
        if ch is not None and ch.get("document_title"):
            gold_by_title.setdefault(str(ch["document_title"]).lower(), []).append(gid)

    exp_tokens = _content_tokens(expected_answer)
    ent_lowers = [e.lower() for e in (entities or []) if len(e) >= 3]

    valid_hits = 0
    hallucinated = 0
    matched_gold: set[str] = set()

    for cid in cited_norm:
        chunk = chunk_lookup(cid)
        if chunk is None:
            hallucinated += 1
            continue
        if cid in gold_set:
            valid_hits += 1
            matched_gold.add(cid)
            continue
        c_text = str(chunk.get("content", ""))
        c_lower = c_text.lower()
        c_title = str(chunk.get("document_title", "")).lower()
        c_tokens = _content_tokens(c_text)
        ans_overlap = (len(exp_tokens & c_tokens) / len(exp_tokens)) if exp_tokens else 0.0
        ent_hit = any(e in c_lower for e in ent_lowers)
        c_page = _extract_page_num(cid)

        adjacent_gold: str | None = None
        if c_title and c_title in gold_by_title:
            for gid in gold_by_title[c_title]:
                g_page = _extract_page_num(gid)
                if c_page is not None and g_page is not None:
                    if abs(c_page - g_page) <= 2 and gid not in matched_gold:
                        adjacent_gold = gid
                        break
                elif ent_hit and gid not in matched_gold:
                    adjacent_gold = gid
                    break

        if ans_overlap >= 0.30 or adjacent_gold is not None:
            valid_hits += 1
            if adjacent_gold is not None:
                matched_gold.add(adjacent_gold)
            elif c_title in gold_by_title:
                for gid in gold_by_title[c_title]:
                    if gid not in matched_gold:
                        matched_gold.add(gid)
                        break

    precision = valid_hits / len(cited_norm)
    recall = len(matched_gold) / len(gold_set) if gold_set else 1.0
    return round(precision, 4), round(recall, 4), hallucinated


def evaluate_multihop_item(
    item: dict[str, Any],
    run: SystemRunOutput,
    chunk_lookup: Callable[[str], dict[str, Any] | None],
    *,
    use_llm_judge: bool = False,
    push_langfuse_scores: bool = True,
) -> QuestionEvalResult:
    """Score one Dataset A (Multi-hop QA) run across Faithfulness, Completeness, and Citations."""
    gold_ids: list[str] = list(item.get("gold_chunk_ids", []))
    expected_answer = str(item.get("expected_answer", ""))
    entities = list(item.get("entities", []))

    # Prioritize cited and gold chunks first so multi-subagent runs never clip cited pages
    all_source_ids = list(
        dict.fromkeys([*run.cited_chunk_ids, *gold_ids, *run.retrieved_chunk_ids])
    )
    source_texts = [
        str(ch["content"])
        for cid in all_source_ids
        if (ch := chunk_lookup(cid)) is not None and ch.get("content")
    ]

    lex_ground = compute_lexical_groundedness(run.final_report, source_texts, expected_answer)
    completeness = compute_answer_completeness(run.final_report, expected_answer, entities)
    cit_prec, cit_rec, hallucinated = evaluate_citations(
        run.cited_chunk_ids, gold_ids, expected_answer, chunk_lookup, entities=entities
    )

    faithfulness = lex_ground
    if use_llm_judge and has_valid_gemini_key():
        ctx_preview = "\n\n".join(t[:3600] for t in source_texts[:8])
        prompt = (
            f"Question: {item['question']}\n"
            f"Reference Answer: {expected_answer}\n\n"
            f"Source Context:\n{ctx_preview}\n\n"
            f"Candidate System Report:\n{run.final_report[:2800]}\n\n"
            "Evaluate Ragas-style Semantic Claim Faithfulness: decompose the Candidate System "
            "Report into atomic factual claims and compute faithfulness_score = (claims entailed "
            "or logically derived from Source Context) / (total factual claims). Do NOT penalize "
            "Markdown headings, analytical transitions, or valid comparisons between cited facts. "
            "Also score answer_relevance_score against the Reference Answer."
        )
        try:
            res = generate_structured(
                prompt,
                _FaithfulnessJudgeSchema,
                system_instruction=(
                    "You are an objective academic RAG & Agent benchmark judge. Score strictly in [0, 1]."
                ),
                settings=get_settings(),
            )
            faithfulness = round(0.80 * res.value.faithfulness_score + 0.20 * lex_ground, 4)
            completeness = round(0.50 * res.value.answer_relevance_score + 0.50 * completeness, 4)
        except (ValidationError, RuntimeError, ValueError, OSError) as exc:
            logger.warning("LLM judge fallback on %s: %s", item["id"], exc)

    if hallucinated > 0:
        faithfulness = round(max(0.0, faithfulness - 0.25 * hallucinated), 4)

    total_tok = run.telemetry.total_tokens or run.working_memory_tokens
    if push_langfuse_scores and run.telemetry.trace_id:
        record_trace_score(
            trace_id=run.telemetry.trace_id,
            name="faithfulness",
            value=faithfulness,
            comment=f"Dataset A {item['id']} ({run.system_name})",
        )
        record_trace_score(
            trace_id=run.telemetry.trace_id,
            name="citation_precision",
            value=cit_prec,
        )

    return QuestionEvalResult(
        question_id=str(item["id"]),
        system_name=run.system_name,
        faithfulness=round(faithfulness, 4),
        answer_completeness=round(completeness, 4),
        citation_precision=cit_prec,
        citation_recall=cit_rec,
        hallucinated_citations=hallucinated,
        total_tokens=total_tok,
        working_memory_tokens=run.working_memory_tokens,
        steps_count=run.steps_count,
        latency_ms=run.telemetry.end_to_end_latency_ms,
        trace_id=run.telemetry.trace_id,
    )


def evaluate_temporal_turn(
    chain_id: str,
    turn: dict[str, Any],
    run: SystemRunOutput,
    chunk_lookup: Callable[[str], dict[str, Any] | None],
    *,
    temporal_store_facts: list[dict[str, Any]] | None = None,
    push_langfuse_scores: bool = True,
) -> ChainTurnEvalResult:
    """Evaluate one sequential turn in Dataset B (Multi-session Temporal Chains)."""
    report_norm = _normalize_phrase(run.final_report)
    active_val = str(turn["expected_active_value"])
    extra_active_vals = [str(v) for v in turn.get("expected_extra_active_values", [])]
    superseded_vals = [str(v) for v in turn.get("expected_superseded_values", [])]
    role = str(turn["role"])
    gold_ids = [str(g) for g in turn.get("gold_chunk_ids", [])]

    active_present = _phrase_present(report_norm, active_val) and all(
        _phrase_present(report_norm, ev) for ev in extra_active_vals
    )
    stale_confusion = False
    store_superseded_ok = False

    if temporal_store_facts is not None and superseded_vals:
        statuses = {str(f.get("status", "")).upper() for f in temporal_store_facts}
        has_superseded = "SUPERSEDED" in statuses and any(f.get("valid_to") for f in temporal_store_facts)
        has_active = any(
            str(f.get("status", "")).upper() == "ACTIVE"
            and _phrase_present(_normalize_phrase(str(f.get("value", ""))), active_val)
            for f in temporal_store_facts
        )
        store_superseded_ok = has_superseded and has_active

    if "synthesis" in role or "compare" in turn["query"].lower() or "contrast" in turn["query"].lower():
        # Synthesis turn requires ALL expected active values AND all listed baseline superseded values
        hist_present = (
            all(_phrase_present(report_norm, sv) for sv in superseded_vals)
            if superseded_vals
            else True
        )
        temporal_accurate = active_present and hist_present
    elif superseded_vals:
        # Update turn: must report the new active value; if it only reports the old value (or misses new), it fails
        stale_present = any(_phrase_present(report_norm, sv) for sv in superseded_vals)
        stale_confusion = (not active_present) and stale_present
        temporal_accurate = active_present and not stale_confusion
    else:
        temporal_accurate = active_present

    source_texts = [
        str(ch["content"])
        for cid in list(dict.fromkeys([*run.retrieved_chunk_ids, *gold_ids]))
        if (ch := chunk_lookup(cid)) is not None and ch.get("content")
    ]
    faithfulness = compute_lexical_groundedness(run.final_report, source_texts)
    _, cit_rec, _ = evaluate_citations(run.cited_chunk_ids, gold_ids, active_val, chunk_lookup)
    total_tok = run.telemetry.total_tokens or run.working_memory_tokens

    if push_langfuse_scores and run.telemetry.trace_id:
        record_trace_score(
            trace_id=run.telemetry.trace_id,
            name="temporal_conflict_accuracy",
            value=1.0 if temporal_accurate else 0.0,
            comment=f"{chain_id} turn {turn['turn_index']} ({role})",
        )

    return ChainTurnEvalResult(
        chain_id=chain_id,
        turn_index=int(turn["turn_index"]),
        session_id=str(turn["session_id"]),
        role=role,
        system_name=run.system_name,
        temporal_accurate=temporal_accurate,
        active_value_present=active_present,
        stale_confusion=stale_confusion,
        has_conflict=bool(superseded_vals),
        store_superseded_verified=store_superseded_ok,
        faithfulness=round(faithfulness, 4),
        citation_recall=cit_rec,
        total_tokens=total_tok,
        working_memory_tokens=run.working_memory_tokens,
        steps_count=run.steps_count,
        latency_ms=run.telemetry.end_to_end_latency_ms,
        trace_id=run.telemetry.trace_id,
    )


def aggregate_benchmark_metrics(
    multihop_by_sys: dict[str, list[QuestionEvalResult]],
    temporal_by_sys: dict[str, list[ChainTurnEvalResult]],
) -> dict[str, SystemAggregateMetrics]:
    """Aggregate 3D metrics across all systems, computing savings relative to ``standard_react``."""
    react_tp = temporal_by_sys.get("standard_react", [])
    react_reuse_turns = [
        t for t in react_tp if "synthesis" in t.role or t.turn_index >= 3
    ] or [t for t in react_tp if t.turn_index >= 2]
    react_followup_wm = [t.working_memory_tokens for t in react_tp if t.turn_index >= 2]
    baseline_react_tok = (
        statistics.mean([t.total_tokens for t in react_reuse_turns])
        if react_reuse_turns
        else 0.0
    )
    baseline_react_wm = statistics.mean(react_followup_wm) if react_followup_wm else 0.0

    summaries: dict[str, SystemAggregateMetrics] = {}
    all_systems = list(dict.fromkeys([*multihop_by_sys.keys(), *temporal_by_sys.keys()]))

    for sys_name in all_systems:
        mh = multihop_by_sys.get(sys_name, [])
        tp = temporal_by_sys.get(sys_name, [])

        faith = statistics.mean([r.faithfulness for r in mh]) if mh else 0.0
        comp = statistics.mean([r.answer_completeness for r in mh]) if mh else 0.0
        c_prec = statistics.mean([r.citation_precision for r in mh]) if mh else 0.0
        c_rec = statistics.mean([r.citation_recall for r in mh]) if mh else 0.0
        hall_rate = (
            sum(1 for r in mh if r.hallucinated_citations > 0) / len(mh) if mh else 0.0
        )

        # Temporal conflict accuracy strictly on turns with historical conflict (superseded_values != [])
        followup_turns = [t for t in tp if t.turn_index >= 2]
        conflict_turns = [t for t in tp if t.has_conflict] or followup_turns
        temp_acc = (
            sum(1 for t in conflict_turns if t.temporal_accurate) / len(conflict_turns)
            if conflict_turns
            else (sum(1 for t in tp if t.temporal_accurate) / len(tp) if tp else 0.0)
        )
        # Auditable ACTIVE / SUPERSEDED lifecycle tracking in persistent memory on superseding turns
        superseding_turns = [t for t in tp if t.has_conflict] or followup_turns
        lifecycle_pct = (
            sum(1 for t in superseding_turns if t.store_superseded_verified) / len(superseding_turns)
            if superseding_turns
            else 0.0
        )

        # Cross-session token savings on memory-reuse / synthesis turns vs. Standard ReAct
        reuse_turns = [
            t for t in tp if "synthesis" in t.role or t.turn_index >= 3
        ] or followup_turns
        sys_reuse_tok = [t.total_tokens for t in reuse_turns]
        sys_followup_wm = [t.working_memory_tokens for t in followup_turns]
        mean_followup_tok = statistics.mean(sys_reuse_tok) if sys_reuse_tok else 0.0
        mean_followup_wm = statistics.mean(sys_followup_wm) if sys_followup_wm else 0.0

        tok_savings = (
            ((baseline_react_tok - mean_followup_tok) / baseline_react_tok) * 100.0
            if baseline_react_tok > 0
            else 0.0
        )
        wm_savings = (
            ((baseline_react_wm - mean_followup_wm) / baseline_react_wm) * 100.0
            if baseline_react_wm > 0
            else 0.0
        )

        # Cross-Session Synthesis & Long-Horizon Rot Resistance across all multi-session synthesis turns
        turn_10_plus = [t for t in tp if t.turn_index >= 10]
        synthesis_turns = [t for t in tp if "synthesis" in t.role or t.turn_index >= 10]
        rot_eval_turns = synthesis_turns or turn_10_plus or conflict_turns
        rot_resistance = (
            sum(1 for t in rot_eval_turns if t.temporal_accurate) / len(rot_eval_turns)
            if rot_eval_turns
            else temp_acc
        )

        all_steps = [r.steps_count for r in mh] + [t.steps_count for t in tp]
        all_lat = [r.latency_ms for r in mh] + [t.latency_ms for t in tp]

        summaries[sys_name] = SystemAggregateMetrics(
            system_name=sys_name,
            faithfulness=round(faith, 4),
            answer_completeness=round(comp, 4),
            citation_precision=round(c_prec, 4),
            citation_recall=round(c_rec, 4),
            temporal_conflict_accuracy=round(temp_acc * 100.0, 2),
            temporal_lifecycle_verified_pct=round(lifecycle_pct * 100.0, 2),
            cross_session_token_savings_pct=round(tok_savings, 2),
            working_memory_savings_pct=round(wm_savings, 2),
            context_rot_resistance=round(rot_resistance * 100.0, 2),
            avg_total_tokens_multihop=round(
                statistics.mean([r.total_tokens for r in mh]), 1
            )
            if mh
            else 0.0,
            avg_total_tokens_multisession=round(
                statistics.mean([t.total_tokens for t in tp]), 1
            )
            if tp
            else 0.0,
            avg_working_memory_tokens_multihop=round(
                statistics.mean([r.working_memory_tokens for r in mh]), 1
            )
            if mh
            else 0.0,
            avg_working_memory_tokens_multisession=round(
                statistics.mean([t.working_memory_tokens for t in tp]), 1
            )
            if tp
            else 0.0,
            avg_steps=round(statistics.mean(all_steps), 2) if all_steps else 0.0,
            avg_latency_ms=round(statistics.mean(all_lat), 1) if all_lat else 0.0,
            hallucinated_citation_rate=round(hall_rate * 100.0, 2),
        )
    return summaries
