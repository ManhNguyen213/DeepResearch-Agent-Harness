"""Query Planner node: Decomposes complex multi-hop queries into SubQueryTask items.

Data Flow:
    1. Checks `TemporalSemanticStore` (via `search_temporal_memory` / `query_temporal_memory`)
       for verified facts already known from previous sessions so the Planner avoids redundant
       retrieval and records pre-loaded facts in `scratchpad` / `verified_claims`.
    2. Injects loaded `ProceduralRule` instructions and any prior `StateSnapshot` context into the
       planning prompt.
    3. Uses Gemini Structured Outputs (`PlanDecompositionSchema`) to decompose complex questions
       into 2-4 independent `SubQueryTask` objects (with deterministic heuristic decomposition
       when running offline in unit tests).
"""

import logging
import re
import sqlite3

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from src.config import get_settings
from src.harness.compactor import ContextBudgetController
from src.harness.llm import generate_structured, has_valid_gemini_key
from src.harness.tools import query_temporal_memory, search_temporal_memory
from src.observability.tracing import observe, record_generation_metrics, update_span_io
from src.schemas.evidence import EvidenceClaim
from src.schemas.state import HarnessState, SubQueryTask

logger = logging.getLogger(__name__)


class PlannedSubQueryItem(BaseModel):
    """Schema item for Gemini structured query decomposition."""

    model_config = ConfigDict(extra="forbid")

    query_text: str = Field(..., description="Targeted, self-contained search query")
    target_entities: list[str] = Field(
        default_factory=list,
        description="Primary entities or concepts targeted by this sub-query",
    )


class PlanDecompositionSchema(BaseModel):
    """Top-level structured output returned by Gemini when decomposing a multi-hop query."""

    model_config = ConfigDict(extra="forbid")

    reasoning: str = Field(
        ...,
        description="Brief explanation of how the user query and existing memory facts shaped the plan",
    )
    sub_queries: list[PlannedSubQueryItem] = Field(
        default_factory=list,
        description=(
            "0 to 4 independent sub-queries covering missing or ungrounded aspects of the user "
            "query. Return an empty list [] when Verified Facts in Temporal Semantic Memory "
            "already completely answer the question."
        ),
    )


_STOPWORDS = {
    "what",
    "when",
    "where",
    "which",
    "who",
    "whom",
    "whose",
    "why",
    "how",
    "analyze",
    "compare",
    "explain",
    "describe",
    "between",
    "across",
    "from",
    "with",
    "into",
    "about",
    "the",
    "and",
    "for",
}


_HISTORICAL_RE = re.compile(
    r"\b(compare|comparison|versus|vs\.?|trend|change[sd]?|history|historical|evolution|evolve[sd]?|over time|superseded|baseline|initial|prior|previous|earlier)\b",
    re.IGNORECASE,
)


class QueryPlanner:
    """Decomposes a user research query into 2-4 targeted sub-queries informed by 3-Tier Memory."""

    def __init__(self, use_llm: bool | None = None, max_sub_queries: int = 4) -> None:
        self.use_llm = use_llm
        self.max_sub_queries = max_sub_queries

    def _should_use_llm(self) -> bool:
        if self.use_llm is not None:
            return self.use_llm
        return has_valid_gemini_key()

    @staticmethod
    def _extract_candidate_entities(query: str) -> list[str]:
        """Extract proper-noun company/entity phrases (including digit-prefixed names like '3M')."""
        phrases = re.findall(
            r"\b(?:[A-Z][A-Za-z0-9&_-]+|\d+[A-Z][A-Za-z0-9&_-]*)(?:\s+[A-Z][A-Za-z0-9&_-]+)*\b",
            query,
        )
        entities: list[str] = []
        for phrase in phrases:
            cleaned = phrase.strip()
            words = [w for w in cleaned.split() if w.lower() not in _STOPWORDS]
            if not words:
                continue
            cand = " ".join(words)
            if len(cand) >= 2 and cand.lower() not in _STOPWORDS and cand not in entities:
                entities.append(cand)
            underscore_cand = "_".join(words)
            if underscore_cand != cand and underscore_cand not in entities:
                entities.append(underscore_cand)
            for w in words:
                if len(w) >= 2 and w.lower() not in _STOPWORDS and w not in entities:
                    entities.append(w)
        return entities[:12]

    @staticmethod
    def is_historical_query(query: str) -> bool:
        """True when the question compares time periods, so SUPERSEDED history is relevant."""
        years = set(re.findall(r"\b(?:19|20)\d{2}\b", query))
        return len(years) >= 2 or bool(_HISTORICAL_RE.search(query))

    def lookup_temporal_memory(self, query: str) -> list[dict]:
        """Check Temporal Semantic Memory for facts relevant to the user query.

        Comparison/trend questions also receive SUPERSEDED facts, otherwise the older side of the
        comparison would be invisible to the Planner.
        """
        active_only = not self.is_historical_query(query)
        found_by_id: dict[str, dict] = {}
        try:
            for hit in search_temporal_memory(query=query, top_k=5, active_only=active_only):
                if float(hit.get("score", 0.0)) >= 0.25:
                    found_by_id[str(hit["memory_id"])] = hit
        except (sqlite3.Error, RuntimeError, ValueError, OSError) as exc:
            logger.debug("Semantic memory search skipped: %s", exc)

        for ent in self._extract_candidate_entities(query):
            try:
                for rec in query_temporal_memory(entity=ent, active_only=active_only):
                    found_by_id[str(rec["memory_id"])] = rec
            except (sqlite3.Error, RuntimeError, ValueError, OSError) as exc:
                logger.debug("Entity memory lookup skipped for %s: %s", ent, exc)
        return list(found_by_id.values())

    def _heuristic_decompose(
        self,
        user_query: str,
        known_facts: list[dict],
        iteration: int,
    ) -> list[SubQueryTask]:
        """Deterministic 2-4 sub-query decomposition used when offline or as fallback."""
        entities = self._extract_candidate_entities(user_query)
        years = sorted(set(re.findall(r"\b(?:19|20)\d{2}\b", user_query)))

        raw_clauses = [
            c.strip(" ,.;:?!-")
            for c in re.split(
                r"\b(?:and|vs\.?|versus|compared to|as well as|while)\b|[?;]",
                user_query,
                flags=re.IGNORECASE,
            )
            if len(c.strip()) > 8
        ]

        planned_texts: list[tuple[str, list[str]]] = []
        if len(years) >= 2:
            for yr in years[: self.max_sub_queries]:
                planned_texts.append((f"{yr}: {user_query}", entities))
        elif len(raw_clauses) >= 2:
            for clause in raw_clauses[: self.max_sub_queries]:
                clause_ents = self._extract_candidate_entities(clause) or entities
                planned_texts.append((clause, clause_ents))
        elif len(entities) >= 2:
            for ent in entities[: self.max_sub_queries]:
                planned_texts.append((f"{ent}: {user_query}", [ent]))

        if len(planned_texts) < 2:
            primary_ent = entities or ["General_Topic"]
            planned_texts = [
                (f"Core definitions, architecture, and primary facts: {user_query}", primary_ent),
                (f"Historical evolution, comparisons, and empirical details: {user_query}", primary_ent),
            ]

        # Only clean search text goes into query_text: it is fed verbatim to BM25 and dense search.
        tasks: list[SubQueryTask] = []
        prefix = f"sq_iter{iteration}_" if iteration > 1 else "sq_"
        for idx, (q_text, q_ents) in enumerate(planned_texts[: self.max_sub_queries], start=1):
            tasks.append(
                SubQueryTask(
                    sub_query_id=f"{prefix}{idx}",
                    query_text=q_text,
                    target_entities=q_ents,
                    completed=False,
                )
            )
        return tasks

    def _refine_failed_queries(self, feedback: list[str], iteration: int) -> list[SubQueryTask]:
        """Re-plan only the sub-queries the Verification Gate could not ground (offline path)."""
        prefix = f"sq_iter{iteration}_"
        return [
            SubQueryTask(
                sub_query_id=f"{prefix}{idx}",
                query_text=f"{text} exact figures, dates, and named entities",
                target_entities=self._extract_candidate_entities(text),
                completed=False,
            )
            for idx, text in enumerate(feedback[: self.max_sub_queries], start=1)
        ]

    @observe(
        name="planner-llm-decomposition",
        as_type="generation",
        capture_input=False,
        capture_output=False,
    )
    def _decompose_with_llm(
        self,
        state: HarnessState,
        known_facts: list[dict],
        next_iter: int,
    ) -> tuple[list[SubQueryTask], str]:
        """Decompose user query into 2-4 SubQueryTask items via Gemini Structured Output."""
        settings = get_settings()
        if known_facts:
            memory_block = "\n".join(
                f"- {f['entity']}.{f['attribute']} = {f['value']} "
                f"(valid_from={f['valid_from']}, valid_to={f.get('valid_to')}, "
                f"status={f.get('status')}, chunk={f['source_chunk_id']})"
                for f in known_facts
            )
        elif state.verified_claims:
            memory_block = "\n".join(
                f"- {c.entity}.{c.attribute} = {c.value} "
                f"(valid_from={c.valid_from}, chunk={c.source_chunk_id})"
                for c in state.verified_claims
            )
        else:
            memory_block = "None"
        rules_block = "\n".join(f"- {r}" for r in state.procedural_rules) or "None"
        snapshots_block = (
            "\n".join(s.condensed_reasoning for s in state.snapshots) or "None"
        )

        feedback_block = (
            "\n".join(f"- {line}" for line in state.verification_feedback)
            if state.verification_feedback
            else "None"
        )
        if state.verification_feedback:
            task_instruction = (
                "RE-PLAN ONLY the sub-queries listed above: return exactly "
                f"{len(state.verification_feedback)} reformulated sub-queries, one per listed item."
            )
        else:
            task_instruction = (
                "Check Verified Facts in Temporal Semantic Memory carefully:\n"
                "- Return an EMPTY sub_queries list ([]) ONLY if memory ALREADY covers every "
                "requested company/entity AND already contains both the historical SUPERSEDED "
                "baseline and the latest ACTIVE filing figure needed by the question.\n"
                "- If the user asks about a newer fiscal year or the 'latest / most recent' "
                "filing that has NOT been verified in memory yet, return 1 focused sub-query "
                "searching for that company's latest 10-K/10-Q financial statement.\n"
                "- Otherwise, decompose multi-hop or multi-statement questions into 2 to "
                f"{self.max_sub_queries} independent sub-queries (e.g. one per company or per "
                "financial statement). In each query_text, include the explicit 4-digit year and "
                "standard US GAAP 10-K headings ('Consolidated Balance Sheets' for statement of "
                "financial position, 'Consolidated Statements of Income Operations' for P&L, and "
                "'Consolidated Statements of Cash Flows')."
            )
        prompt = (
            f"User Research Query: {state.user_query}\n\n"
            f"Verified Facts in Temporal Semantic Memory (DO NOT re-query these exact facts):\n"
            f"{memory_block}\n\n"
            f"Procedural Memory Search Strategies:\n{rules_block}\n\n"
            f"Prior Compacted Context Snapshots:\n{snapshots_block}\n\n"
            f"Sub-queries that produced NO verified evidence (reformulate with different, "
            f"more specific wording):\n{feedback_block}\n\n"
            f"{task_instruction}"
        )
        result = generate_structured(
            prompt,
            PlanDecompositionSchema,
            system_instruction=(
                "You are the Query Planner of a Deep Research Agent Harness. "
                "Decompose complex multi-hop questions into focused sub-queries (or reformulate "
                "failed sub-queries on retry rounds), skipping facts already verified in memory."
            ),
            settings=settings,
        )
        parsed: PlanDecompositionSchema = result.value

        prefix = f"sq_iter{next_iter}_" if next_iter > 1 else "sq_"
        limit = (
            len(state.verification_feedback) if state.verification_feedback else self.max_sub_queries
        )
        items = parsed.sub_queries[:limit]
        tasks = [
            SubQueryTask(
                sub_query_id=f"{prefix}{idx}",
                query_text=item.query_text,
                target_entities=item.target_entities,
                completed=False,
            )
            for idx, item in enumerate(items, start=1)
        ]
        record_generation_metrics(
            name=f"query-decomposition-iter-{next_iter}",
            model=result.model,
            input_data={"prompt": prompt, "known_facts_count": len(known_facts)},
            output_data=parsed.model_dump(),
            input_tokens=result.input_tokens or ContextBudgetController.estimate_tokens(prompt),
            output_tokens=result.output_tokens
            or ContextBudgetController.estimate_tokens(parsed.reasoning),
        )
        return tasks, parsed.reasoning

    @observe(
        name="query-planner",
        as_type="chain",
        capture_input=False,
        capture_output=False,
    )
    def plan(self, state: HarnessState) -> dict:
        """Check Temporal Memory and generate 2-4 SubQueryTask items for Isolated Sub-agents."""
        next_iter = state.iteration_count + 1

        # If caller pre-populated pending sub_queries and we are on iteration 0, run them directly
        pending_existing = [sq for sq in state.sub_queries if not sq.completed]
        if pending_existing and state.iteration_count == 0:
            update_span_io(
                input_data={
                    "user_query": state.user_query,
                    "existing_sub_queries_count": len(pending_existing),
                },
                output_data={
                    "iteration_count": next_iter,
                    "sub_queries": [sq.model_dump() for sq in state.sub_queries],
                },
            )
            return {"iteration_count": next_iter}

        # Memory is consulted once, at the start of the session. Re-querying on every self-correction
        # round would only repeat the same facts and bloat the scratchpad.
        known_facts = (
            self.lookup_temporal_memory(state.user_query) if state.iteration_count == 0 else []
        )
        memory_claims = [
            EvidenceClaim(
                entity=str(f["entity"]),
                attribute=str(f["attribute"]),
                value=str(f["value"]),
                source_chunk_id=str(f["source_chunk_id"]),
                valid_from=f.get("valid_from"),
                confidence_score=float(f.get("confidence_score", 0.95)),
            )
            for f in known_facts
        ]

        planner_note = ""
        tasks: list[SubQueryTask] = []
        llm_satisfied_from_memory = False
        if self._should_use_llm():
            try:
                tasks, planner_note = self._decompose_with_llm(state, known_facts, next_iter)
                has_superseded = any(
                    str(f.get("status", "")).upper() == "SUPERSEDED" for f in known_facts
                )
                if (
                    not tasks
                    and known_facts
                    and has_superseded
                    and self.is_historical_query(state.user_query)
                    and not state.verification_feedback
                ):
                    llm_satisfied_from_memory = True
            except (ValidationError, RuntimeError, ValueError, OSError) as exc:
                logger.warning("LLM planner failed (%s); using heuristic decomposition.", exc)
                tasks = []

        if not tasks and not llm_satisfied_from_memory and state.verification_feedback:
            tasks = self._refine_failed_queries(state.verification_feedback, next_iter)
            planner_note = (
                f"Self-correction round {next_iter}: re-planned {len(tasks)} sub-queries that "
                "produced no verified evidence."
            )
        if not tasks and not llm_satisfied_from_memory:
            tasks = self._heuristic_decompose(state.user_query, known_facts, next_iter)
            planner_note = (
                f"Decomposed query into {len(tasks)} sub-queries "
                f"(reused {len(known_facts)} facts from Temporal Semantic Memory)."
            )

        existing_ids = {sq.sub_query_id for sq in state.sub_queries}
        merged_sub_queries = [
            sq.model_copy(update={"completed": True}) for sq in state.sub_queries
        ] + [t for t in tasks if t.sub_query_id not in existing_ids]

        scratchpad_parts = [p for p in [state.scratchpad, planner_note] if p]
        if known_facts:
            mem_summary = "; ".join(
                f"{f['entity']}.{f['attribute']}={f['value']} "
                f"[{f['source_chunk_id']}, {f.get('status', 'ACTIVE')} from {f['valid_from']}"
                f"{' to ' + str(f['valid_to']) if f.get('valid_to') else ''}]"
                for f in known_facts
            )
            scratchpad_parts.append(f"Memory Hits: {mem_summary}")
        updated_scratchpad = "\n".join(scratchpad_parts)

        existing_claim_keys = {
            (c.entity, c.attribute, c.source_chunk_id) for c in state.verified_claims
        }
        merged_verified = list(state.verified_claims) + [
            mc
            for mc in memory_claims
            if (mc.entity, mc.attribute, mc.source_chunk_id) not in existing_claim_keys
        ]

        update_span_io(
            input_data={
                "user_query": state.user_query,
                "procedural_rules": state.procedural_rules,
                "temporal_memory_hits": len(known_facts),
            },
            output_data={
                "iteration_count": next_iter,
                "new_sub_queries": [t.model_dump() for t in tasks],
            },
        )
        return {
            "sub_queries": merged_sub_queries,
            "verified_claims": merged_verified,
            "scratchpad": updated_scratchpad,
            "iteration_count": next_iter,
            "verification_feedback": [],
        }
