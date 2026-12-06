"""Session distiller: Episodic log -> Procedural rule (Tier 3 self-evolution).

Data Flow:
    finished ``HarnessState`` -> ``record_episode`` (MCP tool, always) -> if the session produced
    verified evidence: draft a ``ProceduralRule`` (Gemini structured output, or a deterministic
    heuristic when the LLM is unavailable) -> ``save_procedural_rule`` (MCP tool) -> loaded by the
    ``ContextBudgetController`` at the start of future sessions on similar topics.

Design Rationale:
    Only *successful* sessions (at least one verified new claim) are distilled, so failed or
    degraded runs can never teach the agent a bad strategy. Rules are keyed by ``domain_pattern``
    (derived from the query's entities), so repeating a topic refines one rule instead of piling
    up duplicates.
"""

import logging
import re
import sqlite3

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from src.config import get_settings
from src.harness import tools
from src.harness.compactor import ContextBudgetController
from src.harness.llm import generate_structured, has_valid_gemini_key
from src.harness.planner import _STOPWORDS, QueryPlanner
from src.observability.tracing import observe, record_generation_metrics, update_span_io
from src.schemas.state import HarnessState

logger = logging.getLogger(__name__)


class _RuleDraft(BaseModel):
    """Structured output: one reusable retrieval/decomposition strategy."""

    model_config = ConfigDict(extra="forbid")

    domain_pattern: str = Field(
        ..., description="Short snake_case topic pattern, e.g. financial_capex_comparison"
    )
    strategy_instruction: str = Field(
        ..., description="One or two actionable sentences for the Planner on how to search this topic"
    )


class DistillationResult:
    """Outcome of distilling one session."""

    def __init__(self, episode_id: str, rule: dict | None) -> None:
        self.episode_id = episode_id
        self.rule = rule


class SessionDistiller:
    """Logs the finished session and distils a reusable ``ProceduralRule`` when it succeeded."""

    def __init__(self, use_llm: bool | None = None) -> None:
        self.use_llm = use_llm

    def _should_use_llm(self) -> bool:
        if self.use_llm is not None:
            return self.use_llm
        return has_valid_gemini_key()

    @staticmethod
    def session_succeeded(state: HarnessState, new_verified: int) -> bool:
        """A session succeeded when it produced a report backed by verified claims (new or from memory)."""
        return (new_verified > 0 or len(state.verified_claims) > 0) and bool(state.final_report)

    @staticmethod
    def _topic_keywords(query: str) -> list[str]:
        """Topic words for the rule's ``domain_pattern``: capitalised entities, else content words."""
        entities = [e.lower() for e in QueryPlanner._extract_candidate_entities(query)]
        if entities:
            return entities
        words: list[str] = []
        for word in re.findall(r"[a-z][a-z0-9_-]{2,}", query.lower()):
            if word not in _STOPWORDS and word not in words:
                words.append(word)
        return words

    @staticmethod
    def _heuristic_rule(state: HarnessState) -> _RuleDraft | None:
        entities = SessionDistiller._topic_keywords(state.user_query)
        if not entities:
            return None
        retried = max(0, state.iteration_count - 1)
        sub_count = len([sq for sq in state.sub_queries if not sq.sub_query_id.startswith("sq_iter")])
        instruction = (
            f"For questions about {', '.join(entities[:3])}, split the question into "
            f"{max(sub_count, 2)} focused sub-queries (one per entity/time period) and keep each "
            "query specific."
        )
        if retried:
            instruction += (
                f" The first formulation needed {retried} retry round(s); include concrete figures "
                "and dates in the query text."
            )
        return _RuleDraft(domain_pattern="_".join(entities[:3]), strategy_instruction=instruction)

    @observe(
        name="procedural-rule-distillation",
        as_type="generation",
        capture_input=False,
        capture_output=False,
    )
    def _draft_rule(self, state: HarnessState) -> _RuleDraft | None:
        is_multi_step = state.iteration_count > 1 or len(state.sub_queries) >= 2
        if self._should_use_llm() and is_multi_step:
            plan = "\n".join(f"- {sq.query_text}" for sq in state.sub_queries)
            prompt = (
                f"Research question: {state.user_query}\n"
                f"Sub-queries used:\n{plan}\n"
                f"Research rounds: {state.iteration_count}; verified claims: {len(state.verified_claims)}; "
                f"rejected claims: {len(state.rejected_claims)}.\n"
                "Distil ONE reusable search/decomposition strategy for similar future questions."
            )
            try:
                result = generate_structured(
                    prompt,
                    _RuleDraft,
                    system_instruction=(
                        "You distil successful research trajectories into short, reusable "
                        "procedural rules. Do not mention specific numbers from this session."
                    ),
                    settings=get_settings(),
                )
                record_generation_metrics(
                    name="procedural-rule-distillation",
                    model=result.model,
                    input_data={"prompt": prompt},
                    output_data=result.value.model_dump(),
                    input_tokens=result.input_tokens
                    or ContextBudgetController.estimate_tokens(prompt),
                    output_tokens=result.output_tokens
                    or ContextBudgetController.estimate_tokens(
                        result.value.strategy_instruction
                    ),
                )
                return result.value
            except (ValidationError, RuntimeError, ValueError, OSError) as exc:
                logger.warning("LLM rule distillation failed (%s); using heuristic rule.", exc)
        return self._heuristic_rule(state)

    @observe(
        name="session-distiller",
        as_type="chain",
        capture_input=False,
        capture_output=False,
    )
    def distill(self, state: HarnessState, new_verified: int) -> DistillationResult | None:
        """Record the episode and, on success, save a procedural rule. Never raises."""
        success = self.session_succeeded(state, new_verified)
        verified_ids = sorted({c.source_chunk_id for c in state.verified_claims})
        try:
            episode = tools.record_episode(
                session_id=state.session_id,
                user_query=state.user_query,
                decomposed_sub_queries=[sq.query_text for sq in state.sub_queries],
                verified_chunk_ids=verified_ids,
                total_tokens_used=state.current_token_estimate,
                success=success,
                lessons_learned=(
                    f"{state.iteration_count} research round(s); "
                    f"{len(state.verified_claims)} verified / {len(state.rejected_claims)} rejected claims."
                ),
            )
        except (sqlite3.Error, RuntimeError, OSError, ValueError) as exc:
            logger.warning("Episode logging failed: %s", exc)
            return None

        rule: dict | None = None
        # Distil a new/updated ProceduralRule only when fresh corpus claims were learned this session
        if success and new_verified > 0:
            draft = self._draft_rule(state)
            if draft is not None:
                total = len(state.verified_claims) + len(state.rejected_claims)
                effectiveness = round(len(state.verified_claims) / total, 2) if total else 0.5
                try:
                    rule = tools.save_procedural_rule(
                        domain_pattern=draft.domain_pattern,
                        strategy_instruction=draft.strategy_instruction,
                        effectiveness_score=min(1.0, max(0.1, effectiveness)),
                    )
                except (sqlite3.Error, RuntimeError, OSError, ValueError) as exc:
                    logger.warning("Saving procedural rule failed: %s", exc)

        update_span_io(
            input_data={"session_id": state.session_id, "success": success},
            output_data={"episode_id": episode["episode_id"], "rule": rule},
        )
        return DistillationResult(str(episode["episode_id"]), rule)
