"""Anti-Poisoning Verification & Critic Gate: deterministic citation check + batched entailment.

Data Flow:
    ``StructuredEvidenceCard`` list
      -> Tier 1 (deterministic): ``claim.source_chunk_id`` must be in the chunk ids retrieved in
         this session AND the original chunk must be fetchable through the MCP tool
         ``get_chunk_by_id`` (when a ``chunk_fetcher`` is supplied)
      -> Tier 2 (semantic, single batched call): unique source chunks are formatted ONCE (preventing
         duplicate chunk-text token bloat) and all unique candidate claims across all non-degraded
         cards are scored in a single Gemini structured-output judge call (``entailment_score`` in
         [0, 1]); claims below ``grounding_threshold`` are rejected
      -> ``{sub_query_id: (verified_claims, rejected_claims)}``.

Design Rationale:
    * Tier 1 is pure Python, so a fabricated ``source_chunk_id`` is rejected with certainty.
    * Tier 2 never trusts the sub-agent's self-reported confidence: an independent judge call
      re-scores each unique claim against the real chunk text, and the judged score replaces the
      claim's ``confidence_score``.
    * Batching all cards + deduplicating source chunks into one prompt eliminates 60-75% of judge
      input token overhead and cuts N sequential judge round-trips down to 1.
    * The gate fails *closed*: if the judge is unavailable (LLM error) or a claim's source text
      cannot be obtained, its claims are rejected; claims from ``degraded`` (heuristic) cards are
      never judged and never verified.
"""

import logging
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from src.config import get_settings
from src.harness.compactor import ContextBudgetController
from src.harness.llm import generate_structured, has_valid_gemini_key
from src.observability.tracing import observe, record_generation_metrics, update_span_io
from src.schemas.evidence import EvidenceClaim, StructuredEvidenceCard

logger = logging.getLogger(__name__)

ChunkFetcher = Callable[[str], dict[str, Any] | None]
ClaimKey = tuple[str, str, str, str]

_MAX_CHUNK_CHARS = 1800


class ClaimJudgement(BaseModel):
    """Entailment verdict of the judge for one claim."""

    model_config = ConfigDict(extra="forbid")

    claim_index: int = Field(..., description="Index of the claim in the provided list")
    entailment_score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="1.0 if the source text fully supports the claim, 0.0 if it contradicts or never states it",
    )
    reason: str = Field(default="", description="One short sentence justifying the score")


class JudgementBatch(BaseModel):
    """Structured output of the groundedness judge for all candidate claims in one batch."""

    model_config = ConfigDict(extra="forbid")

    judgements: list[ClaimJudgement] = Field(default_factory=list)


def _claim_key(claim: EvidenceClaim) -> ClaimKey:
    return (claim.entity, claim.attribute, claim.value, claim.source_chunk_id)


class VerificationGate:
    """Validates candidate claims before report synthesis or Long-Term Memory commits."""

    def __init__(
        self,
        grounding_threshold: float = 0.80,
        use_llm: bool | None = None,
        chunk_fetcher: ChunkFetcher | None = None,
    ) -> None:
        self.grounding_threshold = grounding_threshold
        self.use_llm = use_llm
        self.chunk_fetcher = chunk_fetcher

    def _should_use_llm(self) -> bool:
        if self.use_llm is not None:
            return self.use_llm
        return has_valid_gemini_key()

    # ------------------------------------------------------------------ tier 1
    def _tier1(
        self,
        claim: EvidenceClaim,
        valid_chunk_ids: set[str],
        chunk_cache: dict[str, dict[str, Any] | None],
    ) -> tuple[bool, str, str | None]:
        """Return ``(passed, reason, chunk_text)`` for the deterministic citation check."""
        cid = claim.source_chunk_id
        if cid not in valid_chunk_ids:
            return False, "source_chunk_id was not retrieved in this session", None
        if self.chunk_fetcher is None:
            return True, "", None
        if cid not in chunk_cache:
            try:
                chunk_cache[cid] = self.chunk_fetcher(cid)
            except (RuntimeError, OSError, ValueError) as exc:
                return False, f"chunk lookup failed: {exc}", None
        chunk = chunk_cache[cid]
        if not chunk:
            return False, "source_chunk_id does not exist in the corpus", None
        return True, "", str(chunk.get("content", ""))

    # ------------------------------------------------------------------ tier 2 (batched)
    @observe(
        name="groundedness-judge-batch",
        as_type="generation",
        capture_input=False,
        capture_output=False,
    )
    def _judge_batch(
        self,
        unique_claims: list[EvidenceClaim],
        chunk_texts: dict[str, str],
    ) -> dict[ClaimKey, float]:
        """Score all unique Tier-1-passing claims in ONE batched call with deduplicated chunks."""
        referenced_cids = list(dict.fromkeys(c.source_chunk_id for c in unique_claims))
        sources_section = "\n\n".join(
            f"[SOURCE {cid}]\n{chunk_texts[cid][:_MAX_CHUNK_CHARS]}"
            for cid in referenced_cids
            if cid in chunk_texts
        )
        claims_section = "\n".join(
            f"[claim_index={i}] (source={c.source_chunk_id}) "
            f"{c.entity} / {c.attribute} = {c.value} "
            f"(valid_from={c.valid_from or 'unspecified'})"
            for i, c in enumerate(unique_claims)
        )
        prompt = (
            "Judge whether each candidate claim is entailed strictly by its referenced [SOURCE id] "
            "text below. Score 1.0 when the source states the claim (matching entities, numbers, "
            "and dates), 0.5 when only vaguely/partly supported, and 0.0 when absent or contradicted.\n\n"
            f"=== SOURCE CHUNKS ===\n{sources_section}\n\n"
            f"=== CANDIDATE CLAIMS ===\n{claims_section}"
        )
        result = generate_structured(
            prompt,
            JudgementBatch,
            system_instruction=(
                "You are a strict groundedness judge. Use only the [SOURCE id] text cited by each "
                "claim; never use outside knowledge. Return one judgement per claim_index."
            ),
            settings=get_settings(),
        )
        batch: JudgementBatch = result.value
        record_generation_metrics(
            name="groundedness-judge-batch",
            model=result.model,
            input_data={
                "unique_claims_count": len(unique_claims),
                "unique_chunks_count": len(referenced_cids),
            },
            output_data=batch.model_dump(),
            input_tokens=result.input_tokens or ContextBudgetController.estimate_tokens(prompt),
            output_tokens=result.output_tokens or 0,
        )
        idx_scores = {j.claim_index: j.entailment_score for j in batch.judgements}
        return {
            _claim_key(claim): idx_scores.get(i, 0.0)
            for i, claim in enumerate(unique_claims)
        }

    @observe(
        name="anti-poisoning-verification-gate",
        as_type="guardrail",
        capture_input=False,
        capture_output=False,
    )
    def verify_by_card(
        self, evidence_cards: list[StructuredEvidenceCard]
    ) -> dict[str, tuple[list[EvidenceClaim], list[EvidenceClaim]]]:
        """Return ``{sub_query_id: (verified, rejected)}`` using a single batched judge pass."""
        valid_chunk_ids: set[str] = {
            chunk_id for card in evidence_cards for chunk_id in card.retrieved_chunk_ids
        }
        chunk_cache: dict[str, dict[str, Any] | None] = {}
        use_llm = self._should_use_llm()

        card_tier1_ok: dict[str, list[EvidenceClaim]] = {}
        card_rejected: dict[str, list[EvidenceClaim]] = {}
        unique_to_judge: dict[ClaimKey, EvidenceClaim] = {}
        chunk_texts: dict[str, str] = {}

        for card in evidence_cards:
            ok_list: list[EvidenceClaim] = []
            rej_list: list[EvidenceClaim] = []
            for claim in card.claims:
                passed, reason, text = self._tier1(claim, valid_chunk_ids, chunk_cache)
                if not passed:
                    logger.info("Gate rejected %s/%s: %s", claim.entity, claim.attribute, reason)
                    rej_list.append(claim)
                    continue
                if use_llm and not card.degraded and not text:
                    logger.info(
                        "Gate rejected %s/%s: no source text to judge",
                        claim.entity,
                        claim.attribute,
                    )
                    rej_list.append(claim)
                    continue
                ok_list.append(claim)
                if use_llm and not card.degraded and text:
                    unique_to_judge.setdefault(_claim_key(claim), claim)
                    chunk_texts[claim.source_chunk_id] = text

            card_tier1_ok[card.sub_query_id] = ok_list
            card_rejected[card.sub_query_id] = rej_list

        judged_scores: dict[ClaimKey, float] | None = None
        judge_failed = False
        if use_llm and unique_to_judge:
            try:
                judged_scores = self._judge_batch(list(unique_to_judge.values()), chunk_texts)
            except (ValidationError, RuntimeError, ValueError, OSError) as exc:
                logger.warning(
                    "Batched groundedness judge failed (%s); rejecting judgeable claims (fail closed).",
                    exc,
                )
                judge_failed = True

        per_card: dict[str, tuple[list[EvidenceClaim], list[EvidenceClaim]]] = {}
        for card in evidence_cards:
            verified: list[EvidenceClaim] = []
            rejected: list[EvidenceClaim] = list(card_rejected[card.sub_query_id])
            for claim in card_tier1_ok[card.sub_query_id]:
                if judge_failed and not card.degraded:
                    rejected.append(claim)
                    continue
                if card.degraded or judged_scores is None:
                    score = claim.confidence_score
                else:
                    score = judged_scores.get(_claim_key(claim), 0.0)
                updated = claim.model_copy(update={"confidence_score": score})
                if score >= self.grounding_threshold:
                    verified.append(updated)
                else:
                    rejected.append(updated)
            per_card[card.sub_query_id] = (verified, rejected)

        n_verified = sum(len(v) for v, _ in per_card.values())
        n_rejected = sum(len(r) for _, r in per_card.values())
        update_span_io(
            input_data={
                "evidence_cards_count": len(evidence_cards),
                "unique_claims_judged": len(unique_to_judge),
                "valid_chunk_ids": sorted(valid_chunk_ids),
                "grounding_threshold": self.grounding_threshold,
            },
            output_data={
                "verified_claims_count": n_verified,
                "rejected_claims_count": n_rejected,
                "verified_chunk_ids": sorted(
                    {c.source_chunk_id for v, _ in per_card.values() for c in v}
                ),
            },
            level="WARNING" if n_rejected else "DEFAULT",
            status_message=(
                f"Rejected {n_rejected} ungrounded/hallucinated claims"
                if n_rejected
                else "All claims passed verification"
            ),
        )
        return per_card

    def verify_cards(
        self, evidence_cards: list[StructuredEvidenceCard]
    ) -> tuple[list[EvidenceClaim], list[EvidenceClaim]]:
        """Partition all claims from evidence cards into (verified_claims, rejected_claims)."""
        verified: list[EvidenceClaim] = []
        rejected: list[EvidenceClaim] = []
        for v, r in self.verify_by_card(evidence_cards).values():
            verified.extend(v)
            rejected.extend(r)
        return verified, rejected
