"""Anti-Poisoning Verification & Critic Gate: deterministic citation check + semantic entailment.

Data Flow:
    ``StructuredEvidenceCard`` list
      -> Tier 1 (deterministic): ``claim.source_chunk_id`` must be in the chunk ids retrieved in
         this session AND the original chunk must be fetchable through the MCP tool
         ``get_chunk_by_id`` (when a ``chunk_fetcher`` is supplied)
      -> Tier 2 (semantic): an LLM judge scores whether the *original chunk text* entails the claim
         (``entailment_score`` in [0, 1]); claims below ``grounding_threshold`` are rejected
      -> ``(verified_claims, rejected_claims)`` per card.

Design Rationale:
    * Tier 1 is pure Python, so a fabricated ``source_chunk_id`` is rejected with certainty.
    * Tier 2 never trusts the sub-agent's self-reported confidence: an independent judge call
      re-scores each claim against the real chunk text, and the judged score replaces the claim's
      ``confidence_score``.
    * The gate fails *closed*: if the judge is unavailable (LLM error) or a claim's source text
      cannot be obtained, its claims are rejected; claims from ``degraded`` (heuristic) cards are
      never judged and never verified.
    * Only when no LLM is configured at all (offline unit tests) does Tier 2 fall back to the
      claim's own ``confidence_score``; heuristic claims carry a score below the threshold.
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
    """Structured output of the groundedness judge for all claims of one evidence card."""

    model_config = ConfigDict(extra="forbid")

    judgements: list[ClaimJudgement] = Field(default_factory=list)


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
        self, claim: EvidenceClaim, valid_chunk_ids: set[str]
    ) -> tuple[bool, str, str | None]:
        """Return ``(passed, reason, chunk_text)`` for the deterministic citation check."""
        if claim.source_chunk_id not in valid_chunk_ids:
            return False, "source_chunk_id was not retrieved in this session", None
        if self.chunk_fetcher is None:
            return True, "", None
        try:
            chunk = self.chunk_fetcher(claim.source_chunk_id)
        except (RuntimeError, OSError, ValueError) as exc:
            return False, f"chunk lookup failed: {exc}", None
        if not chunk:
            return False, "source_chunk_id does not exist in the corpus", None
        return True, "", str(chunk.get("content", ""))

    # ------------------------------------------------------------------ tier 2
    @observe(
        name="groundedness-judge",
        as_type="generation",
        capture_input=False,
        capture_output=False,
    )
    def _judge(
        self, card: StructuredEvidenceCard, items: list[tuple[EvidenceClaim, str]]
    ) -> dict[int, float]:
        """Score each ``(claim, chunk_text)`` pair; raises on gateway failure (caller fails closed)."""
        blocks = "\n\n".join(
            f"[claim_index={i}]\nCLAIM: {c.entity} / {c.attribute} = {c.value} "
            f"(valid_from={c.valid_from or 'unspecified'})\n"
            f"SOURCE TEXT ({c.source_chunk_id}):\n{text[:_MAX_CHUNK_CHARS]}"
            for i, (c, text) in enumerate(items)
        )
        prompt = (
            "For each claim, judge whether the SOURCE TEXT alone entails it. Score 1.0 when the "
            "text states the claim (same numbers, entities, dates), 0.5 when it is only partly or "
            "vaguely supported, 0.0 when it is absent or contradicted.\n\n" + blocks
        )
        result = generate_structured(
            prompt,
            JudgementBatch,
            system_instruction=(
                "You are a strict groundedness judge. Use only the SOURCE TEXT given for each claim; "
                "never use outside knowledge. Return one judgement per claim_index."
            ),
            settings=get_settings(),
        )
        batch: JudgementBatch = result.value
        record_generation_metrics(
            name=f"groundedness-judge-{card.sub_query_id}",
            model=result.model,
            input_data={"claims": len(items), "sub_query_id": card.sub_query_id},
            output_data=batch.model_dump(),
            input_tokens=result.input_tokens or ContextBudgetController.estimate_tokens(prompt),
            output_tokens=result.output_tokens or 0,
        )
        return {j.claim_index: j.entailment_score for j in batch.judgements}

    # ------------------------------------------------------------------ per card
    def _verify_card(
        self, card: StructuredEvidenceCard, valid_chunk_ids: set[str]
    ) -> tuple[list[EvidenceClaim], list[EvidenceClaim]]:
        verified: list[EvidenceClaim] = []
        rejected: list[EvidenceClaim] = []

        tier1_ok: list[tuple[EvidenceClaim, str]] = []
        for claim in card.claims:
            passed, reason, text = self._tier1(claim, valid_chunk_ids)
            if passed:
                tier1_ok.append((claim, text or ""))
            else:
                logger.info("Gate rejected %s/%s: %s", claim.entity, claim.attribute, reason)
                rejected.append(claim)

        judged: dict[int, float] | None = None
        if tier1_ok and not card.degraded and self._should_use_llm():
            # Fail closed: a claim whose source text is unavailable cannot be judged, so it is
            # rejected rather than trusting the sub-agent's self-reported confidence.
            unjudgeable = [c for c, text in tier1_ok if not text]
            for claim in unjudgeable:
                logger.info("Gate rejected %s/%s: no source text to judge", claim.entity, claim.attribute)
            rejected.extend(unjudgeable)
            tier1_ok = [(c, text) for c, text in tier1_ok if text]
            if tier1_ok:
                try:
                    judged = self._judge(card, tier1_ok)
                except (ValidationError, RuntimeError, ValueError, OSError) as exc:
                    logger.warning(
                        "Groundedness judge failed for %s (%s); rejecting its claims (fail closed).",
                        card.sub_query_id,
                        exc,
                    )
                    rejected.extend(c for c, _ in tier1_ok)
                    return verified, rejected

        for idx, (claim, _text) in enumerate(tier1_ok):
            if card.degraded or judged is None:
                score = claim.confidence_score
            else:
                score = judged.get(idx, 0.0)
            if score >= self.grounding_threshold:
                verified.append(claim.model_copy(update={"confidence_score": score}))
            else:
                rejected.append(claim.model_copy(update={"confidence_score": score}))
        return verified, rejected

    @observe(
        name="anti-poisoning-verification-gate",
        as_type="guardrail",
        capture_input=False,
        capture_output=False,
    )
    def verify_by_card(
        self, evidence_cards: list[StructuredEvidenceCard]
    ) -> dict[str, tuple[list[EvidenceClaim], list[EvidenceClaim]]]:
        """Return ``{sub_query_id: (verified, rejected)}`` so callers see which sub-queries failed."""
        valid_chunk_ids: set[str] = {
            chunk_id for card in evidence_cards for chunk_id in card.retrieved_chunk_ids
        }
        per_card = {
            card.sub_query_id: self._verify_card(card, valid_chunk_ids) for card in evidence_cards
        }

        n_verified = sum(len(v) for v, _ in per_card.values())
        n_rejected = sum(len(r) for _, r in per_card.values())
        update_span_io(
            input_data={
                "evidence_cards_count": len(evidence_cards),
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
