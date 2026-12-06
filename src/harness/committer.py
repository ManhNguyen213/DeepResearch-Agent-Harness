"""Memory Committer: writes gate-approved claims to Temporal Semantic Memory (Tier 2).

Data Flow:
    ``HarnessState.pending_commit_claims`` (claims that passed the Verification Gate in this
    session) -> resolve ``valid_from`` (claim date, chunk ``published_date``, else session date)
    -> MCP tool ``commit_temporal_memory`` -> ``TemporalSemanticStore.commit_fact`` (SQLite +
    Qdrant) which supersedes older ACTIVE facts non-destructively.

Design Rationale:
    The committer is the *only* writer to long-term memory and it accepts nothing but claims that
    already went through ``VerificationGate``; facts that were merely read from memory by the
    Planner are never re-written. ``valid_from`` falls back claim date -> chunk ``published_date``
    -> session date, so verified facts from undated corpora still enter the timeline (ordered by
    when they were learned).
"""

import logging
import re
import sqlite3
from datetime import UTC, datetime

from src.harness import tools
from src.observability.tracing import observe, update_span_io
from src.schemas.evidence import EvidenceClaim

logger = logging.getLogger(__name__)

_DATE_RE = re.compile(r"^(\d{4})(?:-(\d{2}))?(?:-(\d{2}))?")
_ATTR_TEMPORAL_TOKEN_RE = re.compile(
    r"(?:^|_)(?:fy_?(?:19|20)\d{2}|q[1-4]_?(?:19|20)\d{2}|(?:19|20)\d{2})(?=$|_)",
    re.IGNORECASE,
)


def _strip_temporal_tokens_from_attribute(attribute: str) -> str:
    """Remove accidental fiscal-year/quarter tokens from ``attribute`` while preserving non-temporal names."""
    if not _ATTR_TEMPORAL_TOKEN_RE.search(attribute):
        return attribute
    cleaned = attribute
    while _ATTR_TEMPORAL_TOKEN_RE.search(cleaned):
        cleaned = _ATTR_TEMPORAL_TOKEN_RE.sub("_", cleaned)
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    return cleaned or attribute


class CommitReport:
    """Outcome of one commit pass."""

    def __init__(self) -> None:
        self.committed_ids: list[str] = []
        self.defaulted_date: int = 0
        self.failed: int = 0


class MemoryCommitter:
    """Commits verified claims to Temporal Semantic Memory with temporal conflict resolution."""

    @staticmethod
    def _iso_date(value: str | None) -> str | None:
        """Normalise ``YYYY`` / ``YYYY-MM`` / ``YYYY-MM-DD`` (and longer ISO strings) to a full date."""
        if not value:
            return None
        match = _DATE_RE.match(value.strip())
        if not match:
            return None
        year, month, day = match.groups()
        return f"{year}-{month or '01'}-{day or '01'}"

    def _resolve_valid_from(self, claim: EvidenceClaim) -> tuple[str, bool]:
        """Return ``(valid_from, defaulted)``.

        Order: the claim's own date, the source chunk's ``published_date``, and finally the
        session date. Undated corpora (e.g. Wikipedia) then order facts by when they were learned,
        which is what lets a later session supersede an earlier one.
        """
        date = self._iso_date(claim.valid_from)
        if date:
            return date, False
        try:
            chunk = tools.get_chunk_by_id(claim.source_chunk_id)
        except (RuntimeError, OSError, ValueError):
            chunk = None
        date = self._iso_date(chunk.get("published_date")) if chunk else None
        if date:
            return date, False
        return datetime.now(UTC).strftime("%Y-%m-%d"), True

    @observe(
        name="memory-committer",
        as_type="chain",
        capture_input=False,
        capture_output=False,
    )
    def commit(self, claims: list[EvidenceClaim]) -> CommitReport:
        """Commit each verified claim; never raises on a single bad claim."""
        report = CommitReport()
        for claim in claims:
            valid_from, defaulted = self._resolve_valid_from(claim)
            if defaulted:
                report.defaulted_date += 1
                logger.info(
                    "No date for %s/%s; using session date %s.", claim.entity, claim.attribute, valid_from
                )
            canonical_attr = _strip_temporal_tokens_from_attribute(claim.attribute)
            try:
                record = tools.commit_temporal_memory(
                    entity=claim.entity,
                    attribute=canonical_attr,
                    value=claim.value,
                    valid_from=valid_from,
                    source_chunk_id=claim.source_chunk_id,
                    confidence_score=claim.confidence_score,
                )
            except (sqlite3.Error, RuntimeError, OSError, ValueError) as exc:
                report.failed += 1
                logger.warning("Memory commit failed for %s/%s: %s", claim.entity, claim.attribute, exc)
                continue
            report.committed_ids.append(str(record["memory_id"]))

        update_span_io(
            input_data={"claims": len(claims)},
            output_data={
                "committed": len(report.committed_ids),
                "defaulted_date": report.defaulted_date,
                "failed": report.failed,
            },
        )
        return report
