"""Shared output contract for comparing Baseline 1, Baseline 2, and Proposed Agent Harness."""

from __future__ import annotations

import re

from pydantic import BaseModel, ConfigDict, Field

from src.observability.telemetry import RunTelemetry

_CITATION_RE = re.compile(r"\[(doc_[a-z0-9_]+)\]", re.IGNORECASE)
_BARE_DOC_ID_RE = re.compile(r"\b(doc_[a-z0-9_]+)\b", re.IGNORECASE)


def extract_cited_chunk_ids(text: str) -> list[str]:
    """Extract deterministic ``doc_*`` chunk citations from a synthesized report."""
    if not text:
        return []
    bracketed = [m.lower() for m in _CITATION_RE.findall(text)]
    bare = [m.lower() for m in _BARE_DOC_ID_RE.findall(text)]
    seen: list[str] = []
    for cid in bracketed + bare:
        if cid not in seen:
            seen.append(cid)
    return seen


class SystemRunOutput(BaseModel):
    """Unified execution result returned by any evaluated research system."""

    model_config = ConfigDict(extra="forbid")

    system_name: str
    session_id: str
    user_query: str
    final_report: str
    cited_chunk_ids: list[str] = Field(default_factory=list)
    retrieved_chunk_ids: list[str] = Field(default_factory=list)
    working_memory_tokens: int = Field(default=0, ge=0)
    steps_count: int = Field(default=1, ge=1)
    compaction_triggered: bool = Field(default=False)
    verified_claims_count: int = Field(default=0, ge=0)
    rejected_claims_count: int = Field(default=0, ge=0)
    telemetry: RunTelemetry
