"""Shared immutable result contract for all compute-matched and official baselines (R13, U7)."""

from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from witness_rag.contracts.clauses import DomainId, OutputMode
from witness_rag.contracts.sanitizer import sanitize_value
from witness_rag.contracts.witness import CompletionStatus, WitnessArtifact


class BaselineRunResult(BaseModel):
    """Unified immutable output emitted by every retrieval baseline for fair evaluation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    baseline_name: str = Field(min_length=1)
    query_id: str = Field(min_length=1)
    db_snapshot_id: str = Field(min_length=1)
    output_mode: OutputMode
    completion_status: CompletionStatus
    ranked_candidates: tuple[DomainId, ...] = Field(default=())
    exact_rows: tuple[dict[str, Any], ...] = Field(default=())
    generated_cypher: str | None = None
    witness_artifact: WitnessArtifact | None = None
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    thinking_tokens: int = Field(default=0, ge=0)
    embedding_tokens: int = Field(default=0, ge=0)
    db_calls: int = Field(default=0, ge=0)
    steps_used: int = Field(default=0, ge=0)
    n_trajectories: int = Field(default=1, ge=1)
    llm_latency_ms: float = Field(default=0.0, ge=0.0)
    db_latency_ms: float = Field(default=0.0, ge=0.0)
    metadata: dict[str, Any] = Field(default_factory=dict)

    def to_safe_dict(self) -> dict[str, Any]:
        """Serialize to a sanitized JSON-safe dict with zero credential leakage (R14)."""
        raw = self.model_dump(mode="json")
        sanitized = sanitize_value(raw)
        assert isinstance(sanitized, dict)
        return sanitized

    def to_jsonl(self) -> str:
        """Serialize to a single sanitized JSONL line."""
        return json.dumps(self.to_safe_dict(), ensure_ascii=False, sort_keys=True)
