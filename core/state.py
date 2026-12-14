"""Typed Pydantic schemas and LangGraph state definition.

Strictly UI-agnostic: must never import Streamlit, FastAPI, or UI libraries.
"""

from __future__ import annotations

from typing import Any, Literal, TypedDict

from pydantic import BaseModel, Field, field_validator


class ProposalItem(BaseModel):
    """Single Indonesian thesis proposal recommendation."""

    title: str = Field(..., min_length=5)
    method: str = Field(..., min_length=3)
    novelty_angle: str = Field(..., min_length=5)
    rationale: str = Field(..., min_length=5)


class AdvisorOutput(BaseModel):
    """Structured LLM output enforcing critique, gaps, and 3 proposals."""

    critique: str = Field(..., min_length=5)
    research_gaps: list[str] = Field(..., min_length=1)
    proposals: list[ProposalItem] = Field(..., min_length=3, max_length=3)

    @field_validator("proposals")
    @classmethod
    def check_exact_three_proposals(
        cls, value: list[ProposalItem]
    ) -> list[ProposalItem]:
        if len(value) != 3:
            raise ValueError(f"Expected exactly 3 proposals, got {len(value)}")
        return value


class TraceEvent(BaseModel):
    """Structured execution trace item for observability and live UI streaming."""

    step: int
    node: str
    tool_used: str
    status: str
    latency_ms: float
    summary_metrics: dict[str, Any] = Field(default_factory=dict)


class AgentState(TypedDict):
    """Full LangGraph workflow state."""

    user_input: str
    route_decision: Literal["valid", "too_vague", "off_topic", ""]
    domain_similarity_score: float
    query_embedding: list[float]
    predicted_domain: str
    domain_confidence: float
    top_similar_theses: list[dict[str, Any]]
    max_input_similarity: float
    nearest_cluster: dict[str, Any]
    critique: str
    research_gaps: list[str]
    candidate_proposals: list[dict[str, Any]]
    verification_results: list[dict[str, Any]]
    retry_count: int
    max_retries: int
    verification_feedback: str
    clarification_message: str
    final_report: dict[str, Any]
    trace_log: list[dict[str, Any]]
    api_calls_used: dict[str, int]
