"""LangGraph workflow assembly, invocation, and streaming entrypoints.

Strictly UI-agnostic: must never import Streamlit, FastAPI, or UI libraries.
"""

from __future__ import annotations

from typing import Any, Iterator

from langgraph.graph import END, START, StateGraph

from core.config import Settings, get_settings
from core.nodes import (
    make_clarification_node,
    make_domain_and_novelty_audit_node,
    make_input_guard_node,
    make_proposal_advisor_node,
    make_report_synthesizer_node,
    make_self_verification_node,
)
from core.state import AgentState
from core.tools import (
    ArtifactStore,
    EmbeddingClient,
    GeminiEmbeddingClient,
    GeminiLLMClient,
    LLMClient,
)


def _route_after_guard(state: AgentState) -> str:
    if state.get("route_decision") == "valid":
        return "domain_and_novelty_audit_node"
    return "clarification_node"


def _route_after_verification(state: AgentState) -> str:
    if state.get("verification_feedback", "").strip():
        return "proposal_advisor_node"
    return "report_synthesizer_node"


def build_graph(
    store: ArtifactStore | None = None,
    embed_client: EmbeddingClient | None = None,
    llm_client: LLMClient | None = None,
    settings: Settings | None = None,
    novelty_threshold_override: float | None = None,
):
    """Compile the LangGraph thesis advisor workflow with optional injected dependencies."""
    resolved_settings = settings or get_settings()
    resolved_store = store or ArtifactStore(settings=resolved_settings)
    resolved_embed = embed_client or GeminiEmbeddingClient(settings=resolved_settings)
    resolved_llm = llm_client or GeminiLLMClient(settings=resolved_settings)

    builder = StateGraph(AgentState)
    builder.add_node(
        "input_guard_node", make_input_guard_node(resolved_store, resolved_embed)
    )
    builder.add_node("clarification_node", make_clarification_node(resolved_store))
    builder.add_node(
        "domain_and_novelty_audit_node",
        make_domain_and_novelty_audit_node(resolved_store),
    )
    builder.add_node(
        "proposal_advisor_node", make_proposal_advisor_node(resolved_llm)
    )
    builder.add_node(
        "self_verification_node",
        make_self_verification_node(
            resolved_store,
            resolved_embed,
            novelty_threshold_override=novelty_threshold_override,
        ),
    )
    builder.add_node(
        "report_synthesizer_node",
        make_report_synthesizer_node(
            resolved_store,
            novelty_threshold_override=novelty_threshold_override,
        ),
    )

    builder.add_edge(START, "input_guard_node")
    builder.add_conditional_edges(
        "input_guard_node",
        _route_after_guard,
        {
            "domain_and_novelty_audit_node": "domain_and_novelty_audit_node",
            "clarification_node": "clarification_node",
        },
    )
    builder.add_edge("clarification_node", END)
    builder.add_edge("domain_and_novelty_audit_node", "proposal_advisor_node")
    builder.add_edge("proposal_advisor_node", "self_verification_node")
    builder.add_conditional_edges(
        "self_verification_node",
        _route_after_verification,
        {
            "proposal_advisor_node": "proposal_advisor_node",
            "report_synthesizer_node": "report_synthesizer_node",
        },
    )
    builder.add_edge("report_synthesizer_node", END)

    return builder.compile()


def make_initial_state(
    user_input: str,
    max_retries: int | None = None,
    settings: Settings | None = None,
) -> AgentState:
    """Create a cleanly initialized AgentState dictionary."""
    resolved_settings = settings or get_settings()
    raw_retries = resolved_settings.max_retries if max_retries is None else max_retries
    retries = min(2, max(0, int(raw_retries)))
    return {
        "user_input": user_input,
        "route_decision": "",
        "domain_similarity_score": 0.0,
        "query_embedding": [],
        "predicted_domain": "",
        "domain_confidence": 0.0,
        "top_similar_theses": [],
        "max_input_similarity": 0.0,
        "nearest_cluster": {},
        "critique": "",
        "research_gaps": [],
        "candidate_proposals": [],
        "verification_results": [],
        "retry_count": 0,
        "max_retries": retries,
        "verification_feedback": "",
        "clarification_message": "",
        "final_report": {},
        "trace_log": [],
        "api_calls_used": {"llm": 0, "embedding": 0},
    }


def run_agent(
    user_input: str,
    store: ArtifactStore | None = None,
    embed_client: EmbeddingClient | None = None,
    llm_client: LLMClient | None = None,
    settings: Settings | None = None,
    max_retries: int | None = None,
    novelty_threshold_override: float | None = None,
) -> AgentState:
    """Execute the full LangGraph workflow synchronously and return final state."""
    resolved_settings = settings or get_settings()
    graph = build_graph(
        store=store,
        embed_client=embed_client,
        llm_client=llm_client,
        settings=resolved_settings,
        novelty_threshold_override=novelty_threshold_override,
    )
    initial = make_initial_state(
        user_input=user_input,
        max_retries=max_retries,
        settings=resolved_settings,
    )
    return graph.invoke(initial)


def stream_agent(
    user_input: str,
    store: ArtifactStore | None = None,
    embed_client: EmbeddingClient | None = None,
    llm_client: LLMClient | None = None,
    settings: Settings | None = None,
    max_retries: int | None = None,
    novelty_threshold_override: float | None = None,
) -> Iterator[dict[str, Any]]:
    """Stream per-node state updates for real-time Live Agent Reasoning Trace."""
    resolved_settings = settings or get_settings()
    graph = build_graph(
        store=store,
        embed_client=embed_client,
        llm_client=llm_client,
        settings=resolved_settings,
        novelty_threshold_override=novelty_threshold_override,
    )
    initial = make_initial_state(
        user_input=user_input,
        max_retries=max_retries,
        settings=resolved_settings,
    )
    yield from graph.stream(initial, stream_mode="updates")
