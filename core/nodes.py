"""LangGraph node implementations with structured trace logging and budget guards.

Strictly UI-agnostic: must never import Streamlit, FastAPI, or UI libraries.
"""

from __future__ import annotations

import re
import time
from typing import Any, Callable

import numpy as np

from core.state import AgentState, TraceEvent
from core.text_utils import clean_text_for_embedding
from core.tools import (
    ArtifactStore,
    EmbeddingClient,
    LLMClient,
    check_cluster_saturation,
    classify_domain,
    get_low_saturation_clusters,
    search_similar_theses,
)

_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")

_SYSTEM_PROMPT = (
    "Anda adalah Penasihat Skripsi Akademik Teknik Informatika yang ketat terhadap orisinalitas "
    "dan bebas dari klaim tren tahunan. Tugas Anda adalah menganalisis ide skripsi pengguna "
    "berdasarkan domain klasifikasi, saturasi klaster penelitian, dan skripsi terdahulu yang paling "
    "mirip, lalu merumuskan kritik tajam, celah riset (research gaps), serta tepat 3 proposal judul "
    "skripsi baru berbahasa Indonesia yang spesifik, orisinal, dan realistis. "
    "JANGAN pernah mengklaim tren tahunan atau menyebut nama kampus tertentu."
)


def _append_trace(
    state: AgentState,
    node: str,
    tool_used: str,
    status: str,
    started_at: float,
    summary_metrics: dict[str, Any],
) -> list[dict[str, Any]]:
    latency_ms = round((time.perf_counter() - started_at) * 1000.0, 2)
    existing = list(state.get("trace_log", []))
    event = TraceEvent(
        step=len(existing) + 1,
        node=node,
        tool_used=tool_used,
        status=status,
        latency_ms=latency_ms,
        summary_metrics=summary_metrics,
    )
    existing.append(event.model_dump())
    return existing


def _is_meaningful_input(text: str) -> tuple[bool, int, str]:
    cleaned = clean_text_for_embedding(text, "")
    tokens = _TOKEN_RE.findall(cleaned.lower())
    if len(tokens) < 5:
        return (
            False,
            len(tokens),
            f"Input terlalu singkat ({len(tokens)} token alfanumerik; minimal 5 token).",
        )
    unique_tokens = set(tokens)
    alpha_tokens = [t for t in tokens if any(ch.isalpha() for ch in t) and len(t) >= 2]
    if len(unique_tokens) < 3 or len(alpha_tokens) < 3:
        return (
            False,
            len(tokens),
            "Input tampak berulang atau kurang bermakna (minimal 3 kata unik deskriptif).",
        )
    return True, len(tokens), "OK"


def make_input_guard_node(
    store: ArtifactStore, embed_client: EmbeddingClient
) -> Callable[[AgentState], dict[str, Any]]:
    def input_guard_node(state: AgentState) -> dict[str, Any]:
        t0 = time.perf_counter()
        user_input = state.get("user_input", "")
        calls = dict(state.get("api_calls_used", {"llm": 0, "embedding": 0}))

        ok, token_count, reason = _is_meaningful_input(user_input)
        if not ok:
            trace = _append_trace(
                state,
                node="input_guard_node",
                tool_used="deterministic_token_guard",
                status="too_vague",
                started_at=t0,
                summary_metrics={"token_count": token_count, "embedding_calls": 0},
            )
            return {
                "route_decision": "too_vague",
                "domain_similarity_score": 0.0,
                "query_embedding": [],
                "clarification_message": (
                    f"{reason} Mohon tuliskan topik atau draf judul/abstrak skripsi "
                    "Informatika minimal satu kalimat utuh beserta metode atau objek kajiannya."
                ),
                "api_calls_used": calls,
                "trace_log": trace,
            }

        cleaned = clean_text_for_embedding(user_input, "")
        vecs, emb_calls = embed_client.embed_texts([cleaned])
        calls["embedding"] = calls.get("embedding", 0) + emb_calls
        q_vec = vecs[0]

        calibration = store.get_calibration()
        domain_floor = float(calibration["recommended_thresholds"]["domain_floor"])
        sim_res = search_similar_theses(q_vec, store, top_k=1)
        domain_sim = float(sim_res["max_similarity"])

        if domain_sim < domain_floor:
            trace = _append_trace(
                state,
                node="input_guard_node",
                tool_used="gemini_embedding + cosine_domain_floor",
                status="off_topic",
                started_at=t0,
                summary_metrics={
                    "token_count": token_count,
                    "domain_similarity_score": domain_sim,
                    "domain_floor": domain_floor,
                    "embedding_calls": emb_calls,
                },
            )
            return {
                "route_decision": "off_topic",
                "domain_similarity_score": domain_sim,
                "query_embedding": q_vec.tolist(),
                "clarification_message": (
                    f"Topik Anda memiliki kemiripan semantik rendah terhadap korpus skripsi "
                    f"Teknik Informatika ({domain_sim:.4f} < ambang batas domain {domain_floor:.4f}). "
                    "Sistem ini khusus mendampingi perumusan topik riset Informatika/Komputasi."
                ),
                "api_calls_used": calls,
                "trace_log": trace,
            }

        trace = _append_trace(
            state,
            node="input_guard_node",
            tool_used="gemini_embedding + cosine_domain_floor",
            status="valid",
            started_at=t0,
            summary_metrics={
                "token_count": token_count,
                "domain_similarity_score": domain_sim,
                "domain_floor": domain_floor,
                "embedding_calls": emb_calls,
            },
        )
        return {
            "route_decision": "valid",
            "domain_similarity_score": domain_sim,
            "query_embedding": q_vec.tolist(),
            "clarification_message": "",
            "api_calls_used": calls,
            "trace_log": trace,
        }

    return input_guard_node


def make_clarification_node(
    store: ArtifactStore,
) -> Callable[[AgentState], dict[str, Any]]:
    def clarification_node(state: AgentState) -> dict[str, Any]:
        t0 = time.perf_counter()
        low_clusters = get_low_saturation_clusters(store, top_n=3)
        route = state.get("route_decision", "too_vague")
        base_msg = state.get("clarification_message", "")

        suggestions_lines = [
            f"- Klaster {c['cluster_id']} ({c['saturation_tier']} saturation, {c['doc_count']} skripsi): "
            + ", ".join(c["keywords"][:6])
            for c in low_clusters
        ]
        full_msg = (
            f"{base_msg}\n\n"
            "Sebagai inspirasi, berikut klaster topik Informatika dengan tingkat kejenuhan rendah:\n"
            + ("\n".join(suggestions_lines) if suggestions_lines else "- (Data klaster belum tersedia)")
        )

        trace = _append_trace(
            state,
            node="clarification_node",
            tool_used="get_low_saturation_clusters",
            status=route,
            started_at=t0,
            summary_metrics={
                "suggested_clusters_count": len(low_clusters),
                "llm_calls": 0,
                "embedding_calls": 0,
            },
        )
        report = {
            "status": "clarification_required",
            "route_decision": route,
            "domain_similarity_score": state.get("domain_similarity_score", 0.0),
            "clarification_message": full_msg,
            "suggested_low_saturation_clusters": low_clusters,
            "api_calls_used": state.get("api_calls_used", {"llm": 0, "embedding": 0}),
            "trace_log": trace,
        }
        return {
            "clarification_message": full_msg,
            "final_report": report,
            "trace_log": trace,
        }

    return clarification_node


def make_domain_and_novelty_audit_node(
    store: ArtifactStore,
) -> Callable[[AgentState], dict[str, Any]]:
    def domain_and_novelty_audit_node(state: AgentState) -> dict[str, Any]:
        t0 = time.perf_counter()
        q_vec = np.asarray(state["query_embedding"], dtype=np.float32)

        predicted_domain, domain_conf, _ = classify_domain(
            state["user_input"], store
        )
        sim_res = search_similar_theses(q_vec, store, top_k=5)
        cluster_info = check_cluster_saturation(q_vec, store)

        trace = _append_trace(
            state,
            node="domain_and_novelty_audit_node",
            tool_used="classify_domain + search_similar_theses + check_cluster_saturation",
            status="audited",
            started_at=t0,
            summary_metrics={
                "predicted_domain": predicted_domain,
                "domain_confidence": domain_conf,
                "max_input_similarity": sim_res["max_similarity"],
                "cluster_id": cluster_info["cluster_id"],
                "saturation_tier": cluster_info["saturation_tier"],
                "embedding_reused": True,
            },
        )
        return {
            "predicted_domain": predicted_domain,
            "domain_confidence": domain_conf,
            "top_similar_theses": sim_res["matches"],
            "max_input_similarity": sim_res["max_similarity"],
            "nearest_cluster": cluster_info,
            "trace_log": trace,
        }

    return domain_and_novelty_audit_node


def make_proposal_advisor_node(
    llm_client: LLMClient,
) -> Callable[[AgentState], dict[str, Any]]:
    def proposal_advisor_node(state: AgentState) -> dict[str, Any]:
        t0 = time.perf_counter()
        calls = dict(state.get("api_calls_used", {"llm": 0, "embedding": 0}))
        retry_count = int(state.get("retry_count", 0))
        cluster = state.get("nearest_cluster", {})
        top_matches = state.get("top_similar_theses", [])
        feedback = state.get("verification_feedback", "").strip()

        matches_text = "\n".join(
            f"- [{m['similarity']:.4f}] {m['title']} (Domain: {m['predicted_domain']})"
            for m in top_matches
        )
        feedback_section = (
            f"\n\nPERINGATAN VERIFIKASI ULANG (Revisi #{retry_count}):\n{feedback}\n"
            "WAJIB ubah pendekatan, metode, atau sudut kebaruan pada proposal yang bertabrakan "
            "agar menjauh secara signifikan dari judul skripsi terdahulu di atas."
            if feedback
            else ""
        )

        user_prompt = (
            f"Ide/Topik Pengguna: {state['user_input']}\n"
            f"Prediksi Domain (LinearSVC): {state.get('predicted_domain', '')} "
            f"(confidence={state.get('domain_confidence', 0.0):.4f})\n"
            f"Klaster Terdekat: Klaster {cluster.get('cluster_id', -1)} | "
            f"Saturasi={cluster.get('saturation_tier', 'Unknown')} "
            f"({cluster.get('doc_count', 0)} dokumen) | "
            f"Kata kunci klaster: {', '.join(cluster.get('keywords', []))}\n"
            f"Top-5 Skripsi Terdekat di Korpus:\n{matches_text}"
            f"{feedback_section}\n\n"
            "Hasilkan JSON sesuai skema: critique, research_gaps, dan tepat 3 proposals "
            "(masing-masing berisi title, method, novelty_angle, rationale)."
        )

        advisor_out = llm_client.generate_structured(_SYSTEM_PROMPT, user_prompt)
        calls["llm"] = calls.get("llm", 0) + 1
        proposals_dicts = [p.model_dump() for p in advisor_out.proposals]

        trace = _append_trace(
            state,
            node="proposal_advisor_node",
            tool_used="gemini_structured_llm",
            status=f"generated_attempt_{retry_count + 1}",
            started_at=t0,
            summary_metrics={
                "retry_count": retry_count,
                "proposal_count": len(proposals_dicts),
                "has_feedback": bool(feedback),
                "llm_calls_total": calls["llm"],
            },
        )
        return {
            "critique": advisor_out.critique,
            "research_gaps": list(advisor_out.research_gaps),
            "candidate_proposals": proposals_dicts,
            "api_calls_used": calls,
            "trace_log": trace,
        }

    return proposal_advisor_node


def make_self_verification_node(
    store: ArtifactStore,
    embed_client: EmbeddingClient,
    novelty_threshold_override: float | None = None,
) -> Callable[[AgentState], dict[str, Any]]:
    def self_verification_node(state: AgentState) -> dict[str, Any]:
        t0 = time.perf_counter()
        calls = dict(state.get("api_calls_used", {"llm": 0, "embedding": 0}))
        proposals = list(state.get("candidate_proposals", []))
        retry_count = int(state.get("retry_count", 0))
        max_retries = int(state.get("max_retries", 2))

        calibration = store.get_calibration()
        novelty_threshold = (
            float(novelty_threshold_override)
            if novelty_threshold_override is not None
            else float(calibration["recommended_thresholds"]["novelty_threshold"])
        )

        combined_texts = [
            clean_text_for_embedding(
                p["title"], f"{p.get('method', '')} {p.get('novelty_angle', '')}"
            )
            for p in proposals
        ]
        vecs, emb_calls = embed_client.embed_texts(combined_texts)
        calls["embedding"] = calls.get("embedding", 0) + emb_calls

        verification_results: list[dict[str, Any]] = []
        collisions: list[dict[str, Any]] = []

        for idx, (prop, p_vec) in enumerate(zip(proposals, vecs)):
            sim_res = search_similar_theses(p_vec, store, top_k=1)
            max_sim = float(sim_res["max_similarity"])
            top_match = sim_res["matches"][0] if sim_res["matches"] else {}
            passed = max_sim < novelty_threshold

            item = {
                "proposal_index": idx,
                "title": prop["title"],
                "max_similarity": max_sim,
                "novelty_threshold": novelty_threshold,
                "passed": passed,
                "colliding_thesis_title": top_match.get("title", ""),
                "colliding_thesis_no": top_match.get("no"),
                "status_badge": "Verified Novel" if passed else "Collision Detected",
            }
            verification_results.append(item)
            if not passed:
                collisions.append(item)

        all_passed = len(collisions) == 0

        if all_passed:
            next_retry = retry_count
            feedback = ""
            status = "all_verified_novel"
        elif retry_count < max_retries:
            next_retry = retry_count + 1
            feedback_lines = [
                f"- Proposal '{c['title']}' terlalu mirip dengan skripsi '{c['colliding_thesis_title']}' "
                f"(skor={c['max_similarity']:.4f} >= ambang batas={novelty_threshold:.4f})."
                for c in collisions
            ]
            feedback = "\n".join(feedback_lines)
            status = f"retry_triggered_{next_retry}"
        else:
            next_retry = retry_count
            feedback = ""
            for res in verification_results:
                if not res["passed"]:
                    res["status_badge"] = "Best-Effort (Near Existing Work)"
            status = "max_retries_reached"

        trace = _append_trace(
            state,
            node="self_verification_node",
            tool_used="batched_gemini_embedding + search_similar_theses",
            status=status,
            started_at=t0,
            summary_metrics={
                "novelty_threshold": novelty_threshold,
                "proposal_max_similarities": [
                    r["max_similarity"] for r in verification_results
                ],
                "collisions_count": len(collisions),
                "retry_count_after": next_retry,
                "embedding_calls_this_step": emb_calls,
            },
        )
        return {
            "verification_results": verification_results,
            "retry_count": next_retry,
            "verification_feedback": feedback,
            "api_calls_used": calls,
            "trace_log": trace,
        }

    return self_verification_node


def make_report_synthesizer_node(
    store: ArtifactStore,
    novelty_threshold_override: float | None = None,
) -> Callable[[AgentState], dict[str, Any]]:
    def report_synthesizer_node(state: AgentState) -> dict[str, Any]:
        t0 = time.perf_counter()
        proposals = list(state.get("candidate_proposals", []))
        verifications = list(state.get("verification_results", []))
        calibration = store.get_calibration()
        thresholds = dict(calibration.get("recommended_thresholds", {}))
        if novelty_threshold_override is not None:
            thresholds["novelty_threshold"] = float(novelty_threshold_override)

        merged_proposals: list[dict[str, Any]] = []
        for idx, prop in enumerate(proposals):
            v = verifications[idx] if idx < len(verifications) else {}
            merged_proposals.append(
                {
                    **prop,
                    "max_similarity": v.get("max_similarity"),
                    "colliding_thesis_title": v.get("colliding_thesis_title", ""),
                    "passed_novelty": v.get("passed", False),
                    "status_badge": v.get("status_badge", "Unverified"),
                }
            )

        trace = _append_trace(
            state,
            node="report_synthesizer_node",
            tool_used="deterministic_report_assembler",
            status="completed",
            started_at=t0,
            summary_metrics={
                "retry_count": state.get("retry_count", 0),
                "api_calls_used": state.get("api_calls_used", {}),
                "verified_novel_count": sum(
                    1 for p in merged_proposals if p["status_badge"] == "Verified Novel"
                ),
            },
        )

        final_report = {
            "status": "completed",
            "user_input": state.get("user_input", ""),
            "domain_prediction": {
                "domain": state.get("predicted_domain", ""),
                "confidence": state.get("domain_confidence", 0.0),
                "domain_similarity_score": state.get("domain_similarity_score", 0.0),
            },
            "cluster_saturation": state.get("nearest_cluster", {}),
            "max_input_similarity": state.get("max_input_similarity", 0.0),
            "top_similar_theses": state.get("top_similar_theses", []),
            "critique": state.get("critique", ""),
            "research_gaps": state.get("research_gaps", []),
            "proposals": merged_proposals,
            "thresholds": {
                "domain_floor": thresholds.get("domain_floor"),
                "novelty_threshold": thresholds.get("novelty_threshold"),
            },
            "retry_count": state.get("retry_count", 0),
            "max_retries": state.get("max_retries", 2),
            "api_calls_used": state.get("api_calls_used", {"llm": 0, "embedding": 0}),
            "trace_log": trace,
        }
        return {
            "final_report": final_report,
            "trace_log": trace,
        }

    return report_synthesizer_node
