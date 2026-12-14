"""Warm Academic Editorial Streamlit UI for Agentic Campus (Phase 3.6).

Strictly presentation-only: delegates all routing, ML/vector tools, and
LLM/embedding calls to `core/`. Isolates simulation fallback inside
`app/mock_preview.py` and HTML/SVG renderers inside `app/ui_components.py`.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import streamlit as st
import streamlit.components.v1 as components

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.mock_preview import PREVIEW_PRESETS, build_mock_preview_bundle
from app.ui_components import (
    EDITORIAL_CSS,
    SATURATION_ID,
    compact_html,
    esc,
    human_step_summary,
    pct,
    render_animated_workflow_html,
    render_empty_state_html,
    render_similarity_gauge_svg,
    stage_title,
    status_pill_info,
    tool_title,
)


def _render_html(markup: str) -> None:
    """Render compacted HTML block safely via st.markdown without blank-line breaks."""
    st.markdown(compact_html(markup), unsafe_allow_html=True)
from core.config import Settings, get_settings
from core.graph import stream_agent
from core.tools import ArtifactStore

st.set_page_config(
    page_title="Agentic Campus — Uji Kebaruan Skripsi TI",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def _check_live_readiness(settings: Settings) -> dict[str, Any]:
    required = {
        "domain_classifier.joblib": settings.domain_classifier_path,
        "embeddings.npy": settings.embeddings_path,
        "kmeans_clusters.joblib": settings.kmeans_clusters_path,
        "cluster_summary.json": settings.cluster_summary_path,
        "corpus_index.csv": settings.corpus_index_path,
        "calibration.json": settings.calibration_path,
    }
    missing = [name for name, path in required.items() if not path.exists()]
    has_key = settings.gemini_api_key is not None
    if not has_key:
        missing.append("GEMINI_API_KEY (.env)")

    ckpt_info: tuple[int, int] | None = None
    ckpt_path = settings.artifacts_dir / "embeddings_checkpoint.npz"
    if ckpt_path.exists():
        try:
            ckpt = np.load(ckpt_path, allow_pickle=False)
            ckpt_info = (int(ckpt["next_idx"]), int(ckpt["vectors"].shape[0]))
        except Exception:
            ckpt_info = None

    return {
        "live_ready": len(missing) == 0,
        "missing": missing,
        "has_key": has_key,
        "checkpoint": ckpt_info,
    }


def _load_classifier_oof_f1(settings: Settings) -> float:
    path = settings.classifier_metrics_path
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return float(data["chosen_metrics"]["oof_macro_f1"])
        except Exception:
            pass
    return 0.8579


def _plain_input_verdict(init_sim_pct: int, sat_raw: str, retries: int) -> str:
    if init_sim_pct >= 75 or sat_raw == "High":
        density = "klaster riset yang padat" if sat_raw == "High" else "kemiripan cukup tinggi"
        return (
            f"Ide awal Anda memiliki kemiripan {init_sim_pct}% dengan arsip lama ({density}) — "
            "agen telah merumuskan 3 sudut pandang baru yang lebih aman diajukan."
        )
    if retries > 0:
        return (
            f"Ide awal Anda memiliki kemiripan {init_sim_pct}% dengan arsip; agen sempat "
            f"mendeteksi tumpang tindih pada usulan awal dan menyempurnakannya dalam {retries}x revisi otomatis."
        )
    return (
        f"Ide awal Anda relatif segar dengan kemiripan {init_sim_pct}% terhadap arsip lama — "
        "agen menyiapkan 3 variasi judul untuk memperkuat kontribusi riset Anda."
    )


def _plain_proposal_verdict(sim_pct: int, thr_pct: int, passed: bool) -> str:
    margin = thr_pct - sim_pct
    if passed:
        return (
            f"Skor {sim_pct}% berada {margin} poin di bawah batas aman ({thr_pct}%) — "
            "sudut metode dan objek penelitian dinilai cukup berbeda dari arsip yang ada sehingga layak diajukan."
        )
    return (
        f"Skor {sim_pct}% masih menyentuh atau melampaui batas aman ({thr_pct}%) — "
        "disarankan menajamkan studi kasus atau variasi dataset sebelum diajukan ke dosen pembimbing."
    )


def _format_report_markdown(report: dict[str, Any]) -> str:
    if report.get("status") == "clarification_required":
        clusters = report.get("suggested_low_saturation_clusters", [])
        cluster_md = "\n".join(
            f"- **Klaster {c['cluster_id']}** ({SATURATION_ID.get(c['saturation_tier'], c['saturation_tier'])}, {c['doc_count']} skripsi): "
            + ", ".join(c.get("keywords", []))
            for c in clusters
        )
        return (
            "# Agentic Campus — Laporan Panduan Topik\n\n"
            f"- **Keputusan Guard:** `{report.get('route_decision')}`\n"
            f"- **Kemiripan Domain:** `{pct(report.get('domain_similarity_score'))}%`\n\n"
            f"## Penjelasan\n{report.get('clarification_message', '')}\n\n"
            f"## Klaster Riset yang Masih Jarang Diteliti\n{cluster_md}\n"
        )

    dom = report.get("domain_prediction", {})
    clus = report.get("cluster_saturation", {})
    calls = report.get("api_calls_used", {})
    thresh = report.get("thresholds", {})
    thr_pct = pct(thresh.get("novelty_threshold", 0.80))

    lines = [
        "# Agentic Campus — Laporan Analisis & Rekomendasi Skripsi",
        "",
        "## Ringkasan Audit",
        f"- **Ide Pengguna:** {report.get('user_input', '')}",
        f"- **Bidang Riset:** {dom.get('domain', '')} (Keyakinan {pct(dom.get('confidence'))}%)",
        f"- **Kemiripan Awal:** {pct(report.get('max_input_similarity'))}%",
        f"- **Kepadatan Klaster:** {SATURATION_ID.get(str(clus.get('saturation_tier', 'Medium')), 'Sedang')} ({clus.get('doc_count', 0)} skripsi)",
        f"- **Uji Mandiri:** {report.get('retry_count', 0)}x revisi otomatis",
        f"- **API Calls Used:** LLM={calls.get('llm', 0)}, Embedding={calls.get('embedding', 0)}",
        "",
        "## Kritik Jujur & Celah Riset",
        report.get("critique", ""),
        "",
    ]
    for g in report.get("research_gaps", []):
        lines.append(f"- {g}")

    lines.extend(["", "## 3 Usulan Judul Skripsi"])
    for idx, prop in enumerate(report.get("proposals", []), 1):
        badge_raw = prop.get("status_badge", "")
        badge_id = "Terverifikasi Baru" if badge_raw == "Verified Novel" else "Mendekati Arsip"
        lines.extend(
            [
                f"### {idx}. {prop.get('title', '')}",
                f"- **Status:** {badge_id}",
                f"- **Kemiripan Tertinggi:** {pct(prop.get('max_similarity'))}% (Batas Aman: < {thr_pct}%)",
                f"- **Pembanding Terdekat:** {prop.get('colliding_thesis_title', '-')}",
                f"- **Metode:** {prop.get('method', '')}",
                f"- **Sudut Kebaruan:** {prop.get('novelty_angle', '')}",
                f"- **Alasan Akademis:** {prop.get('rationale', '')}",
                "",
            ]
        )
    return "\n".join(lines)


def _set_prompt_callback(text: str) -> None:
    st.session_state["user_input_box"] = text


def _reset_slider_callback(calibrated_val: float) -> None:
    st.session_state["novelty_threshold_slider"] = calibrated_val


def _render_results_tab(run_data: dict[str, Any]) -> None:
    report = run_data["final_report"]

    if report.get("status") == "clarification_required":
        route = str(report.get("route_decision", "too_vague"))
        reason_title = (
            "Ide Masih Terlalu Singkat atau Umum"
            if route == "too_vague"
            else "Topik Terdeteksi di Luar Ruang Lingkup Teknik Informatika"
        )
        msg_html = esc(report.get("clarification_message", "")).replace("\n", "<br>")
        _render_html(
            f"""
            <div class="ac-alert-calm">
                <span class="ac-pill pill-forest">Panduan Penyempurnaan Ide</span>
                <h3 style="font-family:'Newsreader',Georgia,serif;margin:0.45rem 0 0.35rem 0;color:#1C1917;">
                    {esc(reason_title)}
                </h3>
                <p style="margin:0;color:#57534E;font-size:0.93rem;line-height:1.6;">{msg_html}</p>
            </div>
            """
        )

        clusters = report.get("suggested_low_saturation_clusters", [])
        if clusters:
            _render_html(
                "<h4 style='font-family:Newsreader,Georgia,serif;margin:0.4rem 0 0.5rem 0;color:#1C1917;'>"
                "Klaster Riset yang Masih Jarang Diteliti</h4>"
            )
            cols = st.columns(len(clusters))
            for col, clus in zip(cols, clusters):
                sat_id = SATURATION_ID.get(str(clus.get("saturation_tier", "Low")), "Rendah")
                kw_html = " ".join(
                    f'<span class="ac-pill pill-forest" style="margin:0.15rem 0.15rem 0 0;">{esc(k)}</span>'
                    for k in clus.get("keywords", [])[:6]
                )
                with col:
                    _render_html(
                        f"""
                        <div class="ac-card">
                            <div style="display:flex;justify-content:space-between;align-items:center;gap:0.4rem;">
                                <strong style="color:#1C1917;">Klaster #{int(clus['cluster_id'])}</strong>
                                <span class="ac-pill pill-novel">Kepadatan {esc(sat_id)}</span>
                            </div>
                            <p class="ac-mono" style="font-size:0.78rem;color:#57534E;margin:0.35rem 0 0.6rem 0;">
                                {int(clus['doc_count'])} skripsi di arsip
                            </p>
                            <div>{kw_html}</div>
                        </div>
                        """
                    )
        return

    # Full analysis path
    dom = report.get("domain_prediction", {})
    clus = report.get("cluster_saturation", {})
    thresh = report.get("thresholds", {})
    proposals = report.get("proposals", [])
    thr_val = float(thresh.get("novelty_threshold") or run_data.get("threshold_used") or 0.80)
    thr_pct = pct(thr_val)

    verified_count = sum(
        1 for p in proposals if p.get("status_badge") == "Verified Novel"
    )
    retries = int(report.get("retry_count", 0))
    sat_raw = str(clus.get("saturation_tier", "Medium"))
    sat_id = SATURATION_ID.get(sat_raw, sat_raw)
    sat_pill_cls = (
        "pill-reject"
        if sat_raw == "High"
        else ("pill-warn" if sat_raw == "Medium" else "pill-novel")
    )

    if verified_count == len(proposals) and len(proposals) > 0:
        verdict_badge = f"{verified_count} Usulan Terverifikasi Baru"
        verdict_pill = "pill-novel"
    else:
        verdict_badge = "Tersedia Rekomendasi Terbaik"
        verdict_pill = "pill-warn"

    domain_name = str(dom.get("domain", "-"))
    domain_conf_pct = pct(dom.get("confidence", 0.0))
    init_sim_pct = pct(report.get("max_input_similarity", 0.0))
    cluster_docs = int(clus.get("doc_count", 0))
    hero_verdict = _plain_input_verdict(init_sim_pct, sat_raw, retries)

    # 3-Second Editorial Verdict Hero Card
    _render_html(
        f"""
        <div class="ac-hero">
            <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;">
                <span class="ac-pill {verdict_pill}">{esc(verdict_badge)}</span>
                <span class="ac-pill pill-forest ac-mono">Keyakinan Bidang {domain_conf_pct}%</span>
            </div>
            <div class="ac-domain-serif">{esc(domain_name)}</div>
            <p style="margin:0;color:#44403C;font-size:0.95rem;line-height:1.55;">
                {esc(hero_verdict)}
            </p>
            <div class="ac-stat-grid">
                <div class="ac-stat-box">
                    <div class="ac-stat-label">Kemiripan Awal</div>
                    <div class="ac-stat-val">{init_sim_pct}%</div>
                </div>
                <div class="ac-stat-box">
                    <div class="ac-stat-label">Kepadatan Klaster</div>
                    <div class="ac-stat-val" style="font-family:'Plus Jakarta Sans',sans-serif;">
                        <span class="ac-pill {sat_pill_cls}">{esc(sat_id)}</span>
                        <span class="ac-mono" style="font-size:0.82rem;color:#57534E;margin-left:0.35rem;">{cluster_docs} dok</span>
                    </div>
                </div>
                <div class="ac-stat-box">
                    <div class="ac-stat-label">Uji Mandiri</div>
                    <div class="ac-stat-val">{retries}x revisi</div>
                </div>
            </div>
        </div>
        """
    )

    _render_html(
        "<h4 style='font-family:Newsreader,Georgia,serif;font-size:1.3rem;margin:0.3rem 0 0.55rem 0;color:#1C1917;'>"
        "3 Rekomendasi Usulan Judul Terverifikasi</h4>"
    )

    for idx, prop in enumerate(proposals, 1):
        badge_raw = str(prop.get("status_badge", ""))
        is_verified = badge_raw == "Verified Novel"
        badge_label = "Terverifikasi Baru" if is_verified else "Mendekati Arsip"
        badge_cls = "pill-novel" if is_verified else "pill-warn"

        sim_val = float(prop.get("max_similarity") or 0.0)
        sim_pct = pct(sim_val)
        passed = sim_val < thr_val
        gauge_svg = render_similarity_gauge_svg(sim_pct, thr_pct, passed=passed)
        verdict_note = _plain_proposal_verdict(sim_pct, thr_pct, passed=passed)
        closest_title = str(prop.get("colliding_thesis_title", "-") or "-")

        _render_html(
            f"""
            <div class="ac-card">
                <div style="display:flex;justify-content:space-between;align-items:center;gap:0.5rem;flex-wrap:wrap;">
                    <span class="ac-mono" style="font-size:0.78rem;color:#57534E;font-weight:600;">USULAN 0{idx}</span>
                    <span class="ac-pill {badge_cls}">{esc(badge_label)}</span>
                </div>
                <div class="ac-proposal-title">{esc(prop.get('title', ''))}</div>
                <div style="display:flex;justify-content:space-between;align-items:center;font-size:0.82rem;color:#44403C;font-weight:600;">
                    <span>Kemiripan Tertinggi: <span class="ac-mono">{sim_pct}%</span></span>
                    <span class="ac-mono" style="color:#57534E;">Batas Aman: &lt; {thr_pct}%</span>
                </div>
                {gauge_svg}
                <div class="ac-verdict-note">{esc(verdict_note)}</div>
                <div style="font-size:0.9rem;color:#1C1917;line-height:1.6;">
                    <div><strong>Metode:</strong> {esc(prop.get('method', ''))}</div>
                    <div><strong>Sudut Kebaruan:</strong> {esc(prop.get('novelty_angle', ''))}</div>
                    <div><strong>Alasan Akademis:</strong> {esc(prop.get('rationale', ''))}</div>
                </div>
                <div style="font-size:0.81rem;color:#57534E;margin-top:0.6rem;padding-top:0.5rem;border-top:1px solid #EFECE4;">
                    Pembanding terdekat di arsip: <em>{esc(closest_title)}</em>
                </div>
            </div>
            """
        )

    # Honest Critique & Research Gaps
    gaps_li = "".join(
        f"<li style='margin-bottom:0.3rem;'>{esc(g)}</li>"
        for g in report.get("research_gaps", [])
    )
    _render_html(
        f"""
        <div class="ac-card">
            <h4 style="font-family:'Newsreader',Georgia,serif;margin:0 0 0.45rem 0;color:#1C1917;">
                Kritik Jujur &amp; Celah Riset
            </h4>
            <p style="margin:0 0 0.65rem 0;color:#44403C;font-size:0.92rem;line-height:1.6;">
                {esc(report.get('critique', ''))}
            </p>
            <ul style="margin:0;padding-left:1.25rem;color:#1C1917;font-size:0.9rem;line-height:1.55;">
                {gaps_li}
            </ul>
        </div>
        """
    )

    # Top-5 Reference Theses
    top_theses = report.get("top_similar_theses", [])
    if top_theses:
        rows_html = []
        for idx, item in enumerate(top_theses, 1):
            sim_p = pct(item.get("similarity", 0.0))
            rows_html.append(
                f"""
                <div style="padding:0.65rem 0;border-bottom:1px solid #EFECE4;display:flex;justify-content:space-between;gap:1rem;align-items:flex-start;">
                    <div style="flex:1;min-width:0;">
                        <div style="font-weight:600;color:#1C1917;line-height:1.45;word-break:break-word;">
                            {idx}. {esc(item.get('title', ''))}
                        </div>
                        <div style="font-size:0.81rem;color:#57534E;margin-top:0.2rem;">
                            {esc(item.get('predicted_domain', '-'))}
                        </div>
                    </div>
                    <span class="ac-pill pill-stone ac-mono" style="white-space:nowrap;">{sim_p}% mirip</span>
                </div>
                """
            )
        _render_html(
            f"""
            <div class="ac-card">
                <h4 style="font-family:'Newsreader',Georgia,serif;margin:0 0 0.35rem 0;color:#1C1917;">
                    Top-5 Arsip Skripsi Pembanding
                </h4>
                {"".join(rows_html)}
            </div>
            """
        )

    dl1, dl2 = st.columns(2)
    dl1.download_button(
        "Unduh Laporan (Markdown)",
        data=_format_report_markdown(report),
        file_name="agentic_campus_report.md",
        mime="text/markdown",
        use_container_width=True,
    )
    dl2.download_button(
        "Unduh Laporan (JSON)",
        data=json.dumps(report, indent=2, ensure_ascii=False),
        file_name="agentic_campus_report.json",
        mime="application/json",
        use_container_width=True,
    )


def _render_demo_tab(run_data: dict[str, Any]) -> None:
    trace_log = run_data.get("trace_log", [])
    feedbacks = run_data.get("verification_feedbacks", [])
    report = run_data.get("final_report", {})
    calls = run_data.get("api_calls_used", {"llm": 0, "embedding": 0})
    thr_used = float(run_data.get("threshold_used", 0.80))
    retries = int(report.get("retry_count", 0))

    # Interactive Animated Workflow Diagram
    workflow_html = render_animated_workflow_html(trace_log, retry_count=retries)
    components.html(workflow_html, height=232, scrolling=False)

    _render_html(
        "<h4 style='font-family:Newsreader,Georgia,serif;margin:0.5rem 0 0.5rem 0;color:#1C1917;'>"
        "Linimasa Audit Agen</h4>"
    )

    for idx, ev in enumerate(trace_log):
        stage = stage_title(str(ev.get("node", "")))
        tool = tool_title(str(ev.get("tool_used", "")))
        pill_txt, pill_cls = status_pill_info(str(ev.get("status", "")))
        summary = human_step_summary(ev)
        latency = float(ev.get("latency_ms", 0.0))

        _render_html(
            f"""
            <div class="ac-stepper-item">
                <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.4rem;">
                    <strong style="color:#1C1917;">Langkah {int(ev.get('step', idx + 1))}: {esc(stage)}</strong>
                    <div>
                        <span class="ac-pill {pill_cls}">{esc(pill_txt)}</span>
                        <span class="ac-mono" style="font-size:0.78rem;color:#57534E;margin-left:0.45rem;">{latency:.1f} ms</span>
                    </div>
                </div>
                <div style="font-size:0.82rem;color:#57534E;margin-top:0.2rem;">Alat: {esc(tool)}</div>
                <div style="margin-top:0.35rem;color:#1C1917;font-size:0.9rem;">{esc(summary)}</div>
            </div>
            """
        )

    non_empty_fb = [fb for fb in feedbacks if fb.strip()]
    if non_empty_fb:
        fb_html = "".join(
            f"<div style='margin-top:0.45rem;font-size:0.88rem;'><strong>Siklus #{i}:</strong><br>{esc(fb).replace(chr(10), '<br>')}</div>"
            for i, fb in enumerate(non_empty_fb, 1)
        )
        _render_html(
            f"""
            <div class="ac-feedback-callout">
                <span class="ac-pill pill-warn">Bukti Self-Verification Loop Aktif ({retries}x Revisi)</span>
                <div style="margin-top:0.45rem;font-weight:600;">
                    Agen mendeteksi tabrakan pada putaran awal dan merevisi usulan secara mandiri sebelum ditampilkan:
                </div>
                {fb_html}
            </div>
            """
        )
    elif report.get("status") == "completed":
        _render_html(
            """
            <div class="ac-card" style="border-left:4px solid #15803D;">
                <span class="ac-pill pill-novel">Bukti Self-Verification Loop</span>
                <p style="margin:0.45rem 0 0 0;color:#1C1917;font-size:0.9rem;">
                    Seluruh 3 usulan pada putaran pertama lolos uji kemiripan di bawah ambang batas tanpa memerlukan revisi ulang (hemat kuota LLM).
                </p>
            </div>
            """
        )
    else:
        _render_html(
            """
            <div class="ac-card" style="border-left:4px solid #1E4D3B;">
                <span class="ac-pill pill-forest">Guard Hemat Kuota</span>
                <p style="margin:0.45rem 0 0 0;color:#1C1917;font-size:0.9rem;">
                    Input ditahan pada tahap validasi awal sehingga panggilan LLM dihentikan (0 LLM call).
                </p>
            </div>
            """
        )

    f1, f2, f3 = st.columns(3)
    f1.metric("Total LLM Calls", int(calls.get("llm", 0)))
    f2.metric("Total Embedding Calls", int(calls.get("embedding", 0)))
    f3.metric("Active Threshold", f"{thr_used:.4f}")

    # Single closed technical expander at the bottom (ONLY place for raw node names & JSON)
    with st.expander("Detail Teknis / Log JSON", expanded=False):
        st.code(
            json.dumps(
                {
                    "threshold_used": thr_used,
                    "api_calls_used": calls,
                    "trace_log": trace_log,
                    "final_report": report,
                },
                indent=2,
                ensure_ascii=False,
            ),
            language="json",
        )


def main() -> None:
    st.html(EDITORIAL_CSS)

    settings = get_settings(project_root=PROJECT_ROOT)
    readiness = _check_live_readiness(settings)
    allow_mock_env = os.getenv("ALLOW_MOCK_PREVIEW", "0") == "1"
    preview_delay = float(os.getenv("MOCK_PREVIEW_DELAY", "0.25"))

    st.session_state.setdefault("mock_toggle", False)
    if not readiness["live_ready"]:
        active_mode = "mock"
    elif allow_mock_env:
        active_mode = "mock" if st.session_state.get("mock_toggle", False) else "live"
    else:
        active_mode = "live"

    if active_mode == "live":
        live_store = ArtifactStore(settings=settings)
        cal = live_store.get_calibration()
        calibrated_default = float(cal["recommended_thresholds"]["novelty_threshold"])
        corpus_size = int(cal.get("corpus_size", 1136))
    else:
        calibrated_default = 0.80
        corpus_size = 1136

    st.session_state.setdefault("user_input_box", "")
    st.session_state.setdefault("novelty_threshold_slider", calibrated_default)
    st.session_state.setdefault("last_run", None)

    # Top Editorial Masthead + 1-Click Mode Penguji Popover
    mh_left, mh_right = st.columns([0.74, 0.26])
    with mh_left:
        _render_html(
            """
            <div>
                <div class="ac-eyebrow">AGENTIC CAMPUS &bull; BENCHMARK 1.136 SKRIPSI TI</div>
                <h1 class="ac-display-title">Uji Kebaruan &amp; Arah Riset Skripsi Anda</h1>
                <p class="ac-subtitle">
                    Pemetaan bidang riset otomatis, cek kemiripan semantik terhadap 1.136 abstrak,
                    dan 3 usulan judul baru yang terverifikasi mandiri.
                </p>
            </div>
            """
        )

    with mh_right:
        mode_pill_cls = "pill-forest" if active_mode == "live" else "pill-warn"
        mode_pill_txt = "Mode Live" if active_mode == "live" else "Mode Simulasi"
        _render_html(
            f'<div style="text-align:right;margin-bottom:0.4rem;">'
            f'<span class="ac-pill {mode_pill_cls}">{mode_pill_txt}</span></div>'
        )
        with st.popover("Mode Penguji", use_container_width=True):
            oof_f1 = _load_classifier_oof_f1(settings)
            st.markdown(
                f"**Status:** `{mode_pill_txt}`  \n"
                f"**LLM:** `{settings.gemini_llm_model}`  \n"
                f"**Embedding:** `{settings.gemini_embedding_model}`  \n"
                f"**Korpus Benchmark:** `{corpus_size:,} skripsi`  \n"
                f"**Classifier OOF Macro-F1:** `{oof_f1:.4f}`"
            )
            st.divider()
            novelty_threshold = st.slider(
                "Ambang Batas Kebaruan (novelty_threshold)",
                min_value=0.40,
                max_value=0.98,
                step=0.0005,
                format="%.4f",
                key="novelty_threshold_slider",
            )
            st.button(
                "Reset ke Kalibrasi Empiris",
                key="reset_calibrated_btn",
                on_click=_reset_slider_callback,
                args=(calibrated_default,),
                use_container_width=True,
            )
            st.caption(
                f"Default kalibrasi: {calibrated_default:.4f} | "
                f"Maks {min(2, settings.max_retries)}x revisi mandiri."
            )
            if readiness["live_ready"] and allow_mock_env:
                use_mock = st.checkbox(
                    "Gunakan Mode Simulasi Offline",
                    value=(active_mode == "mock"),
                    key="mock_toggle",
                )
                active_mode = "mock" if use_mock else "live"
            if not readiness["live_ready"]:
                st.divider()
                ckpt = readiness["checkpoint"]
                ckpt_txt = (
                    f"Checkpoint: {ckpt[0]}/{ckpt[1]} dokumen."
                    if ckpt
                    else "Belum ada checkpoint."
                )
                st.caption(f"{ckpt_txt} Kurang: {', '.join(readiness['missing'])}")
                st.code(
                    r"C:\Python314\python.exe -B -u scripts\build_embeddings_and_clusters.py",
                    language="powershell",
                )

    # Slim Non-Intrusive Simulation Status Strip
    if not readiness["live_ready"] or active_mode == "mock":
        ckpt = readiness["checkpoint"]
        ckpt_note = (
            f" (progres data live: {ckpt[0]}/{ckpt[1]})"
            if ckpt and not readiness["live_ready"]
            else ""
        )
        _render_html(
            f'<div class="ac-sim-strip">Mode Simulasi Offline — Menggunakan data contoh, bukan 1.136 arsip live{esc(ckpt_note)}.</div>'
        )

    # Guided Input Studio Card
    _render_html(
        """
        <div class="ac-hint-bar">
            <strong>Format Ideal:</strong> <code>[Objek / Masalah]</code> + <code>[Metode / Teknologi]</code> + <code>[Tujuan]</code>
            &nbsp;&bull;&nbsp; <em>Contoh: "Deteksi ujaran kebencian komentar media sosial berbahasa Indonesia menggunakan IndoBERT untuk moderasi otomatis."</em>
        </div>
        """
    )
    user_input = st.text_area(
        "Ide atau ringkasan skripsi",
        key="user_input_box",
        height=115,
        label_visibility="collapsed",
        placeholder="Tuliskan ide judul atau ringkasan rencana skripsi Anda (minimal 5 kata bermakna)...",
    )
    run_clicked = st.button(
        "Analisis & Uji Kebaruan",
        type="primary",
        key="run_analysis_btn",
        use_container_width=True,
    )

    # 3 Clickable Scenario Preset Cards Directly Below Input
    p1, p2, p3 = st.columns(3)
    with p1:
        _render_html(
            """
            <div class="ac-preset-card">
                <div class="ac-preset-title">Topik Pasaran (Uji Revisi)</div>
                <div class="ac-preset-desc">SPK MOORA &amp; WASPAS — lihat agen mendeteksi tabrakan dan merevisi otomatis.</div>
            </div>
            """
        )
        st.button(
            "Pakai Contoh Ini",
            key="preset_saturated_btn",
            on_click=_set_prompt_callback,
            args=(PREVIEW_PRESETS["saturated"],),
            use_container_width=True,
        )
    with p2:
        _render_html(
            """
            <div class="ac-preset-card">
                <div class="ac-preset-title">Topik Lintas Disiplin</div>
                <div class="ac-preset-desc">Multi-Agent Graph RAG privasi dokumen — cek usulan unik lolos uji pertama.</div>
            </div>
            """
        )
        st.button(
            "Pakai Contoh Ini",
            key="preset_novel_btn",
            on_click=_set_prompt_callback,
            args=(PREVIEW_PRESETS["novel"],),
            use_container_width=True,
        )
    with p3:
        _render_html(
            """
            <div class="ac-preset-card">
                <div class="ac-preset-title">Di Luar Bidang TI</div>
                <div class="ac-preset-desc">Resep masakan non-TI — lihat guard menolak sebelum membuang kuota LLM.</div>
            </div>
            """
        )
        st.button(
            "Pakai Contoh Ini",
            key="preset_offtopic_btn",
            on_click=_set_prompt_callback,
            args=(PREVIEW_PRESETS["off_topic"],),
            use_container_width=True,
        )

    if run_clicked:
        if active_mode == "mock":
            store, embed_client, llm_client = build_mock_preview_bundle(
                step_delay=preview_delay, project_root=PROJECT_ROOT
            )
        else:
            store = ArtifactStore(settings=settings)
            embed_client = None
            llm_client = None

        trace_events: list[dict[str, Any]] = []
        trace_feedbacks: list[str] = []
        final_report: dict[str, Any] | None = None
        route_decision = ""
        api_calls_used: dict[str, int] = {"llm": 0, "embedding": 0}

        run_error: RuntimeError | None = None
        with st.status(
            "Agen sedang menganalisis proposal Anda...", expanded=True
        ) as status_box:
            try:
                for update in stream_agent(
                    user_input,
                    store=store,
                    embed_client=embed_client,
                    llm_client=llm_client,
                    settings=settings,
                    max_retries=min(2, settings.max_retries),
                    novelty_threshold_override=float(novelty_threshold),
                ):
                    for node_name, delta in update.items():
                        if "route_decision" in delta:
                            route_decision = str(delta["route_decision"])
                        if "api_calls_used" in delta:
                            api_calls_used = dict(delta["api_calls_used"])
                        if "trace_log" in delta and delta["trace_log"]:
                            ev = delta["trace_log"][-1]
                            fb = str(delta.get("verification_feedback", "") or "")
                            trace_events.append(ev)
                            trace_feedbacks.append(fb)
                            stage_txt = stage_title(str(ev.get("node", node_name)))
                            pill_txt, _ = status_pill_info(str(ev.get("status", "")))
                            if fb:
                                st.write(
                                    f"**{stage_txt}** — `{pill_txt}` (Memicu siklus revisi otomatis...)"
                                )
                            else:
                                st.write(f"**{stage_txt}** — `{pill_txt}`")
                        if "final_report" in delta and delta["final_report"]:
                            final_report = delta["final_report"]
            except RuntimeError as exc:
                run_error = exc
                status_box.update(
                    label="Layanan AI sedang mengalami gangguan sementara",
                    state="error",
                    expanded=False,
                )
            else:
                status_box.update(
                    label="Analisis selesai",
                    state="complete",
                    expanded=False,
                )

        if run_error is not None:
            st.error(
                "Layanan model Gemini sedang padat atau mengalami gangguan sementara (503/504/timeout). "
                "Silakan tunggu beberapa detik lalu klik tombol **Analisis & Uji Kebaruan** kembali."
            )
        else:
            st.session_state["last_run"] = {
                "final_report": final_report,
                "trace_log": trace_events,
                "verification_feedbacks": trace_feedbacks,
                "route_decision": route_decision,
                "api_calls_used": api_calls_used,
                "user_input": user_input,
                "threshold_used": float(novelty_threshold),
            }

    run_data = st.session_state.get("last_run")
    if run_data and run_data.get("final_report"):
        tab1, tab2 = st.tabs(
            ["Hasil & Rekomendasi", "Alur Kerja AI (Mode Demo Dosen)"]
        )
        with tab1:
            _render_results_tab(run_data)
        with tab2:
            _render_demo_tab(run_data)
    else:
        st.markdown(render_empty_state_html(), unsafe_allow_html=True)


if __name__ == "__main__":
    main()
