"""Warm Academic Editorial HTML/CSS/SVG components for Agentic Campus.

Strictly presentation-only inside `app/`. Every dynamic string MUST pass
through `esc()` (`html.escape`) before interpolation.
"""

from __future__ import annotations

import html
from typing import Any

STAGE_LABELS: dict[str, str] = {
    "input_guard_node": "1. Validasi Ide & Ruang Lingkup",
    "clarification_node": "2. Panduan Perbaikan Ide",
    "domain_and_novelty_audit_node": "2. Pindai 1.136 Arsip & Klaster",
    "proposal_advisor_node": "3. Analisis Celah & Susun Usulan",
    "self_verification_node": "4. Uji Kebaruan Mandiri",
    "report_synthesizer_node": "5. Finalisasi Laporan",
}

TOOL_LABELS: dict[str, str] = {
    "deterministic_token_guard": "Pemeriksa Kejelasan Input",
    "gemini_embedding + cosine_domain_floor": "Pencocokan Ruang Lingkup TI",
    "get_low_saturation_clusters": "Pencari Topik Jarang Diteliti",
    "classify_domain + search_similar_theses + check_cluster_saturation": (
        "Classifier LinearSVC, Pencarian Semantik 1.136 Arsip, Klaster K-Means"
    ),
    "gemini_structured_llm": "Gemini Flash Advisor",
    "batched_gemini_embedding + search_similar_theses": (
        "Batch Verifier (Uji Kemiripan 3 Usulan)"
    ),
    "deterministic_report_assembler": "Penyusun Laporan Terstruktur",
}

SATURATION_ID: dict[str, str] = {
    "High": "Tinggi",
    "Medium": "Sedang",
    "Low": "Rendah",
}

def _compact_html(markup: str) -> str:
    """Strip indentation and drop blank lines so CommonMark never splits HTML blocks."""
    lines = [line.strip() for line in markup.splitlines()]
    return "\n".join(line for line in lines if line)


compact_html = _compact_html


EDITORIAL_CSS = _compact_html(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600&family=Newsreader:ital,opsz,wght@0,6..72,500;0,6..72,600;0,6..72,700;1,6..72,500&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');
/* Hide Streamlit deploy/menu chrome while preserving sidebar control accessibility */
.stDeployButton,
[data-testid="stToolbar"],
[data-testid="stDecoration"],
#MainMenu,
footer {
    display: none !important;
}
[data-testid="stHeader"] {
    background: transparent !important;
}
html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    color: #1C1917;
}
.stApp {
    background-color: #F7F5F0;
}
div.block-container {
    max-width: 920px;
    padding-top: 1.4rem;
    padding-bottom: 3.5rem;
}
/* Primary button accent */
button[kind="primary"] {
    background-color: #1E4D3B !important;
    border-color: #1E4D3B !important;
    color: #FFFFFF !important;
    font-weight: 600 !important;
    border-radius: 10px !important;
}
button[kind="primary"]:hover {
    background-color: #163A2C !important;
    border-color: #163A2C !important;
}
.ac-eyebrow {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #1E4D3B;
    margin-bottom: 0.3rem;
}
.ac-display-title {
    font-family: 'Newsreader', Georgia, serif;
    font-size: 2.2rem;
    font-weight: 600;
    line-height: 1.16;
    color: #1C1917;
    margin: 0 0 0.4rem 0;
    letter-spacing: -0.015em;
}
.ac-subtitle {
    font-size: 0.96rem;
    color: #57534E;
    line-height: 1.5;
    margin: 0;
}
.ac-sim-strip {
    background: #FEF3C7;
    border: 1px solid #FCD34D;
    border-left: 4px solid #B45309;
    color: #78350F;
    border-radius: 10px;
    padding: 0.55rem 0.95rem;
    font-size: 0.85rem;
    font-weight: 500;
    margin: 0.65rem 0 0.9rem 0;
}
.ac-hint-bar {
    background: #EFECE4;
    border: 1px solid #E7E2D8;
    border-radius: 10px;
    padding: 0.6rem 0.9rem;
    font-size: 0.84rem;
    color: #44403C;
    margin-bottom: 0.5rem;
}
.ac-card {
    background: #FFFFFF;
    border: 1px solid #E7E2D8;
    border-radius: 12px;
    padding: 1.2rem 1.35rem;
    margin-bottom: 0.95rem;
    box-shadow: 0 1px 2px rgba(28, 25, 23, 0.04), 0 8px 24px rgba(28, 25, 23, 0.03);
}
.ac-preset-card {
    background: #FFFFFF;
    border: 1px solid #E7E2D8;
    border-radius: 11px;
    padding: 0.85rem 0.95rem;
    min-height: 92px;
    margin-bottom: 0.4rem;
    box-shadow: 0 1px 2px rgba(28, 25, 23, 0.03);
}
.ac-preset-title {
    font-size: 0.88rem;
    font-weight: 700;
    color: #1C1917;
    margin-bottom: 0.25rem;
}
.ac-preset-desc {
    font-size: 0.8rem;
    color: #57534E;
    line-height: 1.4;
}
.ac-hero {
    background: #FFFFFF;
    border: 1px solid #E7E2D8;
    border-top: 4px solid #1E4D3B;
    border-radius: 12px;
    padding: 1.35rem 1.45rem;
    margin-bottom: 1.05rem;
    box-shadow: 0 1px 2px rgba(28, 25, 23, 0.04), 0 8px 24px rgba(28, 25, 23, 0.03);
}
.ac-domain-serif {
    font-family: 'Newsreader', Georgia, serif;
    font-size: 1.55rem;
    font-weight: 600;
    color: #1C1917;
    line-height: 1.28;
    margin: 0.45rem 0 0.5rem 0;
    word-break: break-word;
}
.ac-proposal-title {
    font-family: 'Newsreader', Georgia, serif;
    font-size: 1.24rem;
    font-weight: 600;
    color: #1C1917;
    line-height: 1.35;
    margin: 0.2rem 0 0.65rem 0;
}
.ac-pill {
    display: inline-block;
    padding: 0.18rem 0.62rem;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 600;
    line-height: 1.4;
}
.pill-forest {
    background: #EAF3EE;
    color: #1E4D3B;
    border: 1px solid #C6DFD1;
}
.pill-novel {
    background: #ECFDF5;
    color: #15803D;
    border: 1px solid #BBF7D0;
}
.pill-warn {
    background: #FEF3C7;
    color: #B45309;
    border: 1px solid #FDE68A;
}
.pill-reject {
    background: #FEE2E2;
    color: #B91C1C;
    border: 1px solid #FECACA;
}
.pill-stone {
    background: #EFECE4;
    color: #57534E;
    border: 1px solid #E7E2D8;
}
.ac-mono {
    font-family: 'JetBrains Mono', monospace;
}
.ac-stat-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.75rem;
    margin-top: 0.9rem;
    padding-top: 0.85rem;
    border-top: 1px solid #EFECE4;
}
.ac-stat-box {
    background: #F7F5F0;
    border: 1px solid #E7E2D8;
    border-radius: 9px;
    padding: 0.65rem 0.85rem;
}
.ac-stat-label {
    font-size: 0.75rem;
    color: #57534E;
    margin-bottom: 0.2rem;
}
.ac-stat-val {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.98rem;
    font-weight: 600;
    color: #1C1917;
}
.ac-empty-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.75rem;
    margin-top: 0.7rem;
}
.ac-empty-step {
    background: #FFFFFF;
    border: 1px solid #E7E2D8;
    border-radius: 12px;
    padding: 0.95rem;
    box-shadow: 0 1px 2px rgba(28, 25, 23, 0.03);
}
.ac-step-num {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.74rem;
    font-weight: 600;
    color: #1E4D3B;
    margin-bottom: 0.35rem;
}
.ac-step-title {
    font-size: 0.9rem;
    font-weight: 700;
    color: #1C1917;
    margin: 0.35rem 0 0.25rem 0;
}
.ac-step-desc {
    font-size: 0.8rem;
    color: #57534E;
    line-height: 1.45;
}
.ac-verdict-note {
    background: #F7F5F0;
    border-left: 3px solid #1E4D3B;
    border-radius: 6px;
    padding: 0.55rem 0.8rem;
    font-size: 0.85rem;
    color: #1C1917;
    margin: 0.45rem 0 0.75rem 0;
}
.ac-stepper-item {
    background: #FFFFFF;
    border: 1px solid #E7E2D8;
    border-left: 3px solid #1E4D3B;
    border-radius: 10px;
    padding: 0.85rem 1.05rem;
    margin-bottom: 0.65rem;
}
.ac-feedback-callout {
    background: #FEF3C7;
    border: 1px solid #FDE68A;
    border-left: 4px solid #B45309;
    border-radius: 12px;
    padding: 1rem 1.2rem;
    margin: 0.95rem 0;
    color: #78350F;
}
.ac-alert-calm {
    background: #FFFFFF;
    border: 1px solid #E7E2D8;
    border-left: 4px solid #1E4D3B;
    border-radius: 12px;
    padding: 1.15rem 1.3rem;
    margin-bottom: 1rem;
}
@media (max-width: 760px) {
    .ac-empty-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .ac-stat-grid { grid-template-columns: 1fr; }
}
@media (max-width: 480px) {
    .ac-empty-grid { grid-template-columns: 1fr; }
}
</style>
"""
)


def esc(value: Any) -> str:
    """Safely HTML-escape any dynamic string."""
    return html.escape(str(value or ""), quote=True)


def pct(score: Any) -> int:
    """Convert cosine score [0..1] to rounded whole percentage."""
    try:
        val = float(score)
    except (TypeError, ValueError):
        return 0
    return max(0, min(100, round(val * 100)))


def stage_title(raw_node: str) -> str:
    return STAGE_LABELS.get(raw_node, "Tahap Pemrosesan")


def tool_title(raw_tool: str) -> str:
    return TOOL_LABELS.get(raw_tool, "Pemrosesan Internal")


def status_pill_info(raw_status: str) -> tuple[str, str]:
    if raw_status in ("too_vague", "off_topic"):
        return "DITOLAK GUARD", "pill-reject"
    if raw_status.startswith("retry_triggered"):
        return "REVISI MANDIRI", "pill-warn"
    if raw_status in ("all_verified_novel", "completed"):
        return "SELESAI", "pill-novel"
    return "LOLOS", "pill-novel"


def human_step_summary(event: dict[str, Any]) -> str:
    node = str(event.get("node", ""))
    metrics = event.get("summary_metrics", {})
    raw_status = str(event.get("status", ""))

    if node == "input_guard_node":
        if raw_status == "too_vague":
            return f"Input ditahan karena terlalu singkat ({metrics.get('token_count', 0)} kata)."
        if raw_status == "off_topic":
            return (
                f"Input berada di luar ruang lingkup TI "
                f"(kemiripan korpus {pct(metrics.get('domain_similarity_score'))}%)."
            )
        return (
            f"Input tervalidasi dalam ruang lingkup TI "
            f"(kemiripan korpus {pct(metrics.get('domain_similarity_score'))}%)."
        )
    if node == "clarification_node":
        return (
            f"Menampilkan panduan input dan {metrics.get('suggested_clusters_count', 3)} "
            "klaster topik rendah kejenuhan tanpa memanggil LLM."
        )
    if node == "domain_and_novelty_audit_node":
        sat_en = str(metrics.get("saturation_tier", "Medium"))
        sat_id = SATURATION_ID.get(sat_en, sat_en)
        return (
            f"Domain terpetakan ({pct(metrics.get('domain_confidence'))}%), "
            f"kemiripan ide awal {pct(metrics.get('max_input_similarity'))}%, "
            f"kepadatan klaster {sat_id}."
        )
    if node == "proposal_advisor_node":
        attempt = int(metrics.get("retry_count", 0)) + 1
        if metrics.get("has_feedback"):
            return f"Menyusun ulang usulan pada putaran ke-{attempt} setelah menerima umpan balik tabrakan."
        return f"Merumuskan kritik, celah riset, dan 3 usulan judul baru (putaran ke-{attempt})."
    if node == "self_verification_node":
        sims = [pct(s) for s in metrics.get("proposal_max_similarities", [])]
        sim_txt = ", ".join(f"{s}%" for s in sims)
        collisions = int(metrics.get("collisions_count", 0))
        if collisions > 0 and raw_status.startswith("retry_triggered"):
            return (
                f"Ditemukan {collisions} usulan bertabrakan ({sim_txt}); "
                "memicu siklus revisi otomatis."
            )
        if raw_status == "max_retries_reached":
            return f"Batas revisi mandiri tercapai ({sim_txt}); memilih rekomendasi terbaik."
        return f"Seluruh 3 usulan lolos uji kemiripan mandiri ({sim_txt})."
    if node == "report_synthesizer_node":
        return (
            f"Laporan akhir disusun ({metrics.get('verified_novel_count', 0)}/3 "
            "berstatus Terverifikasi Baru)."
        )
    return "Langkah selesai."


def render_empty_state_html() -> str:
    """Editorial 4-step workflow guide & deliverables preview (pure HTML + SVG)."""
    svg_guard = (
        '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#1E4D3B" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/></svg>'
    )
    svg_audit = (
        '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#1E4D3B" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<circle cx="11" cy="11" r="8"/><path d="m21 21-4.3-4.3"/></svg>'
    )
    svg_write = (
        '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#1E4D3B" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M12 20h9"/><path d="M16.5 3.5a2.1 2.1 0 0 1 3 3L7 19l-4 1 1-4Z"/></svg>'
    )
    svg_verify = (
        '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#1E4D3B" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M21 12a9 9 0 0 0-9-9 9.75 9.75 0 0 0-6.74 2.74L3 8"/>'
        '<path d="M3 3v5h5"/><path d="m9 12 2 2 4-4"/></svg>'
    )
    return _compact_html(
        f"""
    <div style="margin-top:1.15rem;">
        <div class="ac-eyebrow" style="margin-bottom:0.2rem;">PANDUAN SINGKAT</div>
        <h3 style="font-family:'Newsreader',Georgia,serif;font-size:1.35rem;margin:0 0 0.25rem 0;color:#1C1917;">
            Bagaimana Agen Bekerja &amp; Apa yang Anda Dapatkan
        </h3>
        <div class="ac-empty-grid">
            <div class="ac-empty-step">
                <div class="ac-step-num">LANGKAH 01</div>
                {svg_guard}
                <div class="ac-step-title">Validasi Ruang Lingkup</div>
                <div class="ac-step-desc">Menolak input terlalu singkat atau di luar bidang TI sebelum membuang kuota LLM.</div>
            </div>
            <div class="ac-empty-step">
                <div class="ac-step-num">LANGKAH 02</div>
                {svg_audit}
                <div class="ac-step-title">Audit 1.136 Arsip &amp; Klaster</div>
                <div class="ac-step-desc">Memetakan bidang riset (LinearSVC), kemiripan semantik, dan kepadatan topik (K-Means).</div>
            </div>
            <div class="ac-empty-step">
                <div class="ac-step-num">LANGKAH 03</div>
                {svg_write}
                <div class="ac-step-title">Susun 3 Alternatif Baru</div>
                <div class="ac-step-desc">Merumuskan kritik jujur, celah riset, serta 3 usulan judul dan metode baru.</div>
            </div>
            <div class="ac-empty-step">
                <div class="ac-step-num">LANGKAH 04</div>
                {svg_verify}
                <div class="ac-step-title">Uji Kebaruan Mandiri</div>
                <div class="ac-step-desc">Menembak balik usulan ke 1.136 arsip dan merevisi otomatis hingga lolos ambang batas.</div>
            </div>
        </div>
        <div style="margin-top:0.85rem;display:flex;flex-wrap:wrap;gap:0.45rem;align-items:center;">
            <span style="font-size:0.8rem;color:#57534E;font-weight:600;margin-right:0.25rem;">Luaran laporan:</span>
            <span class="ac-pill pill-forest">Vonis Bidang &amp; Kepadatan</span>
            <span class="ac-pill pill-forest">3 Usulan Terverifikasi</span>
            <span class="ac-pill pill-forest">Top-5 Arsip Pembanding</span>
        </div>
    </div>
    """
    )


def render_similarity_gauge_svg(sim_pct: int, thr_pct: int, passed: bool) -> str:
    """Compact inline SVG Turnitin-style bar with threshold marker line."""
    fill_color = "#15803D" if passed else "#B45309"
    clamped_sim = max(0, min(100, sim_pct))
    clamped_thr = max(2, min(98, thr_pct))
    return _compact_html(
        f"""
    <svg viewBox="0 0 400 22" width="100%" height="22" role="img"
         aria-label="Skor kemiripan {clamped_sim}% terhadap batas {clamped_thr}%">
        <rect x="0" y="6" width="400" height="10" rx="5" fill="#EFECE4" />
        <rect x="0" y="6" width="{clamped_sim * 4}" height="10" rx="5" fill="{fill_color}" />
        <line x1="{clamped_thr * 4}" y1="1" x2="{clamped_thr * 4}" y2="21"
              stroke="#1C1917" stroke-width="2" stroke-dasharray="3,2" />
    </svg>
    """
    )


def render_animated_workflow_html(
    trace_log: list[dict[str, Any]], retry_count: int
) -> str:
    """Self-contained animated SVG diagram for Tab 2 (fixed 240px height, no scrollbars)."""
    visited = {str(e.get("node", "")) for e in trace_log}
    rejected = "clarification_node" in visited
    has_retry = retry_count > 0

    def node_style(node_id: str) -> tuple[str, str, str]:
        if node_id not in visited:
            return "#EFECE4", "#D6D1C7", "#78716C"
        if node_id == "clarification_node":
            return "#FEE2E2", "#B91C1C", "#7F1D1D"
        if node_id == "self_verification_node" and has_retry:
            return "#FEF3C7", "#B45309", "#78350F"
        return "#EAF3EE", "#1E4D3B", "#143528"

    g_fill, g_str, g_txt = node_style("input_guard_node")
    c_fill, c_str, c_txt = node_style("clarification_node")
    a_fill, a_str, a_txt = node_style("domain_and_novelty_audit_node")
    p_fill, p_str, p_txt = node_style("proposal_advisor_node")
    v_fill, v_str, v_txt = node_style("self_verification_node")
    r_fill, r_str, r_txt = node_style("report_synthesizer_node")

    guard_to_audit = "#1E4D3B" if not rejected and "domain_and_novelty_audit_node" in visited else "#CBD5E1"
    guard_to_clar = "#B91C1C" if rejected else "#D6D1C7"
    main_line = "#1E4D3B" if "proposal_advisor_node" in visited else "#D6D1C7"
    fin_line = "#1E4D3B" if "report_synthesizer_node" in visited else "#D6D1C7"
    loop_stroke = "#B45309" if has_retry else "#D6D1C7"
    loop_cls = "retry-pulse" if has_retry else ""
    loop_label = (
        f"Siklus Revisi Otonom ({retry_count}x)"
        if has_retry
        else "Jalur Revisi Mandiri (jika skor >= batas)"
    )

    return f"""
    <!DOCTYPE html>
    <html>
    <head>
    <meta charset="utf-8" />
    <style>
      body {{
        margin: 0;
        padding: 0;
        background: transparent;
        font-family: 'Plus Jakarta Sans', -apple-system, sans-serif;
      }}
      .wrap {{
        background: #FFFFFF;
        border: 1px solid #E7E2D8;
        border-radius: 12px;
        padding: 12px 14px;
        box-sizing: border-box;
      }}
      .caption {{
        font-size: 12px;
        color: #57534E;
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 6px;
      }}
      .tag {{
        font-family: monospace;
        font-size: 11px;
        padding: 2px 8px;
        border-radius: 999px;
        background: {"#FEF3C7" if has_retry else ("#FEE2E2" if rejected else "#EAF3EE")};
        color: {"#B45309" if has_retry else ("#B91C1C" if rejected else "#1E4D3B")};
        font-weight: 600;
      }}
      @keyframes dashFlow {{
        to {{ stroke-dashoffset: -24; }}
      }}
      .retry-pulse {{
        stroke-dasharray: 7 5;
        animation: dashFlow 1.1s linear infinite;
      }}
    </style>
    </head>
    <body>
      <div class="wrap">
        <div class="caption">
          <span><strong>Peta Alur Eksekusi LangGraph</strong> (jalur aktif disorot sesuai eksekusi terakhir)</span>
          <span class="tag">{esc(loop_label)}</span>
        </div>
        <svg viewBox="0 0 860 178" width="100%" height="178">
          <defs>
            <marker id="arrDark" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
              <path d="M 0 1 L 10 5 L 0 9 z" fill="#1E4D3B"/>
            </marker>
            <marker id="arrMuted" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
              <path d="M 0 1 L 10 5 L 0 9 z" fill="#A8A29E"/>
            </marker>
            <marker id="arrRed" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
              <path d="M 0 1 L 10 5 L 0 9 z" fill="#B91C1C"/>
            </marker>
            <marker id="arrAmber" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
              <path d="M 0 1 L 10 5 L 0 9 z" fill="#B45309"/>
            </marker>
          </defs>

          <!-- Edges -->
          <line x1="145" y1="54" x2="195" y2="54" stroke="{guard_to_audit}" stroke-width="2"
                marker-end="url(#{'arrDark' if not rejected and 'domain_and_novelty_audit_node' in visited else 'arrMuted'})" />
          <path d="M 80 82 L 80 124 L 195 124" fill="none" stroke="{guard_to_clar}" stroke-width="2"
                marker-end="url(#{'arrRed' if rejected else 'arrMuted'})" />
          <line x1="345" y1="54" x2="395" y2="54" stroke="{main_line}" stroke-width="2"
                marker-end="url(#{'arrDark' if 'proposal_advisor_node' in visited else 'arrMuted'})" />
          <line x1="545" y1="54" x2="595" y2="54" stroke="{main_line}" stroke-width="2"
                marker-end="url(#{'arrDark' if 'self_verification_node' in visited else 'arrMuted'})" />
          <path d="M 670 82 L 670 124 L 700 124" fill="none" stroke="{fin_line}" stroke-width="2"
                marker-end="url(#{'arrDark' if 'report_synthesizer_node' in visited else 'arrMuted'})" />

          <!-- Autonomous Self-Verification Loop Arc -->
          <path d="M 670 26 C 670 4, 470 4, 470 26" fill="none" stroke="{loop_stroke}"
                stroke-width="{2.6 if has_retry else 1.5}" class="{loop_cls}"
                marker-end="url(#{'arrAmber' if has_retry else 'arrMuted'})" />
          <text x="570" y="12" text-anchor="middle" font-size="11" font-weight="600"
                fill="{'#B45309' if has_retry else '#78716C'}">
            {esc(f"Revisi Mandiri ({retry_count}x)" if has_retry else "Loop Cek Ulang (<= 2x)")}
          </text>

          <!-- Nodes -->
          <rect x="15" y="26" width="130" height="56" rx="10" fill="{g_fill}" stroke="{g_str}" stroke-width="1.8" />
          <text x="80" y="50" text-anchor="middle" font-size="12" font-weight="700" fill="{g_txt}">1. Validasi Input</text>
          <text x="80" y="67" text-anchor="middle" font-size="11" fill="{g_txt}">0 LLM Guard</text>

          <rect x="195" y="102" width="150" height="48" rx="10" fill="{c_fill}" stroke="{c_str}" stroke-width="1.8" />
          <text x="270" y="124" text-anchor="middle" font-size="12" font-weight="700" fill="{c_txt}">Panduan Ide</text>
          <text x="270" y="140" text-anchor="middle" font-size="11" fill="{c_txt}">3 Klaster Sepi</text>

          <rect x="195" y="26" width="150" height="56" rx="10" fill="{a_fill}" stroke="{a_str}" stroke-width="1.8" />
          <text x="270" y="50" text-anchor="middle" font-size="12" font-weight="700" fill="{a_txt}">2. Audit 3 Alat</text>
          <text x="270" y="67" text-anchor="middle" font-size="11" fill="{a_txt}">SVC + 1.136 + KM</text>

          <rect x="395" y="26" width="150" height="56" rx="10" fill="{p_fill}" stroke="{p_str}" stroke-width="1.8" />
          <text x="470" y="50" text-anchor="middle" font-size="12" font-weight="700" fill="{p_txt}">3. Penasihat LLM</text>
          <text x="470" y="67" text-anchor="middle" font-size="11" fill="{p_txt}">3 Proposal Baru</text>

          <rect x="595" y="26" width="150" height="56" rx="10" fill="{v_fill}" stroke="{v_str}" stroke-width="1.8" />
          <text x="670" y="50" text-anchor="middle" font-size="12" font-weight="700" fill="{v_txt}">4. Uji Kebaruan</text>
          <text x="670" y="67" text-anchor="middle" font-size="11" fill="{v_txt}">Batch Verifier</text>

          <rect x="700" y="102" width="145" height="48" rx="10" fill="{r_fill}" stroke="{r_str}" stroke-width="1.8" />
          <text x="772" y="124" text-anchor="middle" font-size="12" font-weight="700" fill="{r_txt}">5. Finalisasi</text>
          <text x="772" y="140" text-anchor="middle" font-size="11" fill="{r_txt}">Laporan Terverifikasi</text>
        </svg>
      </div>
    </body>
    </html>
    """
