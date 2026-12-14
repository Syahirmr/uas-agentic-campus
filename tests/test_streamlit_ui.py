"""Offline Streamlit AppTest suite for Warm Academic Editorial UI (Phase 3.6)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
APP_PATH = PROJECT_ROOT / "app" / "streamlit_app.py"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.ui_components import (
    EDITORIAL_CSS,
    esc,
    render_empty_state_html,
    render_similarity_gauge_svg,
)

RAW_NODE_NAMES = (
    "input_guard_node",
    "clarification_node",
    "domain_and_novelty_audit_node",
    "proposal_advisor_node",
    "self_verification_node",
    "report_synthesizer_node",
)


def _all_markdown_text(at: AppTest) -> str:
    return "\n".join(str(el.value) for el in at.markdown)


def _find_expander(at: AppTest, label_substring: str):
    for exp in at.expander:
        if label_substring in str(exp.label):
            return exp
    return None


def _start_mock_preview(monkeypatch: pytest.MonkeyPatch) -> AppTest:
    monkeypatch.setenv("ALLOW_MOCK_PREVIEW", "1")
    monkeypatch.setenv("MOCK_PREVIEW_DELAY", "0")

    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()
    assert not at.exception

    # When live artifacts are present on disk, ALLOW_MOCK_PREVIEW=1 exposes
    # `mock_toggle` (default False = Mode Live); enable it for offline tests.
    mock_boxes = [cb for cb in at.checkbox if cb.key == "mock_toggle"]
    if mock_boxes:
        mock_boxes[0].check().run()
        assert not at.exception
    return at


def test_ui_loads_cleanly_in_preview_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    at = _start_mock_preview(monkeypatch)
    md = _all_markdown_text(at)
    assert "Uji Kebaruan &amp; Arah Riset Skripsi Anda" in md
    assert "Mode Simulasi Offline" in md
    # Informative 4-step Empty State rendered before first run
    assert "Bagaimana Agen Bekerja" in md
    assert "Validasi Ruang Lingkup" in md
    assert "Uji Kebaruan Mandiri" in md
    # Mode Penguji controls reachable
    assert len(at.button(key="reset_calibrated_btn").label) > 0 or at.slider(key="novelty_threshold_slider") is not None


def test_ui_saturated_preset_streams_trace_and_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    at = _start_mock_preview(monkeypatch)

    at.button(key="preset_saturated_btn").click().run()
    assert not at.exception
    assert "MOORA" in at.text_area(key="user_input_box").value

    at.button(key="run_analysis_btn").click().run()
    assert not at.exception

    tab_labels = [t.label for t in at.tabs]
    assert tab_labels == ["Hasil & Rekomendasi", "Alur Kerja AI (Mode Demo Dosen)"]

    md = _all_markdown_text(at)
    # Empty state replaced by results
    assert "Bagaimana Agen Bekerja" not in md
    # Human-readable stages, plain-language verdict, SVG similarity gauge & retry evidence
    assert "1. Validasi Ide &amp; Ruang Lingkup" in md or "1. Validasi Ide & Ruang Lingkup" in md
    assert "4. Uji Kebaruan Mandiri" in md
    assert "Terverifikasi Baru" in md
    assert "REVISI MANDIRI" in md
    assert "Bukti Self-Verification Loop Aktif" in md
    assert "di bawah batas aman" in md
    assert "<svg" in md

    # Animated workflow HTML component rendered in Tab 2
    assert len(at.get("iframe")) >= 1

    # Raw node names must NOT leak into primary markdown cards
    for raw_name in RAW_NODE_NAMES:
        assert raw_name not in md, f"Raw node name leaked into markdown: {raw_name}"

    # Raw node names live ONLY inside the closed technical expander
    tech_exp = _find_expander(at, "Detail Teknis / Log JSON")
    assert tech_exp is not None
    assert tech_exp.proto.expanded is False
    assert len(tech_exp.code) == 1
    code_txt = str(tech_exp.code[0].value)
    assert "input_guard_node" in code_txt
    assert "report_synthesizer_node" in code_txt


def test_ui_offtopic_preset_renders_clarification(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    at = _start_mock_preview(monkeypatch)

    at.button(key="preset_offtopic_btn").click().run()
    assert not at.exception
    assert "rendang" in at.text_area(key="user_input_box").value.lower()

    at.button(key="run_analysis_btn").click().run()
    assert not at.exception

    md = _all_markdown_text(at)
    assert "Topik Terdeteksi di Luar Ruang Lingkup Teknik Informatika" in md
    assert "Klaster Riset yang Masih Jarang Diteliti" in md
    assert "DITOLAK GUARD" in md
    assert "Guard Hemat Kuota" in md

    llm_metrics = [m for m in at.metric if m.label == "Total LLM Calls"]
    assert len(llm_metrics) == 1
    assert str(llm_metrics[0].value) == "0"

    for raw_name in RAW_NODE_NAMES:
        assert raw_name not in md


def test_ui_escapes_html_in_dynamic_input(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert "&lt;script&gt;" in esc("<script>alert(1)</script>")

    at = _start_mock_preview(monkeypatch)

    xss_payload = "Klasifikasi sentimen <b>ulasan</b> <script>alert('xss')</script> mahasiswa menggunakan IndoBERT"
    at.text_area(key="user_input_box").set_value(xss_payload).run()
    at.button(key="run_analysis_btn").click().run()
    assert not at.exception

    md = _all_markdown_text(at)
    assert "<script>" not in md
    assert "<b>ulasan</b>" not in md


def test_no_raw_css_or_broken_html_leaks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Direct unit assertions on ui_components helpers
    assert EDITORIAL_CSS.startswith("<style>")
    assert EDITORIAL_CSS.endswith("</style>")
    assert "@import url(" in EDITORIAL_CSS
    assert "<link" not in EDITORIAL_CSS
    assert "\n\n" not in EDITORIAL_CSS

    for markup in (
        EDITORIAL_CSS,
        render_empty_state_html(),
        render_similarity_gauge_svg(51, 80, True),
        render_similarity_gauge_svg(95, 80, False),
    ):
        lines = markup.splitlines()
        assert all(line != "" for line in lines), "Found blank line in compacted HTML"
        assert all(
            not line.startswith("    ") for line in lines
        ), "Found >=4 leading spaces in compacted HTML"

    # 2. End-to-end AppTest assertions on Empty State & Saturated Preset
    at = _start_mock_preview(monkeypatch)

    css_markers = (
        'button[kind="primary"]',
        ".ac-eyebrow",
        ".ac-display-title",
        "@media",
        "/* Primary button accent */",
    )
    empty_md = _all_markdown_text(at)
    for marker in css_markers:
        assert marker not in empty_md, f"Raw CSS leaked in Empty State: {marker}"

    at.button(key="preset_saturated_btn").click().run()
    at.button(key="run_analysis_btn").click().run()
    assert not at.exception

    result_md = _all_markdown_text(at)
    for marker in css_markers:
        assert marker not in result_md, f"Raw CSS leaked after run: {marker}"
