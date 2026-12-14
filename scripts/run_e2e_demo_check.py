"""End-to-end UAS demo validation script (live & --dry-run offline modes).

Validates the 3 canonical demo scenarios:
1. vague_or_off_topic (must route to clarification_node with llm==0)
2. saturated_topic (dense Informatics topic; reports retry vs first-pass)
3. novel_topic (fresh cross-disciplinary Informatics topic)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.mock_preview import build_mock_preview_bundle
from core.config import Settings, get_settings
from core.graph import run_agent

DEMO_SCENARIOS: list[dict[str, str]] = [
    {
        "name": "vague_or_off_topic",
        "query": "Cara memasak rendang daging sapi empuk khas Padang",
    },
    {
        "name": "saturated_topic",
        "query": (
            "Sistem pendukung keputusan pemilihan produk terbaik menggunakan "
            "metode MOORA dan WASPAS serta klasifikasi Naive Bayes"
        ),
    },
    {
        "name": "novel_topic",
        "query": (
            "Otomatisasi audit kepatuhan privasi dokumen akademik berbasis "
            "multi-agent RAG terverifikasi dan graph retrieval pada arsip universitas"
        ),
    },
]


def check_live_prerequisites(settings: Settings) -> list[str]:
    """Return list of missing Phase 1.3 artifacts or secrets."""
    required = {
        "domain_classifier.joblib": settings.domain_classifier_path,
        "embeddings.npy": settings.embeddings_path,
        "kmeans_clusters.joblib": settings.kmeans_clusters_path,
        "cluster_summary.json": settings.cluster_summary_path,
        "corpus_index.csv": settings.corpus_index_path,
        "calibration.json": settings.calibration_path,
    }
    missing = [name for name, path in required.items() if not path.exists()]
    if settings.gemini_api_key is None:
        missing.append("GEMINI_API_KEY (.env)")
    return missing


def summarize_scenario(name: str, query: str, state: dict[str, Any]) -> dict[str, Any]:
    trace = state.get("trace_log", [])
    total_latency_ms = round(sum(float(e.get("latency_ms", 0.0)) for e in trace), 2)
    report = state.get("final_report", {})
    proposals = report.get("proposals", [])

    if name == "saturated_topic":
        retry_note = (
            f"Triggered {state.get('retry_count', 0)} self-verification retry loop(s)."
            if state.get("retry_count", 0) > 0
            else "Passed self-verification on first try (0 retries)."
        )
    else:
        retry_note = ""

    return {
        "scenario": name,
        "query": query,
        "route_decision": state.get("route_decision"),
        "report_status": report.get("status"),
        "domain_similarity_score": state.get("domain_similarity_score", 0.0),
        "predicted_domain": state.get("predicted_domain", ""),
        "domain_confidence": state.get("domain_confidence", 0.0),
        "max_input_similarity": state.get("max_input_similarity", 0.0),
        "cluster_saturation": state.get("nearest_cluster", {}).get("saturation_tier"),
        "retry_count": state.get("retry_count", 0),
        "retry_note": retry_note,
        "api_calls_used": state.get("api_calls_used", {"llm": 0, "embedding": 0}),
        "total_latency_ms": total_latency_ms,
        "proposal_badges": [p.get("status_badge") for p in proposals],
        "proposal_similarities": [p.get("max_similarity") for p in proposals],
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run E2E validation across the 3 canonical UAS demo scenarios."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run offline against app/mock_preview.py without calling Gemini API or writing artifacts.",
    )
    args = parser.parse_args()

    settings = get_settings(project_root=PROJECT_ROOT)

    if not args.dry_run:
        missing = check_live_prerequisites(settings)
        if missing:
            print(
                "[FAIL-FAST] Live E2E demo validation aborted: Phase 1.3 live artifacts "
                "or GEMINI_API_KEY are missing:\n  - "
                + "\n  - ".join(missing)
                + "\nRun `C:\\Python314\\python.exe -B -u scripts\\build_embeddings_and_clusters.py` "
                "first, or pass `--dry-run` for offline simulation."
            )
            return 1

    results: list[dict[str, Any]] = []
    total_llm = 0
    total_emb = 0

    for item in DEMO_SCENARIOS:
        if args.dry_run:
            store, embed_client, llm_client = build_mock_preview_bundle(
                step_delay=0.0, project_root=PROJECT_ROOT
            )
            state = run_agent(
                item["query"],
                store=store,
                embed_client=embed_client,
                llm_client=llm_client,
                settings=settings,
            )
        else:
            state = run_agent(item["query"], settings=settings)

        summary = summarize_scenario(item["name"], item["query"], state)
        if item["name"] == "vague_or_off_topic":
            if summary["route_decision"] not in ("off_topic", "too_vague"):
                raise AssertionError(
                    f"Expected off_topic/too_vague routing, got {summary['route_decision']}"
                )
            if summary["api_calls_used"].get("llm", 0) != 0:
                raise AssertionError("Expected 0 LLM calls for vague_or_off_topic scenario")

        total_llm += int(summary["api_calls_used"].get("llm", 0))
        total_emb += int(summary["api_calls_used"].get("embedding", 0))
        results.append(summary)

    payload = {
        "mode": "dry_run_mock" if args.dry_run else "live",
        "total_api_calls_used": {"llm": total_llm, "embedding": total_emb},
        "scenarios": results,
    }

    if not args.dry_run:
        out_path = settings.artifacts_dir / "e2e_validation_report.json"
        out_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(f"[SAVED] Live E2E validation report -> {out_path}")
    else:
        print("[DRY-RUN] Skipped writing artifacts/e2e_validation_report.json.")

    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
