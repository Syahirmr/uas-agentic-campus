"""Configuration loader and artifact path resolution for uas-agentic-campus.

Strictly UI-agnostic: must never import Streamlit, FastAPI, or UI libraries.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from pydantic import BaseModel, Field, SecretStr

DEFAULT_CLASS_LABELS: dict[int, str] = {
    1: "Sistem Cerdas, SPK, & Data Mining Terapan",
    2: "Keamanan Informasi, Kriptografi, & Jaringan Mobile",
    3: "Pemrosesan Bahasa Alami (NLP) & Text Mining",
    4: "Computer Vision, Grafika Citra, & Sistem Informasi",
}


class Settings(BaseModel):
    """Runtime settings and resolved paths for the agentic thesis advisor."""

    project_root: Path = Field(
        default_factory=lambda: Path(__file__).resolve().parent.parent
    )
    gemini_api_key: SecretStr | None = Field(default=None, repr=False)
    gemini_llm_model: str = "gemini-3.5-flash-lite"
    gemini_embedding_model: str = "gemini-embedding-001"
    max_retries: int = 2
    task_type: str = "SEMANTIC_SIMILARITY"

    @property
    def artifacts_dir(self) -> Path:
        return self.project_root / "artifacts"

    @property
    def domain_classifier_path(self) -> Path:
        return self.artifacts_dir / "domain_classifier.joblib"

    @property
    def classifier_metrics_path(self) -> Path:
        return self.artifacts_dir / "classifier_metrics.json"

    @property
    def embeddings_path(self) -> Path:
        return self.artifacts_dir / "embeddings.npy"

    @property
    def kmeans_clusters_path(self) -> Path:
        return self.artifacts_dir / "kmeans_clusters.joblib"

    @property
    def cluster_summary_path(self) -> Path:
        return self.artifacts_dir / "cluster_summary.json"

    @property
    def corpus_index_path(self) -> Path:
        return self.artifacts_dir / "corpus_index.csv"

    @property
    def calibration_path(self) -> Path:
        return self.artifacts_dir / "calibration.json"

    @property
    def query_embed_cache_path(self) -> Path:
        return self.artifacts_dir / "query_embed_cache.json"


def get_settings(
    project_root: Path | None = None,
    env_file: Path | None = None,
) -> Settings:
    """Load environment configuration from `.env` without exposing secrets."""
    root = project_root or Path(__file__).resolve().parent.parent
    dotenv_path = env_file or (root / ".env")
    if dotenv_path.exists():
        load_dotenv(dotenv_path, override=False)

    raw_key = os.getenv("GEMINI_API_KEY", "").strip()
    secret_key = SecretStr(raw_key) if raw_key else None
    llm_model = os.getenv("GEMINI_LLM_MODEL", "gemini-3.5-flash-lite").strip()
    emb_model = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001").strip()
    max_retries = int(os.getenv("MAX_RETRIES", "2"))

    return Settings(
        project_root=root,
        gemini_api_key=secret_key,
        gemini_llm_model=llm_model,
        gemini_embedding_model=emb_model,
        max_retries=max(0, max_retries),
    )


def load_calibration(calibration_path: Path | None = None) -> dict[str, Any]:
    """Load empirical thresholds from `artifacts/calibration.json` lazily."""
    path = calibration_path or get_settings().calibration_path
    if not path.exists():
        raise FileNotFoundError(
            f"Missing calibration file at '{path}'. "
            "Run `scripts/build_embeddings_and_clusters.py` first to generate Phase 1 artifacts."
        )
    return json.loads(path.read_text(encoding="utf-8"))
