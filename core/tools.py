"""Dependency-injectable provider clients, ArtifactStore, and local audit tools.

Strictly UI-agnostic: must never import Streamlit, FastAPI, or UI libraries.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import time
from pathlib import Path
from typing import Any, Protocol

import joblib
import numpy as np
import pandas as pd

from core.config import DEFAULT_CLASS_LABELS, Settings, get_settings, load_calibration
from core.state import AdvisorOutput
from core.text_utils import clean_text_for_classifier, clean_text_for_embedding


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize 1D or 2D vector arrays to float32."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return (arr / max(norm, 1e-12)).astype(np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return (arr / norms).astype(np.float32)


class EmbeddingClient(Protocol):
    """Protocol for embedding providers supporting batched normalized outputs."""

    def embed_texts(self, texts: list[str]) -> tuple[np.ndarray, int]:
        """Return `(L2-normalized embeddings [N, D], actual_api_calls_made)`."""
        ...


class LLMClient(Protocol):
    """Protocol for structured LLM generators returning AdvisorOutput."""

    def generate_structured(
        self, system_prompt: str, user_prompt: str
    ) -> AdvisorOutput:
        """Generate structured critique, research gaps, and 3 proposals."""
        ...


def _extract_retry_delay_seconds(msg: str) -> float | None:
    m = re.search(r"retry\s+in\s+(\d+(?:\.\d+)?)s", msg, re.IGNORECASE)
    if m:
        return float(m.group(1))
    m2 = re.search(r"retryDelay['\"]?\s*[:=]\s*['\"]?(\d+(?:\.\d+)?)s", msg)
    if m2:
        return float(m2.group(1))
    return None


class GeminiEmbeddingClient:
    """Gemini embedding client with local SHA-256 query cache and batched API calls."""

    def __init__(
        self,
        settings: Settings | None = None,
        client: Any | None = None,
        max_attempts: int = 4,
    ) -> None:
        self.settings = settings or get_settings()
        self._client = client
        self.max_attempts = max_attempts

    def _get_client(self) -> Any:
        if self._client is None:
            from google import genai

            key = (
                self.settings.gemini_api_key.get_secret_value()
                if self.settings.gemini_api_key
                else None
            )
            if not key:
                raise RuntimeError(
                    "GEMINI_API_KEY is missing. Configure `.env` before calling Gemini embeddings."
                )
            self._client = genai.Client(api_key=key)
        return self._client

    def _cache_key(self, text: str) -> str:
        payload = (
            f"{self.settings.gemini_embedding_model}|{self.settings.task_type}|{text}"
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _load_cache(self) -> dict[str, list[float]]:
        cache_path = self.settings.query_embed_cache_path
        if not cache_path.exists():
            return {}
        try:
            data = json.loads(cache_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _save_cache(self, cache: dict[str, list[float]]) -> None:
        cache_path = self.settings.query_embed_cache_path
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(
            json.dumps(cache, ensure_ascii=False), encoding="utf-8"
        )

    def _call_api_batch(self, batch_texts: list[str]) -> np.ndarray:
        from google.genai import errors as genai_errors
        from google.genai import types

        client = self._get_client()
        use_task_type = bool(self.settings.task_type)
        attempt = 0

        while True:
            attempt += 1
            try:
                config = (
                    types.EmbedContentConfig(task_type=self.settings.task_type)
                    if use_task_type
                    else None
                )
                resp = client.models.embed_content(
                    model=self.settings.gemini_embedding_model,
                    contents=batch_texts,
                    config=config,
                )
                vecs = np.asarray(
                    [emb.values for emb in resp.embeddings], dtype=np.float32
                )
                return l2_normalize(vecs)
            except genai_errors.APIError as exc:
                code = getattr(exc, "code", None)
                msg = str(exc)
                if use_task_type and code == 400 and "task" in msg.lower():
                    use_task_type = False
                    continue
                if code in (401, 403):
                    raise RuntimeError(
                        f"Non-retryable Gemini API error (HTTP {code}): {msg}"
                    ) from exc
                retryable = code == 429 or (code is not None and 500 <= code < 600)
                hinted = _extract_retry_delay_seconds(msg)
                if hinted is not None and hinted > 120.0:
                    raise RuntimeError(
                        f"Gemini daily quota exhausted (HTTP {code}, retry_delay={hinted:.1f}s)."
                    ) from exc
                if not retryable or attempt >= self.max_attempts:
                    raise RuntimeError(
                        f"Gemini embedding error after {attempt} attempt(s) (HTTP {code}): {msg}"
                    ) from exc
                wait = max(
                    min(30.0, (2 ** (attempt - 1)) * 1.5 + random.uniform(0.1, 0.6)),
                    (hinted + 1.5) if hinted else 0.0,
                )
                time.sleep(wait)

    def embed_texts(self, texts: list[str]) -> tuple[np.ndarray, int]:
        if not texts:
            return np.empty((0, 0), dtype=np.float32), 0

        cache = self._load_cache()
        keys = [self._cache_key(t) for t in texts]
        resolved: list[np.ndarray | None] = [None] * len(texts)
        missing_indices: list[int] = []

        for idx, k in enumerate(keys):
            cached_vec = cache.get(k)
            if isinstance(cached_vec, list) and len(cached_vec) > 0:
                resolved[idx] = l2_normalize(np.asarray(cached_vec, dtype=np.float32))
            else:
                missing_indices.append(idx)

        api_calls = 0
        if missing_indices:
            missing_texts = [texts[i] for i in missing_indices]
            new_vecs = self._call_api_batch(missing_texts)
            api_calls = 1
            for pos, orig_idx in enumerate(missing_indices):
                vec = new_vecs[pos]
                resolved[orig_idx] = vec
                cache[keys[orig_idx]] = [round(float(x), 7) for x in vec.tolist()]
            self._save_cache(cache)

        stacked = np.vstack([v for v in resolved if v is not None]).astype(np.float32)
        return stacked, api_calls


class GeminiLLMClient:
    """Gemini structured JSON generator constrained to `AdvisorOutput`."""

    DEFAULT_FALLBACK_MODELS: tuple[str, ...] = (
        "gemini-3.1-flash-lite",
        "gemini-3.5-flash",
    )

    def __init__(
        self,
        settings: Settings | None = None,
        client: Any | None = None,
        model_name: str | None = None,
        fallback_models: tuple[str, ...] | list[str] | None = None,
        max_attempts: int = 2,
        request_timeout_ms: int = 30_000,
    ) -> None:
        self.settings = settings or get_settings()
        self._client = client
        self.model_name = model_name or self.settings.gemini_llm_model
        self.fallback_models = tuple(
            self.DEFAULT_FALLBACK_MODELS if fallback_models is None else fallback_models
        )
        self.max_attempts = max_attempts
        self.request_timeout_ms = request_timeout_ms
        self.last_call_metadata: dict[str, Any] = {}

    def _get_client(self) -> Any:
        if self._client is None:
            from google import genai

            key = (
                self.settings.gemini_api_key.get_secret_value()
                if self.settings.gemini_api_key
                else None
            )
            if not key:
                raise RuntimeError(
                    "GEMINI_API_KEY is missing. Configure `.env` before calling Gemini LLM."
                )
            self._client = genai.Client(api_key=key)
        return self._client

    def generate_structured(
        self, system_prompt: str, user_prompt: str
    ) -> AdvisorOutput:
        from google.genai import errors as genai_errors
        from google.genai import types

        client = self._get_client()
        primary_attempts = max(1, min(self.max_attempts, 2))
        model_plan: list[tuple[str, int]] = [(self.model_name, primary_attempts)]
        for fb in self.fallback_models:
            if fb and fb not in {m for m, _ in model_plan}:
                model_plan.append((fb, 1))

        started = time.perf_counter()
        total_attempts = 0
        models_tried: list[str] = []

        for idx, (model_id, allowed_attempts) in enumerate(model_plan):
            has_fallback_next = idx < len(model_plan) - 1
            models_tried.append(model_id)
            use_thinking_budget_zero = "lite" not in model_id.lower()
            retried_without_thinking = False
            attempt = 0

            while attempt < allowed_attempts:
                attempt += 1
                total_attempts += 1
                try:
                    cfg_kwargs: dict[str, Any] = {
                        "system_instruction": system_prompt,
                        "response_mime_type": "application/json",
                        "response_schema": AdvisorOutput,
                        "temperature": 0.4,
                        "http_options": types.HttpOptions(
                            timeout=self.request_timeout_ms
                        ),
                    }
                    if use_thinking_budget_zero:
                        cfg_kwargs["thinking_config"] = types.ThinkingConfig(
                            thinking_budget=0
                        )

                    resp = client.models.generate_content(
                        model=model_id,
                        contents=user_prompt,
                        config=types.GenerateContentConfig(**cfg_kwargs),
                    )
                    um = getattr(resp, "usage_metadata", None)
                    self.last_call_metadata = {
                        "model": model_id,
                        "primary_model": self.model_name,
                        "fallback_used": model_id != self.model_name,
                        "models_tried": list(models_tried),
                        "retries_used": total_attempts - 1,
                        "latency_ms": round((time.perf_counter() - started) * 1000.0, 2),
                        "prompt_token_count": getattr(um, "prompt_token_count", None),
                        "candidates_token_count": getattr(
                            um, "candidates_token_count", None
                        ),
                        "thoughts_token_count": getattr(
                            um, "thoughts_token_count", None
                        ),
                        "thinking_budget_applied": (
                            0 if use_thinking_budget_zero else None
                        ),
                    }
                    if getattr(resp, "parsed", None) is not None:
                        return AdvisorOutput.model_validate(resp.parsed)
                    return AdvisorOutput.model_validate_json(resp.text)
                except genai_errors.APIError as exc:
                    code = getattr(exc, "code", None)
                    msg = str(exc)
                    if (
                        use_thinking_budget_zero
                        and code == 400
                        and not retried_without_thinking
                    ):
                        use_thinking_budget_zero = False
                        retried_without_thinking = True
                        attempt -= 1
                        total_attempts -= 1
                        continue
                    if code in (401, 403):
                        raise RuntimeError(
                            f"Non-retryable Gemini LLM error (HTTP {code}): {msg}"
                        ) from exc
                    hinted = _extract_retry_delay_seconds(msg)
                    if hinted is not None and hinted > 120.0:
                        raise RuntimeError(
                            f"Gemini LLM daily quota exhausted (HTTP {code}, retry_delay={hinted:.1f}s)."
                        ) from exc
                    is_congestion = (
                        code in (503, 504)
                        or "503" in msg
                        or "504" in msg
                        or "unavailable" in msg.lower()
                        or "deadline" in msg.lower()
                    )
                    retryable = (
                        is_congestion
                        or code == 429
                        or (code is not None and 500 <= code < 600)
                    )
                    if retryable and attempt < allowed_attempts:
                        wait = max(
                            min(
                                30.0,
                                (2 ** (attempt - 1)) * 1.5 + random.uniform(0.1, 0.6),
                            ),
                            (hinted + 1.5) if hinted else 0.0,
                        )
                        time.sleep(wait)
                        continue
                    if (is_congestion or idx > 0) and has_fallback_next:
                        break
                    raise RuntimeError(
                        f"Gemini LLM request failed after {total_attempts} attempt(s) "
                        f"across {models_tried} (HTTP {code}): {msg}"
                    ) from exc
                except Exception as exc:
                    err_name = type(exc).__name__.lower()
                    err_msg = str(exc).lower()
                    is_timeout_or_congestion = (
                        "timeout" in err_name
                        or "timeout" in err_msg
                        or "503" in err_msg
                        or "504" in err_msg
                    )
                    if is_timeout_or_congestion and attempt < allowed_attempts:
                        time.sleep(min(15.0, (2 ** (attempt - 1)) * 1.5))
                        continue
                    if is_timeout_or_congestion and has_fallback_next:
                        break
                    raise RuntimeError(
                        f"Gemini LLM request failed after {total_attempts} attempt(s) "
                        f"across {models_tried}: {type(exc).__name__}: {exc}"
                    ) from exc

        raise RuntimeError(
            f"Gemini LLM request failed across all fallback models: {models_tried}"
        )


class ArtifactStore:
    """Lazy loader for offline Phase 1 artifacts (injectable for offline tests)."""

    def __init__(
        self,
        settings: Settings | None = None,
        classifier: Any | None = None,
        embeddings: np.ndarray | None = None,
        kmeans: Any | None = None,
        cluster_summary: dict[str, Any] | None = None,
        corpus_index: pd.DataFrame | None = None,
        calibration: dict[str, Any] | None = None,
        class_labels: dict[int, str] | None = None,
        use_stemming: bool | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._classifier = classifier
        self._embeddings = (
            l2_normalize(embeddings) if embeddings is not None else None
        )
        self._kmeans = kmeans
        self._cluster_summary = cluster_summary
        self._corpus_index = corpus_index
        self._calibration = calibration
        self._class_labels = class_labels
        self._use_stemming = use_stemming

    def _ensure_exists(self, path: Path, label: str) -> Path:
        if not path.exists():
            raise FileNotFoundError(
                f"Required artifact '{label}' not found at '{path}'. "
                "Complete Phase 1 scripts before running live inference."
            )
        return path

    def get_classifier(self) -> Any:
        if self._classifier is None:
            path = self._ensure_exists(
                self.settings.domain_classifier_path, "domain_classifier.joblib"
            )
            self._classifier = joblib.load(path)
        return self._classifier

    def get_classifier_config(self) -> tuple[dict[int, str], bool]:
        if self._class_labels is None or self._use_stemming is None:
            metrics_path = self.settings.classifier_metrics_path
            if metrics_path.exists():
                metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
                self._class_labels = {
                    int(k): str(v) for k, v in metrics["class_labels"].items()
                }
                self._use_stemming = bool(metrics.get("use_stemming", False))
            else:
                self._class_labels = dict(DEFAULT_CLASS_LABELS)
                self._use_stemming = False
        return self._class_labels, self._use_stemming

    def get_embeddings(self) -> np.ndarray:
        if self._embeddings is None:
            path = self._ensure_exists(self.settings.embeddings_path, "embeddings.npy")
            arr = np.load(path)
            if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
                raise ValueError(f"Invalid embeddings array shape: {arr.shape}")
            if not np.isfinite(arr).all():
                raise ValueError("Loaded embeddings contain NaN or Inf values.")
            self._embeddings = l2_normalize(arr)
        return self._embeddings

    def get_kmeans(self) -> Any:
        if self._kmeans is None:
            path = self._ensure_exists(
                self.settings.kmeans_clusters_path, "kmeans_clusters.joblib"
            )
            self._kmeans = joblib.load(path)
        return self._kmeans

    def get_cluster_summary(self) -> dict[str, Any]:
        if self._cluster_summary is None:
            path = self._ensure_exists(
                self.settings.cluster_summary_path, "cluster_summary.json"
            )
            self._cluster_summary = json.loads(path.read_text(encoding="utf-8"))
        return self._cluster_summary

    def get_corpus_index(self) -> pd.DataFrame:
        if self._corpus_index is None:
            path = self._ensure_exists(
                self.settings.corpus_index_path, "corpus_index.csv"
            )
            self._corpus_index = pd.read_csv(path)
        return self._corpus_index

    def get_calibration(self) -> dict[str, Any]:
        if self._calibration is None:
            self._calibration = load_calibration(self.settings.calibration_path)
        return self._calibration


def classify_domain(
    text: str, store: ArtifactStore
) -> tuple[str, float, dict[str, float]]:
    """Classify input text into one of 4 Informatics domains (0 LLM calls)."""
    clf = store.get_classifier()
    class_labels, use_stemming = store.get_classifier_config()
    cleaned = clean_text_for_classifier(
        clean_text_for_embedding(text, ""), use_stemming=use_stemming
    )
    probs = clf.predict_proba([cleaned])[0]
    classes = [int(c) for c in clf.classes_]

    all_probs = {
        class_labels.get(cid, f"Kelas {cid}"): round(float(prob), 4)
        for cid, prob in zip(classes, probs)
    }
    best_idx = int(np.argmax(probs))
    best_cid = classes[best_idx]
    predicted_domain = class_labels.get(best_cid, f"Kelas {best_cid}")
    confidence = round(float(probs[best_idx]), 4)
    return predicted_domain, confidence, all_probs


def normalize_title_key(title: str) -> str:
    """Alphanumeric lowercase key for lightweight duplicate-title suppression."""
    return re.sub(r"[^a-z0-9]", "", title.lower())


def search_similar_theses(
    query_vec: np.ndarray, store: ArtifactStore, top_k: int = 5
) -> dict[str, Any]:
    """Search nearest theses using cosine similarity with title deduplication."""
    embeddings = store.get_embeddings()
    corpus_df = store.get_corpus_index()
    q = l2_normalize(np.asarray(query_vec, dtype=np.float32).reshape(-1))
    if q.shape[0] != embeddings.shape[1]:
        raise ValueError(
            f"Embedding dimension mismatch: query dim={q.shape[0]}, corpus dim={embeddings.shape[1]}"
        )

    sims = embeddings @ q
    k = max(1, min(top_k, len(sims)))
    sorted_indices = np.argsort(sims)[::-1]

    matches: list[dict[str, Any]] = []
    seen_titles: set[str] = set()
    for idx in sorted_indices.tolist():
        row = corpus_df.iloc[idx]
        title = str(row.get("Judul", ""))
        title_key = normalize_title_key(title) or f"__row_{idx}"
        if title_key in seen_titles:
            continue
        seen_titles.add(title_key)

        abstrak = str(row.get("Abstrak", ""))
        snippet = abstrak[:220] + ("..." if len(abstrak) > 220 else "")
        kelas_val = row.get("Kelas_asli", None)
        kelas_clean = None if pd.isna(kelas_val) else int(kelas_val)
        matches.append(
            {
                "row_idx": int(idx),
                "no": int(row["No"]) if "No" in row and not pd.isna(row["No"]) else idx + 1,
                "title": title,
                "abstract_snippet": snippet,
                "ground_truth_class": kelas_clean,
                "predicted_domain": str(row.get("predicted_domain", "")),
                "cluster_id": int(row["cluster_id"])
                if "cluster_id" in row and not pd.isna(row["cluster_id"])
                else -1,
                "similarity": round(float(sims[idx]), 4),
            }
        )
        if len(matches) >= k:
            break

    return {
        "matches": matches,
        "max_similarity": round(float(np.max(sims)), 4),
    }


def check_cluster_saturation(
    query_vec: np.ndarray, store: ArtifactStore
) -> dict[str, Any]:
    """Predict nearest K-Means cluster and return saturation tier + c-TF-IDF keywords."""
    km = store.get_kmeans()
    summary = store.get_cluster_summary()
    q = l2_normalize(np.asarray(query_vec, dtype=np.float32).reshape(-1))
    center_dtype = km.cluster_centers_.dtype
    cluster_id = int(km.predict(q.reshape(1, -1).astype(center_dtype))[0])

    for entry in summary.get("clusters", []):
        if int(entry["cluster_id"]) == cluster_id:
            return {
                "cluster_id": cluster_id,
                "doc_count": int(entry.get("doc_count", 0)),
                "share_pct": float(entry.get("share_pct", 0.0)),
                "saturation_tier": str(entry.get("saturation_tier", "Medium")),
                "keywords": list(entry.get("keywords", [])),
                "sample_titles": list(entry.get("sample_titles", [])),
            }

    return {
        "cluster_id": cluster_id,
        "doc_count": 0,
        "share_pct": 0.0,
        "saturation_tier": "Unknown",
        "keywords": [],
        "sample_titles": [],
    }


def get_low_saturation_clusters(
    store: ArtifactStore, top_n: int = 3
) -> list[dict[str, Any]]:
    """Return top N least-saturated clusters from cluster_summary.json for guidance."""
    summary = store.get_cluster_summary()
    clusters = list(summary.get("clusters", []))
    tier_rank = {"Low": 0, "Medium": 1, "High": 2}
    ordered = sorted(
        clusters,
        key=lambda c: (
            tier_rank.get(str(c.get("saturation_tier", "Medium")), 1),
            int(c.get("doc_count", 0)),
        ),
    )
    return [
        {
            "cluster_id": int(c["cluster_id"]),
            "doc_count": int(c.get("doc_count", 0)),
            "saturation_tier": str(c.get("saturation_tier", "Low")),
            "keywords": list(c.get("keywords", []))[:8],
        }
        for c in ordered[:top_n]
    ]
