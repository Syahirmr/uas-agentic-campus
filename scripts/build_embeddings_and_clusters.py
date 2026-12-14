"""Offline batched Gemini embedding generator, K-Means + c-TF-IDF clustering,
and empirical novelty/domain threshold calibration.

Idempotent and Free-Tier safe:
- Batched embedding requests with polite pacing and exponential backoff on 429/5xx.
- Incremental local checkpointing so completed batches are never re-billed.
- Fails fast on non-retryable auth/billing errors (401/403 PERMISSION_DENIED).
- Skips corpus & probe API calls if valid cached artifacts already exist (unless --force).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import silhouette_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.text_utils import clean_text_for_classifier, clean_text_for_embedding
from core.tools import normalize_title_key

SEED = 42
CANDIDATE_K = [6, 8, 10, 12, 15]
MIN_CLUSTER_SIZE = 15
TASK_TYPE = "SEMANTIC_SIMILARITY"

BOILERPLATE_STOPWORDS = {
    "penelitian",
    "sistem",
    "metode",
    "menggunakan",
    "hasil",
    "data",
    "berbasis",
    "aplikasi",
    "analisis",
    "nilai",
    "uji",
    "algoritma",
    "informasi",
    "proses",
    "model",
    "tingkat",
    "mahasiswa",
    "studi",
    "kasus",
}

OFFTOPIC_PROBES = [
    (
        "cooking_recipe",
        "Resep cara membuat rendang daging sapi empuk dengan bumbu rempah tradisional Padang untuk hidangan keluarga.",
    ),
    (
        "football_match",
        "Hasil pertandingan sepak bola Liga Champions tadi malam berakhir imbang dengan dua gol di babak kedua.",
    ),
    (
        "gold_price",
        "Perkembangan harga emas batangan Antam hari ini mengalami kenaikan tipis di pasar logam mulia domestik.",
    ),
    (
        "weather",
        "Prakiraan cuaca BMKG memprediksi hujan lebat disertai angin kencang di wilayah Jabodetabek sore ini.",
    ),
    (
        "travel_itinerary",
        "Panduan itinerary liburan tiga hari dua malam ke Labuan Bajo termasuk sewa kapal phinisi dan snorkeling.",
    ),
    (
        "movie_review",
        "Ulasan film drama komedi terbaru di bioskop akhir pekan ini yang menampilkan akting memukau dan sinematografi apik.",
    ),
    (
        "motorcycle_repair",
        "Tips perawatan rutin servis mesin sepeda motor matic agar tarikan tetap ringan dan konsumsi bahan bakar irit.",
    ),
    (
        "gardening",
        "Cara menanam dan merawat tanaman hias monstera di dalam ruangan agar daunnya tumbuh lebar dan tidak menguning.",
    ),
]

NOVEL_IT_PROBES = [
    (
        "agentic_rag",
        "Otomatisasi audit kepatuhan privasi dokumen akademik berbasis multi-agent RAG terverifikasi dan graph retrieval pada arsip universitas.",
    ),
    (
        "llm_hallucination_audit",
        "Deteksi dan audit halusinasi sitasi pada ringkasan ilmiah LLM menggunakan verifikasi klaim berbasis entailment semantik.",
    ),
    (
        "federated_edge_iot",
        "Pelatihan model deteksi anomali lalu lintas jaringan secara terdistribusi menggunakan federated learning pada perangkat edge IoT.",
    ),
    (
        "zero_trust_ebpf",
        "Observabilitas telemetri berbasis eBPF dan otorisasi zero-trust untuk deteksi pergerakan lateral pada arsitektur microservice.",
    ),
    (
        "wasm_malware",
        "Analisis statis dan dinamis deteksi malware berbasis WebAssembly pada peramban web menggunakan graf aliran kontrol.",
    ),
    (
        "multimodal_sign_lang",
        "Penerjemah bahasa isyarat BISINDO dua arah secara real-time menggunakan fusi multimodal pose skeleton dan transformer visual.",
    ),
    (
        "gnn_fraud",
        "Deteksi transaksi penipuan keuangan berantai menggunakan heterogeneous graph neural network dengan perhatian temporal.",
    ),
    (
        "tabular_privacy_diffusion",
        "Sintesis data tabular medis tahan serangan re-identifikasi menggunakan conditional diffusion model dengan jaminan differential privacy.",
    ),
]


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize rows to unit length in float32."""
    arr = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return (arr / norms).astype(np.float32)


def is_valid_embeddings(path: Path, expected_rows: int) -> bool:
    """Verify embeddings.npy exists, has expected rows, unit norms, and no NaNs."""
    if not path.exists():
        return False
    try:
        arr = np.load(path)
    except Exception:
        return False
    if arr.ndim != 2 or arr.shape[0] != expected_rows or arr.shape[1] == 0:
        return False
    if not np.isfinite(arr).all():
        return False
    norms = np.linalg.norm(arr, axis=1)
    return bool(np.allclose(norms, 1.0, atol=1e-3))


def texts_fingerprint(texts: list[str], model: str) -> str:
    """Deterministic hash of input texts and model name for checkpoint validity."""
    h = hashlib.sha256()
    h.update(model.encode("utf-8"))
    for t in texts:
        h.update(b"\n")
        h.update(t.encode("utf-8"))
    return h.hexdigest()


def _extract_retry_delay_seconds(msg: str) -> float | None:
    """Parse Gemini API RetryInfo / 'retry in Xs' delay hint when available."""
    m = re.search(r"retry\s+in\s+(\d+(?:\.\d+)?)s", msg, re.IGNORECASE)
    if m:
        return float(m.group(1))
    m2 = re.search(r"retryDelay['\"]?\s*[:=]\s*['\"]?(\d+(?:\.\d+)?)s", msg)
    if m2:
        return float(m2.group(1))
    return None


def embed_batch_with_retry(
    client: genai.Client,
    model: str,
    batch_texts: list[str],
    use_task_type: bool = True,
    max_attempts: int = 8,
) -> tuple[np.ndarray, bool]:
    """Embed a single batch with exponential backoff on 429/5xx and task_type fallback."""
    attempt = 0
    active_task_type = use_task_type

    while True:
        attempt += 1
        try:
            config = (
                types.EmbedContentConfig(task_type=TASK_TYPE)
                if active_task_type
                else None
            )
            response = client.models.embed_content(
                model=model,
                contents=batch_texts,
                config=config,
            )
            vecs = np.asarray(
                [emb.values for emb in response.embeddings], dtype=np.float32
            )
            if vecs.shape[0] != len(batch_texts):
                raise RuntimeError(
                    f"Embedding batch size mismatch: expected {len(batch_texts)}, got {vecs.shape[0]}"
                )
            return vecs, active_task_type
        except genai_errors.APIError as exc:
            code = getattr(exc, "code", None)
            msg = str(exc)

            # Fallback cleanly if the active model rejects task_type
            if active_task_type and code == 400 and "task" in msg.lower():
                print(
                    f"[WARN] Model '{model}' rejected task_type='{TASK_TYPE}' ({msg}). "
                    "Falling back to default embedding config without task_type.",
                    flush=True,
                )
                active_task_type = False
                continue

            # Fail fast on non-retryable auth/billing/permission errors
            if code in (401, 403):
                raise RuntimeError(
                    f"Non-retryable Gemini API error (HTTP {code}): {msg}"
                ) from exc

            retryable = code == 429 or (code is not None and 500 <= code < 600)
            if not retryable or attempt >= max_attempts:
                raise RuntimeError(
                    f"Gemini embedding request failed after {attempt} attempt(s) (HTTP {code}): {msg}"
                ) from exc

            exp_backoff = min(75.0, (2 ** (attempt - 1)) * 2.0 + random.uniform(0.1, 1.0))
            hinted_delay = _extract_retry_delay_seconds(msg)
            if hinted_delay is not None and hinted_delay > 120.0:
                raise RuntimeError(
                    f"Daily/long quota exhausted (HTTP {code}, retry_delay={hinted_delay:.1f}s); "
                    f"preserving checkpoint and stopping instead of sleeping {hinted_delay/3600:.1f}h. Details: {msg}"
                ) from exc
            backoff = (
                max(exp_backoff, hinted_delay + 2.0)
                if hinted_delay is not None
                else exp_backoff
            )
            print(
                f"[BACKOFF] HTTP {code} on attempt {attempt}/{max_attempts}; "
                f"sleeping {backoff:.1f}s...",
                flush=True,
            )
            time.sleep(backoff)


def get_or_compute_corpus_embeddings(
    client: genai.Client | None,
    model: str,
    texts: list[str],
    artifacts_dir: Path,
    batch_size: int,
    sleep_seconds: float,
    force: bool,
) -> tuple[np.ndarray, int, bool]:
    """Load valid cached embeddings.npy or compute via checkpointed batches."""
    emb_path = artifacts_dir / "embeddings.npy"
    ckpt_path = artifacts_dir / "embeddings_checkpoint.npz"
    fp = texts_fingerprint(texts, model)

    if not force and is_valid_embeddings(emb_path, len(texts)):
        print(f"[CACHE HIT] Valid embeddings already exist at {emb_path}; skipping API calls.")
        return np.load(emb_path), 0, True

    if client is None:
        raise RuntimeError(
            "GEMINI_API_KEY is required to compute missing corpus embeddings."
        )

    start_idx = 0
    collected: np.ndarray | None = None
    api_calls = 0
    use_task_type = True

    if not force and ckpt_path.exists():
        try:
            ckpt = np.load(ckpt_path, allow_pickle=False)
            if str(ckpt["fingerprint"]) == fp:
                collected = np.asarray(ckpt["vectors"], dtype=np.float32)
                start_idx = int(ckpt["next_idx"])
                use_task_type = bool(ckpt["use_task_type"])
                print(
                    f"[RESUME] Loaded checkpoint at index {start_idx}/{len(texts)} "
                    f"from {ckpt_path}"
                )
        except Exception as exc:
            print(f"[WARN] Could not resume checkpoint ({exc}); starting fresh.")
            start_idx = 0
            collected = None

    total = len(texts)
    while start_idx < total:
        end_idx = min(total, start_idx + batch_size)
        batch = texts[start_idx:end_idx]
        batch_vecs, use_task_type = embed_batch_with_retry(
            client=client,
            model=model,
            batch_texts=batch,
            use_task_type=use_task_type,
        )
        api_calls += 1

        if collected is None:
            collected = np.zeros((total, batch_vecs.shape[1]), dtype=np.float32)
        collected[start_idx:end_idx] = batch_vecs
        start_idx = end_idx

        np.savez(
            ckpt_path,
            vectors=collected,
            next_idx=np.int64(start_idx),
            fingerprint=np.array(fp),
            use_task_type=np.bool_(use_task_type),
        )
        print(f"[PROGRESS] Embedded {start_idx}/{total} docs (api_calls={api_calls})", flush=True)

        if start_idx < total and sleep_seconds > 0:
            time.sleep(sleep_seconds)

    if collected is None:
        raise RuntimeError("No embeddings were generated.")

    normalized = l2_normalize(collected)
    np.save(emb_path, normalized)
    if ckpt_path.exists():
        ckpt_path.unlink()
    print(f"[SAVED] L2-normalized embeddings -> {emb_path} shape={normalized.shape}")
    return normalized, api_calls, use_task_type


def get_or_compute_probe_embeddings(
    client: genai.Client | None,
    model: str,
    use_task_type: bool,
    artifacts_dir: Path,
    force: bool,
) -> tuple[np.ndarray, int]:
    """Embed the 8 Indonesian off-topic probe sentences in 1 cached batch."""
    cache_path = artifacts_dir / "offtopic_probes_cache.npz"
    probe_texts = [text for _, text in OFFTOPIC_PROBES]
    fp = texts_fingerprint(probe_texts, f"{model}|task={use_task_type}")

    if not force and cache_path.exists():
        try:
            cached = np.load(cache_path, allow_pickle=False)
            if str(cached["fingerprint"]) == fp:
                vecs = np.asarray(cached["vectors"], dtype=np.float32)
                if vecs.shape[0] == len(probe_texts) and np.isfinite(vecs).all():
                    print(f"[CACHE HIT] Reusing cached off-topic probe embeddings from {cache_path}")
                    return vecs, 0
        except Exception:
            pass

    if client is None:
        raise RuntimeError(
            "GEMINI_API_KEY is required to embed off-topic calibration probes."
        )

    raw_vecs, _ = embed_batch_with_retry(
        client=client,
        model=model,
        batch_texts=probe_texts,
        use_task_type=use_task_type,
    )
    norm_vecs = l2_normalize(raw_vecs)
    np.savez(cache_path, vectors=norm_vecs, fingerprint=np.array(fp))
    return norm_vecs, 1


def extract_ctfidf_keywords(
    clean_texts: list[str],
    labels: np.ndarray,
    n_clusters: int,
    top_n: int = 8,
) -> dict[int, list[str]]:
    """Compute c-TF-IDF keywords per cluster excluding thesis boilerplate."""
    cluster_docs: list[str] = []
    for cid in range(n_clusters):
        docs_in_c = [txt for txt, lbl in zip(clean_texts, labels) if int(lbl) == cid]
        cluster_docs.append(" ".join(docs_in_c))

    vectorizer = CountVectorizer(
        stop_words=sorted(BOILERPLATE_STOPWORDS),
        token_pattern=r"(?u)\b[a-zA-Z]{2,}\b",
    )
    tf_matrix = vectorizer.fit_transform(cluster_docs).toarray().astype(np.float64)
    vocab = np.asarray(vectorizer.get_feature_names_out())

    tf_per_word = tf_matrix.sum(axis=0)
    words_per_cluster = np.maximum(tf_matrix.sum(axis=1, keepdims=True), 1.0)
    avg_words = float(np.mean(words_per_cluster))
    idf = np.log(1.0 + avg_words / np.maximum(tf_per_word, 1.0))
    ctfidf = (tf_matrix / words_per_cluster) * idf

    keywords_by_cluster: dict[int, list[str]] = {}
    for cid in range(n_clusters):
        top_idx = np.argsort(ctfidf[cid])[::-1][:top_n]
        keywords_by_cluster[cid] = [
            str(vocab[idx]) for idx in top_idx if ctfidf[cid, idx] > 0
        ]
    return keywords_by_cluster


def run_clustering(
    embeddings: np.ndarray,
    raw_df: pd.DataFrame,
    clean_df: pd.DataFrame,
    artifacts_dir: Path,
) -> tuple[dict[str, object], np.ndarray]:
    """Select optimal K via cosine Silhouette score, run c-TF-IDF, and save artifacts."""
    silhouette_table: list[dict[str, object]] = []
    fitted_models: dict[int, KMeans] = {}

    for k in CANDIDATE_K:
        km = KMeans(n_clusters=k, n_init=20, random_state=SEED)
        labels = km.fit_predict(embeddings)
        sil = float(silhouette_score(embeddings, labels, metric="cosine"))
        counts = np.bincount(labels, minlength=k)
        min_size = int(counts.min())
        max_size = int(counts.max())
        eligible = min_size >= MIN_CLUSTER_SIZE
        silhouette_table.append(
            {
                "k": k,
                "silhouette_cosine": round(sil, 4),
                "min_cluster_size": min_size,
                "max_cluster_size": max_size,
                "eligible_min_15": eligible,
            }
        )
        fitted_models[k] = km

    eligible_rows = [row for row in silhouette_table if row["eligible_min_15"]]
    pool = eligible_rows if eligible_rows else silhouette_table
    best_row = max(pool, key=lambda r: float(r["silhouette_cosine"]))
    best_k = int(best_row["k"])
    best_km = fitted_models[best_k]
    labels = best_km.labels_.astype(int)

    counts = np.bincount(labels, minlength=best_k)
    p33 = float(np.percentile(counts, 33.33))
    p67 = float(np.percentile(counts, 66.67))

    keywords_map = extract_ctfidf_keywords(
        clean_df["teks_bersih"].fillna("").astype(str).tolist(),
        labels,
        n_clusters=best_k,
        top_n=8,
    )

    clusters_info: list[dict[str, object]] = []
    titles = raw_df["Judul"].fillna("").astype(str).tolist()
    for cid in range(best_k):
        cnt = int(counts[cid])
        if cnt >= p67:
            tier = "High"
        elif cnt >= p33:
            tier = "Medium"
        else:
            tier = "Low"
        sample_titles = [
            titles[idx] for idx in np.where(labels == cid)[0][:3].tolist()
        ]
        clusters_info.append(
            {
                "cluster_id": cid,
                "doc_count": cnt,
                "share_pct": round((cnt / len(labels)) * 100.0, 2),
                "saturation_tier": tier,
                "keywords": keywords_map[cid],
                "sample_titles": sample_titles,
            }
        )

    # Predict domain for corpus_index.csv metadata using saved Phase 1.2 classifier
    clf = joblib.load(artifacts_dir / "domain_classifier.joblib")
    metrics = json.loads(
        (artifacts_dir / "classifier_metrics.json").read_text(encoding="utf-8")
    )
    class_labels = {int(k): v for k, v in metrics["class_labels"].items()}
    use_stemming = bool(metrics.get("use_stemming", False))
    cls_texts = [
        clean_text_for_classifier(
            clean_text_for_embedding(t, a), use_stemming=use_stemming
        )
        for t, a in zip(
            raw_df["Judul"].tolist(),
            raw_df["Abstrak"].tolist(),
        )
    ]
    pred_ids = clf.predict(cls_texts)
    pred_domains = [class_labels[int(pid)] for pid in pred_ids]

    corpus_index = pd.DataFrame(
        {
            "No": raw_df["No"],
            "Judul": raw_df["Judul"],
            "Abstrak": raw_df["Abstrak"],
            "Kelas_asli": raw_df["Kelas"],
            "predicted_domain": pred_domains,
            "cluster_id": labels,
        }
    )
    corpus_index.to_csv(artifacts_dir / "corpus_index.csv", index=False)
    joblib.dump(best_km, artifacts_dir / "kmeans_clusters.joblib")

    cluster_summary = {
        "seed": SEED,
        "candidate_k_evaluation": silhouette_table,
        "selected_k": best_k,
        "selected_silhouette_cosine": best_row["silhouette_cosine"],
        "min_cluster_size_constraint": MIN_CLUSTER_SIZE,
        "saturation_tier_cutoffs": {
            "p33_doc_count": round(p33, 2),
            "p67_doc_count": round(p67, 2),
        },
        "boilerplate_stopwords_filtered": sorted(BOILERPLATE_STOPWORDS),
        "clusters": clusters_info,
    }
    (artifacts_dir / "cluster_summary.json").write_text(
        json.dumps(cluster_summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return cluster_summary, labels


def select_stratified_title_probes(
    raw_df: pd.DataFrame, per_class: int = 5
) -> list[dict[str, object]]:
    """Deterministically pick 20 distinct-title labeled rows (5 per Kelas 1-4)."""
    rng = np.random.default_rng(SEED)
    selected: list[dict[str, object]] = []
    seen_keys: set[str] = set()

    for cls_id in (1, 2, 3, 4):
        sub = raw_df[raw_df["Kelas"] == cls_id].copy()
        idxs = sub.index.to_numpy()
        perm = rng.permutation(idxs)
        picked_for_cls = 0
        for row_idx in perm.tolist():
            title = str(raw_df.at[row_idx, "Judul"])
            t_key = normalize_title_key(title)
            if not t_key or t_key in seen_keys:
                continue
            seen_keys.add(t_key)
            selected.append(
                {
                    "corpus_idx": int(row_idx),
                    "no": int(raw_df.at[row_idx, "No"]),
                    "kelas": int(cls_id),
                    "title": title,
                    "title_key": t_key,
                    "text": clean_text_for_embedding(title, ""),
                }
            )
            picked_for_cls += 1
            if picked_for_cls >= per_class:
                break
        if picked_for_cls < per_class:
            raise ValueError(
                f"Could not find {per_class} unique titles for class {cls_id}"
            )
    return selected


def get_or_compute_recalibration_probes(
    client: genai.Client | None,
    model: str,
    use_task_type: bool,
    artifacts_dir: Path,
    probe_items: list[tuple[str, str]],
    force: bool,
) -> tuple[np.ndarray, int]:
    """Embed Group A + Group B short texts in 1 cached batch."""
    cache_path = artifacts_dir / "recalibration_probes_cache.npz"
    texts = [text for _, text in probe_items]
    fp = texts_fingerprint(texts, f"{model}|task={use_task_type}|v2")

    if not force and cache_path.exists():
        try:
            cached = np.load(cache_path, allow_pickle=False)
            if str(cached["fingerprint"]) == fp:
                vecs = np.asarray(cached["vectors"], dtype=np.float32)
                if vecs.shape[0] == len(texts) and np.isfinite(vecs).all():
                    print(
                        f"[CACHE HIT] Reusing cached Group A/B calibration vectors from {cache_path}"
                    )
                    return vecs, 0
        except Exception:
            pass

    if client is None:
        raise RuntimeError(
            "GEMINI_API_KEY is required to embed Group A/B calibration probes."
        )

    raw_vecs, _ = embed_batch_with_retry(
        client=client,
        model=model,
        batch_texts=texts,
        use_task_type=use_task_type,
    )
    norm_vecs = l2_normalize(raw_vecs)
    np.savez(cache_path, vectors=norm_vecs, fingerprint=np.array(fp))
    return norm_vecs, 1


def _summarize_distribution(values: np.ndarray) -> dict[str, float]:
    pct_keys = [
        ("min", 0),
        ("p10", 10),
        ("p25", 25),
        ("p50", 50),
        ("p75", 75),
        ("p85", 85),
        ("p90", 90),
        ("p95", 95),
        ("max", 100),
    ]
    out = {name: round(float(np.percentile(values, q)), 4) for name, q in pct_keys}
    out["mean"] = round(float(np.mean(values)), 4)
    out["std"] = round(float(np.std(values)), 4)
    return out


def run_calibration(
    embeddings: np.ndarray,
    raw_df: pd.DataFrame,
    group_a_meta: list[dict[str, object]],
    group_a_embeddings: np.ndarray,
    group_b_embeddings: np.ndarray,
    probe_embeddings: np.ndarray,
    artifacts_dir: Path,
    model_name: str,
    task_type_used: bool,
) -> dict[str, object]:
    """Runtime-matched short-text-to-corpus calibration across Groups A, B, and C."""
    sim_matrix = embeddings @ embeddings.T
    corpus_sim_ref = sim_matrix.copy()
    np.fill_diagonal(corpus_sim_ref, -1.0)
    s_max_raw_corpus = corpus_sim_ref.max(axis=1)

    corpus_title_keys = [
        normalize_title_key(str(t)) for t in raw_df["Judul"].fillna("").tolist()
    ]
    corpus_titles = raw_df["Judul"].fillna("").astype(str).tolist()

    # Group A: 20 stratified short titles vs corpus (excluding self & archive duplicates)
    a_self_excluded_sims: list[float] = []
    a_self_match_sims: list[float] = []
    group_a_items: list[dict[str, object]] = []

    a_vs_corpus = group_a_embeddings @ embeddings.T
    for idx, meta in enumerate(group_a_meta):
        parent_i = int(meta["corpus_idx"])
        t_key = str(meta["title_key"])
        sims_row = a_vs_corpus[idx].copy()
        self_sim = float(sims_row[parent_i])

        # Mask self index, identical normalized title, and archive near-duplicates (>=0.99 vs parent)
        parent_doc_sims = sim_matrix[parent_i]
        mask = np.zeros(len(embeddings), dtype=bool)
        mask[parent_i] = True
        mask |= parent_doc_sims >= 0.99
        for j, c_key in enumerate(corpus_title_keys):
            if c_key == t_key:
                mask[j] = True
        sims_row[mask] = -1.0

        best_other_idx = int(np.argmax(sims_row))
        best_other_sim = float(sims_row[best_other_idx])
        a_self_excluded_sims.append(best_other_sim)
        a_self_match_sims.append(self_sim)
        group_a_items.append(
            {
                "no": meta["no"],
                "kelas": meta["kelas"],
                "title": meta["title"],
                "self_match_sim": round(self_sim, 4),
                "self_excluded_max_sim": round(best_other_sim, 4),
                "nearest_other_title": corpus_titles[best_other_idx],
            }
        )

    # Group B: 8 modern in-domain novel IT ideas
    b_vs_corpus = group_b_embeddings @ embeddings.T
    b_max_sims = b_vs_corpus.max(axis=1)
    b_best_idx = b_vs_corpus.argmax(axis=1)
    group_b_items = [
        {
            "topic": name,
            "text": text,
            "max_corpus_similarity": round(float(score), 4),
            "nearest_corpus_title": corpus_titles[int(cidx)],
        }
        for (name, text), score, cidx in zip(NOVEL_IT_PROBES, b_max_sims, b_best_idx)
    ]

    # Group C: 8 off-topic Indonesian probes
    c_vs_corpus = probe_embeddings @ embeddings.T
    c_max_sims = c_vs_corpus.max(axis=1)
    c_best_idx = c_vs_corpus.argmax(axis=1)
    group_c_items = [
        {
            "topic": name,
            "text": text,
            "max_corpus_similarity": round(float(score), 4),
            "nearest_corpus_title": corpus_titles[int(cidx)],
        }
        for (name, text), score, cidx in zip(OFFTOPIC_PROBES, c_max_sims, c_best_idx)
    ]

    a_arr = np.asarray(a_self_excluded_sims, dtype=np.float32)
    a_self_arr = np.asarray(a_self_match_sims, dtype=np.float32)
    b_arr = np.asarray(b_max_sims, dtype=np.float32)
    c_arr = np.asarray(c_max_sims, dtype=np.float32)

    a_stats = _summarize_distribution(a_arr)
    a_self_stats = _summarize_distribution(a_self_arr)
    b_stats = _summarize_distribution(b_arr)
    c_stats = _summarize_distribution(c_arr)

    # Data-driven domain_floor between max(Group C off-topic) and min(Group B novel IT)
    c_max = float(np.max(c_arr))
    b_min = float(np.min(b_arr))
    if c_max < b_min:
        # Slight safety bias (35% up from off-topic max toward min novel IT) avoids false rejections
        domain_floor = round(c_max + 0.35 * (b_min - c_max), 4)
        floor_note = (
            f"Clean separation between Group C off-topic max ({c_max:.4f}) and "
            f"Group B novel IT min ({b_min:.4f}); placed at c_max + 0.35*(b_min - c_max) "
            f"= {domain_floor:.4f} so 8/8 off-topic < floor and 8/8 novel IT >= floor."
        )
    else:
        b_p10 = float(np.percentile(b_arr, 10))
        domain_floor = round((c_max + b_p10) / 2.0, 4)
        floor_note = (
            f"Overlap between Group C max ({c_max:.4f}) and Group B min ({b_min:.4f}); "
            f"midpoint with Group B p10 ({b_p10:.4f}) selected."
        )

    # Data-driven novelty_threshold separating Group B (novel IT) and Group A (saturated titles)
    b_p90 = float(np.percentile(b_arr, 90))
    b_max = float(np.max(b_arr))
    a_p50 = float(np.percentile(a_arr, 50))
    a_p75 = float(np.percentile(a_arr, 75))
    if b_p90 < a_p75:
        anchor_low = max(b_p90, min(b_max, a_p75 - 0.005))
        novelty_threshold = round((anchor_low + a_p75) / 2.0, 4)
        novelty_note = (
            f"Runtime-matched short-query calibration: placed at midpoint between Group B "
            f"novel IT upper bound (p90={b_p90:.4f}, max={b_max:.4f}) and Group A self-excluded "
            f"saturated corpus titles (p50={a_p50:.4f}, p75={a_p75:.4f})."
        )
    else:
        novelty_threshold = round(max(b_max + 0.01, a_p75), 4)
        novelty_note = (
            f"Group B p90 ({b_p90:.4f}) >= Group A p75 ({a_p75:.4f}); "
            f"set above Group B max ({b_max:.4f}) to avoid rejecting novel IT ideas."
        )

    calibration = {
        "calibration_method": "runtime_matched_short_text_to_corpus_v2",
        "embedding_model": model_name,
        "task_type_used": TASK_TYPE if task_type_used else None,
        "corpus_size": int(embeddings.shape[0]),
        "embedding_dim": int(embeddings.shape[1]),
        "corpus_nearest_neighbor_similarity_raw_doc_to_doc": _summarize_distribution(
            s_max_raw_corpus
        ),
        "group_a_saturated_titles": {
            "count": len(group_a_items),
            "self_excluded_max_sim": a_stats,
            "self_match_sim": a_self_stats,
            "items": group_a_items,
        },
        "group_b_novel_it": {
            "count": len(group_b_items),
            "max_sim": b_stats,
            "items": group_b_items,
        },
        "group_c_offtopic": {
            "count": len(group_c_items),
            "max_sim": c_stats,
            "items": group_c_items,
        },
        "recommended_thresholds": {
            "novelty_threshold": novelty_threshold,
            "domain_floor": domain_floor,
            "novelty_justification": novelty_note,
            "domain_floor_justification": floor_note,
        },
    }
    (artifacts_dir / "calibration.json").write_text(
        json.dumps(calibration, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return calibration


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate batched Gemini embeddings, K-Means c-TF-IDF clusters, and threshold calibration."
    )
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--sleep-seconds", type=float, default=33.0)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-compute embeddings and probe vectors even if valid caches exist.",
    )
    parser.add_argument(
        "--recalibrate-only",
        action="store_true",
        help="Reuse existing embeddings.npy and K-Means artifacts read-only; only run Group A/B/C calibration.",
    )
    args = parser.parse_args()

    load_dotenv(PROJECT_ROOT / ".env", override=True)
    api_key = os.getenv("GEMINI_API_KEY")
    emb_model = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001").strip()

    raw_df = pd.read_csv(PROJECT_ROOT / "data" / "raw" / "data_gabungan.csv")
    clean_df = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "data_clean.csv")
    if len(raw_df) != 1136 or len(clean_df) != 1136:
        raise ValueError("Aligned 1,136-row datasets are required.")

    artifacts_dir = PROJECT_ROOT / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    client = genai.Client(api_key=api_key) if api_key else None

    if args.recalibrate_only:
        emb_path = artifacts_dir / "embeddings.npy"
        if not is_valid_embeddings(emb_path, len(raw_df)):
            raise FileNotFoundError(
                f"Cannot recalibrate: valid '{emb_path}' not found."
            )
        embeddings = np.load(emb_path)
        corpus_calls = 0
        task_type_used = True
        cluster_summary = json.loads(
            (artifacts_dir / "cluster_summary.json").read_text(encoding="utf-8")
        )
    else:
        texts = [
            clean_text_for_embedding(title, abstract)
            for title, abstract in zip(
                raw_df["Judul"].tolist(), raw_df["Abstrak"].tolist()
            )
        ]
        embeddings, corpus_calls, task_type_used = get_or_compute_corpus_embeddings(
            client=client,
            model=emb_model,
            texts=texts,
            artifacts_dir=artifacts_dir,
            batch_size=args.batch_size,
            sleep_seconds=args.sleep_seconds,
            force=args.force,
        )
        cluster_summary, _ = run_clustering(embeddings, raw_df, clean_df, artifacts_dir)

    group_a_meta = select_stratified_title_probes(raw_df, per_class=5)
    ab_probe_items = [(f"A_{m['no']}", str(m["text"])) for m in group_a_meta] + list(
        NOVEL_IT_PROBES
    )
    ab_vecs, ab_calls = get_or_compute_recalibration_probes(
        client=client,
        model=emb_model,
        use_task_type=task_type_used,
        artifacts_dir=artifacts_dir,
        probe_items=ab_probe_items,
        force=args.force,
    )
    group_a_embeddings = ab_vecs[: len(group_a_meta)]
    group_b_embeddings = ab_vecs[len(group_a_meta) :]

    probe_embeddings, probe_calls = get_or_compute_probe_embeddings(
        client=client,
        model=emb_model,
        use_task_type=task_type_used,
        artifacts_dir=artifacts_dir,
        force=args.force,
    )

    calibration = run_calibration(
        embeddings=embeddings,
        raw_df=raw_df,
        group_a_meta=group_a_meta,
        group_a_embeddings=group_a_embeddings,
        group_b_embeddings=group_b_embeddings,
        probe_embeddings=probe_embeddings,
        artifacts_dir=artifacts_dir,
        model_name=emb_model,
        task_type_used=task_type_used,
    )

    print("=== EMBEDDING, CLUSTERING & CALIBRATION COMPLETE ===")
    print(f"Embedding shape      : {embeddings.shape}")
    print(f"API calls (this run) : corpus={corpus_calls}, group_ab={ab_calls}, group_c={probe_calls}")
    print(f"Selected K           : {cluster_summary['selected_k']} (sil={cluster_summary['selected_silhouette_cosine']})")
    print(f"Recommended novelty_threshold : {calibration['recommended_thresholds']['novelty_threshold']}")
    print(f"Recommended domain_floor      : {calibration['recommended_thresholds']['domain_floor']}")


if __name__ == "__main__":
    main()
