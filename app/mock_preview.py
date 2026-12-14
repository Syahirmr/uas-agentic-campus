"""Isolated Offline Mock Preview adapter for Streamlit & dry-run validation.

Strictly resides in `app/` (never imported by `core/`). Provides deterministic
synthetic artifacts, embedding mock, and structured LLM mock covering all 3
agentic execution paths while Phase 1.3 live embeddings are pending.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.config import DEFAULT_CLASS_LABELS, Settings
from core.state import AdvisorOutput, ProposalItem
from core.tools import ArtifactStore, l2_normalize

MOCK_DIM = 16

PREVIEW_PRESETS: dict[str, str] = {
    "saturated": (
        "Sistem pendukung keputusan pemilihan produk terbaik menggunakan "
        "metode MOORA dan WASPAS serta klasifikasi Naive Bayes"
    ),
    "novel": (
        "Otomatisasi audit kepatuhan privasi dokumen akademik berbasis "
        "multi-agent RAG terverifikasi dan graph retrieval pada arsip universitas"
    ),
    "off_topic": "Cara memasak rendang daging sapi empuk khas masakan Padang",
}

_SATURATED_MARKERS = (
    "moora",
    "waspas",
    "naive bayes",
    "spk",
    "pendukung keputusan",
    "topsis",
    "ahp",
    "saw",
    "certainty factor",
)

_OFFTOPIC_MARKERS = (
    "rendang",
    "masak",
    "memasak",
    "resep",
    "sepak bola",
    "cuaca",
    "harga emas",
    "liburan",
    "tanaman",
    "motor",
)


def _basis_vec(index: int, dim: int = MOCK_DIM) -> np.ndarray:
    vec = np.zeros(dim, dtype=np.float32)
    vec[index] = 1.0
    return vec


class MockPreviewEmbeddingClient:
    """Deterministic embedding mock with optional UI-visible delay."""

    def __init__(self, step_delay: float = 0.25) -> None:
        self.step_delay = max(0.0, float(step_delay))
        self.calls: list[list[str]] = []

    def _encode_single(self, text: str) -> np.ndarray:
        low = text.lower()
        if any(m in low for m in _OFFTOPIC_MARKERS):
            return _basis_vec(15)
        if "[colliding]" in low or "moora-waspas klasik" in low:
            # Mirrors saturated cluster 0 centroid (cos ~ 0.99 >= 0.80)
            return _basis_vec(0)
        if "[novel]" in low or "multi-agent" in low or "rag" in low:
            # Cosine vs cluster 0 is 0.42 (< 0.80 threshold, >= 0.45 floor if queried)
            vec = np.zeros(MOCK_DIM, dtype=np.float32)
            vec[1] = 0.48
            vec[11] = float(np.sqrt(1.0 - 0.48**2))
            return l2_normalize(vec)
        # Default Informatics query -> near cluster 0 (cos ~ 0.94)
        vec = np.zeros(MOCK_DIM, dtype=np.float32)
        vec[0] = 0.94
        vec[4] = float(np.sqrt(1.0 - 0.94**2))
        return l2_normalize(vec)

    def embed_texts(self, texts: list[str]) -> tuple[np.ndarray, int]:
        if self.step_delay > 0:
            time.sleep(self.step_delay)
        self.calls.append(list(texts))
        vecs = np.vstack([self._encode_single(t) for t in texts]).astype(np.float32)
        return l2_normalize(vecs), 1


class MockPreviewLLMClient:
    """Deterministic structured LLM mock demonstrating retry vs first-pass novel."""

    def __init__(self, step_delay: float = 0.25) -> None:
        self.step_delay = max(0.0, float(step_delay))
        self.prompts: list[tuple[str, str]] = []

    def generate_structured(
        self, system_prompt: str, user_prompt: str
    ) -> AdvisorOutput:
        if self.step_delay > 0:
            time.sleep(self.step_delay)
        self.prompts.append((system_prompt, user_prompt))
        low = user_prompt.lower()
        topic_line = user_prompt.splitlines()[0].lower() if user_prompt else ""
        is_retry = "peringatan verifikasi ulang" in low
        is_saturated_topic = any(m in topic_line for m in _SATURATED_MARKERS)

        if is_saturated_topic and not is_retry:
            # Pass 1 on saturated topic: Proposal #1 intentionally collides
            return AdvisorOutput(
                critique=(
                    "Topik SPK dengan kombinasi MOORA, WASPAS, dan Naive Bayes memiliki "
                    "kepadatan penelitian yang tinggi di korpus benchmark. Diperlukan "
                    "diferensiasi eksplisit pada domain objek, kalibrasi bobot adaptif, "
                    "atau integrasi mekanisme audit ketidakpastian."
                ),
                research_gaps=[
                    "Mayoritas studi SPK klasik memakai bobot statis tanpa uji sensitivitas.",
                    "Evaluasi stabilitas peringkat terhadap missing/noisy criteria jarang diukur.",
                    "Integrasi penalaran berbasis bukti teks (explainable rationale) masih minim.",
                ],
                proposals=[
                    ProposalItem(
                        title="Sistem Pendukung Keputusan Pemilihan Produk Menggunakan MOORA-WASPAS Klasik",
                        method="MOORA-WASPAS Klasik [colliding]",
                        novelty_angle="Replikasi pembobotan statis dengan perbandingan metrik dasar",
                        rationale="Baseline klasik untuk menguji kejenuhan topik di korpus.",
                    ),
                    ProposalItem(
                        title="Rekomendasi Multi-Kriteria Adaptif Berbasis Graph Attention untuk Seleksi Produk E-Commerce",
                        method="Heterogeneous Graph Attention + Entropy Weighting [novel]",
                        novelty_angle="Pemodelan relasi antar-atribut produk dengan pembobotan entropi dinamis",
                        rationale="Mengatasi keterbatasan bobot subjektif pada metode SPK konvensional.",
                    ),
                    ProposalItem(
                        title="Audit Stabilitas Peringkat SPK Menggunakan Conformal Prediction pada Data Kriteria Tidak Lengkap",
                        method="Conformal Risk Control + Robust Ranking [novel]",
                        novelty_angle="Kuantifikasi himpunan prediksi terkalibrasi saat fitur kriteria hilang",
                        rationale="Memberikan jaminan reliabilitas keputusan pada kondisi data nyata.",
                    ),
                ],
            )

        if is_saturated_topic and is_retry:
            # Pass 2 after self-verification feedback: pivots Proposal #1 cleanly
            return AdvisorOutput(
                critique=(
                    "Setelah verifikasi mandiri mendeteksi kemiripan tinggi pada usulan pertama, "
                    "seluruh proposal kini diarahkan ulang menuju pembobotan kausal, audit bias, "
                    "dan kuantifikasi ketidakpastian agar unik dari korpus yang ada."
                ),
                research_gaps=[
                    "Mayoritas studi SPK klasik memakai bobot statis tanpa uji sensitivitas.",
                    "Minimnya integrasi causal feature attribution dalam pemeringkatan multi-kriteria.",
                ],
                proposals=[
                    ProposalItem(
                        title="Sistem Pendukung Keputusan Tahan-Bias Berbasis Causal Shapley Weighting pada Data Multi-Kriteria",
                        method="Causal Shapley Values + Sensitivity Perturbation [novel]",
                        novelty_angle="Mengganti pembobotan statis MOORA dengan kontribusi kausal tahan kolinearitas",
                        rationale="Menjauh dari studi MOORA-WASPAS konvensional dengan fokus audit kausal.",
                    ),
                    ProposalItem(
                        title="Rekomendasi Multi-Kriteria Adaptif Berbasis Graph Attention untuk Seleksi Produk E-Commerce",
                        method="Heterogeneous Graph Attention + Entropy Weighting [novel]",
                        novelty_angle="Pemodelan relasi antar-atribut produk dengan pembobotan entropi dinamis",
                        rationale="Mengatasi keterbatasan bobot subjektif pada metode SPK konvensional.",
                    ),
                    ProposalItem(
                        title="Audit Stabilitas Peringkat SPK Menggunakan Conformal Prediction pada Data Kriteria Tidak Lengkap",
                        method="Conformal Risk Control + Robust Ranking [novel]",
                        novelty_angle="Kuantifikasi himpunan prediksi terkalibrasi saat fitur kriteria hilang",
                        rationale="Memberikan jaminan reliabilitas keputusan pada kondisi data nyata.",
                    ),
                ],
            )

        # Default / Novel topic: passes all 3 on first attempt
        return AdvisorOutput(
            critique=(
                "Ide yang diajukan mengeksplorasi irisan yang relatif jarang disentuh di "
                "korpus benchmark, terutama pada aspek verifikasi otomatis, keterlacakan bukti, "
                "dan representasi terstruktur dokumen akademik berbahasa Indonesia."
            ),
            research_gaps=[
                "Pipeline RAG standar jarang dilengkapi loop verifikasi kepatuhan berbasis graf.",
                "Minimnya benchmark evaluasi halusinasi sitasi pada dokumen akademik Indonesia.",
                "Integrasi guardrail privasi PII sebelum tahap generasi teks belum terstandarisasi.",
            ],
            proposals=[
                ProposalItem(
                    title="Otomatisasi Audit Kepatuhan Privasi Dokumen Akademik Berbasis Multi-Agent Graph RAG Terverifikasi",
                    method="Multi-Agent Graph RAG + Policy Rule Verifier [novel]",
                    novelty_angle="Verifikasi kepatuhan silang antara entitas graf dokumen dan aturan privasi",
                    rationale="Menjamin ketertelusuran bukti sekaligus pencegahan kebocoran data sensitif.",
                ),
                ProposalItem(
                    title="Deteksi Inkonsistensi Sitasi dan Klaim Metodologi pada Naskah Skripsi Menggunakan Retrieval Kontrastif",
                    method="Contrastive Dual-Encoder + Claim-Evidence Alignment [novel]",
                    novelty_angle="Penyelarasan klaim metode terhadap korpus abstrak berbasis graf sitasi lokal",
                    rationale="Membantu penelaahan kualitas akademik secara otomatis dan terukur.",
                ),
                ProposalItem(
                    title="Arsitektur Agen Penasihat Topik Skripsi Hemat-Kuota Berbasis Hybrid LinearSVC dan Semantic Caching",
                    method="Calibrated LinearSVC + Deterministic Guard + Semantic Cache [novel]",
                    novelty_angle="Orkestrasi berbiaya rendah dengan kalibrasi ambang batas berbasis data",
                    rationale="Menjaga akurasi klasifikasi domain sekaligus menekan latensi dan biaya API.",
                ),
            ],
        )


def build_mock_preview_store(project_root: Path | None = None) -> ArtifactStore:
    """Create a deterministic synthetic ArtifactStore for Offline Mock Preview."""
    root = project_root or PROJECT_ROOT
    rng = np.random.default_rng(42)

    corpus_specs = [
        (0, 26, "High", 1, "Sistem Pendukung Keputusan Pemilihan Produk Menggunakan Metode MOORA dan WASPAS"),
        (1, 19, "Medium", 3, "Klasifikasi Sentimen Ulasan Pengguna Aplikasi Menggunakan Metode Naive Bayes"),
        (2, 15, "Low", 2, "Implementasi Keamanan Pertukaran Data Akademik Menggunakan Kriptografi AES dan RSA"),
    ]
    emb_rows: list[np.ndarray] = []
    rows: list[dict[str, Any]] = []
    doc_no = 1

    for cid, count, _, base_kelas, base_title in corpus_specs:
        for idx in range(count):
            noise = rng.normal(0.0, 0.025, size=MOCK_DIM).astype(np.float32)
            emb_rows.append(l2_normalize(_basis_vec(cid) + noise))
            title = base_title if idx == 0 else f"{base_title} (Studi Kasus #{idx + 1})"
            rows.append(
                {
                    "No": doc_no,
                    "Judul": title,
                    "Abstrak": (
                        f"Penelitian simulasi pada klaster {cid} mengenai {base_title.lower()} "
                        "untuk evaluasi prototipe offline."
                    ),
                    "Kelas_asli": base_kelas if doc_no <= 24 else np.nan,
                    "predicted_domain": DEFAULT_CLASS_LABELS[base_kelas],
                    "cluster_id": cid,
                }
            )
            doc_no += 1

    embeddings = np.vstack(emb_rows).astype(np.float32)
    corpus_df = pd.DataFrame(rows)
    kmeans = KMeans(n_clusters=3, n_init=10, random_state=42).fit(embeddings)

    counts = np.bincount(kmeans.labels_, minlength=3)
    order = np.argsort(counts)[::-1]
    tier_map = ["High", "Medium", "Low"]
    keyword_bank = {
        0: ["moora", "waspas", "spk", "kriteria", "pemilihan", "produk"],
        1: ["sentimen", "nlp", "ulasan", "klasifikasi", "tfidf", "teks"],
        2: ["kriptografi", "aes", "rsa", "keamanan", "jaringan", "enkripsi"],
    }
    clusters_summary: list[dict[str, Any]] = []
    for rank, actual_cid in enumerate(order.tolist()):
        sample_idx = int(np.where(kmeans.labels_ == actual_cid)[0][0])
        sample_orig_cid = int(corpus_df.iloc[sample_idx]["cluster_id"])
        clusters_summary.append(
            {
                "cluster_id": int(actual_cid),
                "doc_count": int(counts[actual_cid]),
                "share_pct": round(float(counts[actual_cid]) / len(embeddings) * 100.0, 2),
                "saturation_tier": tier_map[rank],
                "keywords": keyword_bank.get(sample_orig_cid, ["informatika", "riset"]),
                "sample_titles": [str(corpus_df.iloc[sample_idx]["Judul"])],
            }
        )

    train_texts = [
        "sistem pendukung keputusan spk moora waspas topsis data mining",
        "prediksi penyakit menggunakan naive bayes dan decision tree",
        "klastering data pelanggan menggunakan algoritma k means",
        "sistem pakar diagnosa kerusakan berbasis certainty factor",
        "keamanan jaringan kriptografi enkripsi aes rsa firewall",
        "deteksi serangan ddos pada jaringan komputer lokal",
        "pengamanan dokumen digital dengan steganografi dan kriptografi",
        "audit kerentanan aplikasi web dan keamanan informasi",
        "klasifikasi sentimen ulasan mahasiswa nlp text mining bert",
        "peringkasan teks dokumen otomatis pemrosesan bahasa alami",
        "rag multi agent retrieval dokumen akademik bahasa indonesia",
        "topic modeling abstrak skripsi dengan latent dirichlet allocation",
        "deteksi objek citra medis menggunakan convolutional neural network",
        "pengenalan wajah real time menggunakan computer vision opencv",
        "sistem informasi manajemen arsip akademik berbasis graf",
        "klasifikasi citra tanaman menggunakan transfer learning cnn",
    ]
    train_labels = np.array([1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4])
    clf = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
            (
                "clf",
                CalibratedClassifierCV(
                    LinearSVC(class_weight="balanced", random_state=42),
                    cv=2,
                    method="sigmoid",
                ),
            ),
        ]
    )
    clf.fit(train_texts, train_labels)

    calibration = {
        "embedding_model": "mock-preview-16d",
        "corpus_size": len(corpus_df),
        "embedding_dim": MOCK_DIM,
        "recommended_thresholds": {
            "domain_floor": 0.45,
            "novelty_threshold": 0.80,
        },
    }

    return ArtifactStore(
        settings=Settings(project_root=root, max_retries=2),
        classifier=clf,
        embeddings=embeddings,
        kmeans=kmeans,
        cluster_summary={"clusters": clusters_summary},
        corpus_index=corpus_df,
        calibration=calibration,
        class_labels=dict(DEFAULT_CLASS_LABELS),
        use_stemming=False,
    )


def build_mock_preview_bundle(
    step_delay: float = 0.25,
    project_root: Path | None = None,
) -> tuple[ArtifactStore, MockPreviewEmbeddingClient, MockPreviewLLMClient]:
    """Return `(store, embed_client, llm_client)` for isolated offline preview."""
    return (
        build_mock_preview_store(project_root=project_root),
        MockPreviewEmbeddingClient(step_delay=step_delay),
        MockPreviewLLMClient(step_delay=step_delay),
    )
