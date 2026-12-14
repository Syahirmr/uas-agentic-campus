"""Offline mocked unit and integration tests for the Phase 2 LangGraph engine."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.calibration import CalibratedClassifierCV
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.config import Settings
from core.graph import run_agent, stream_agent
from core.state import AdvisorOutput, ProposalItem
from core.tools import (
    ArtifactStore,
    GeminiLLMClient,
    l2_normalize,
    normalize_title_key,
    search_similar_theses,
)

SYNTHETIC_DIM = 16


def _basis_vec(index: int, dim: int = SYNTHETIC_DIM) -> np.ndarray:
    vec = np.zeros(dim, dtype=np.float32)
    vec[index] = 1.0
    return vec


class MockEmbeddingClient:
    """Deterministic offline embedding mock returning L2-normalized 16-dim vectors."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def _encode_single(self, text: str) -> np.ndarray:
        low = text.lower()
        if "rendang" in low or "sepak bola" in low or "memasak" in low:
            # Orthogonal to corpus subspace (clusters live on axes 0, 1, 2)
            return _basis_vec(15)
        if "saturated_anchor" in low or "duplikat persis" in low:
            # Mirrors corpus cluster 0 closely (cosine ~ 1.0 >= novelty_threshold)
            return _basis_vec(0)
        if "novel_angle" in low:
            # Cosine vs axis 0 is 0.40 (< novelty_threshold 0.80), while non-zero
            vec = np.zeros(SYNTHETIC_DIM, dtype=np.float32)
            vec[0] = 0.40
            vec[10] = float(np.sqrt(1.0 - 0.40**2))
            return l2_normalize(vec)
        # Default valid informatics query -> near cluster 0 (cosine ~ 0.96)
        vec = np.zeros(SYNTHETIC_DIM, dtype=np.float32)
        vec[0] = 0.96
        vec[3] = float(np.sqrt(1.0 - 0.96**2))
        return l2_normalize(vec)

    def embed_texts(self, texts: list[str]) -> tuple[np.ndarray, int]:
        self.calls.append(list(texts))
        vecs = np.vstack([self._encode_single(t) for t in texts]).astype(np.float32)
        return l2_normalize(vecs), 1


class MockLLMClient:
    """Deterministic structured LLM mock returning scripted AdvisorOutput responses."""

    def __init__(self, responses: list[AdvisorOutput]) -> None:
        self._responses = list(responses)
        self.prompts: list[tuple[str, str]] = []

    def generate_structured(
        self, system_prompt: str, user_prompt: str
    ) -> AdvisorOutput:
        self.prompts.append((system_prompt, user_prompt))
        idx = min(len(self.prompts) - 1, len(self._responses) - 1)
        return self._responses[idx]


def _make_proposal(prefix: str, idx: int) -> ProposalItem:
    return ProposalItem(
        title=f"{prefix} Analisis Topik Informatika Ke-{idx}",
        method="Hybrid Transformer dan Graph Neural Network",
        novelty_angle=f"{prefix} sudut kebaruan spesifik ke-{idx}",
        rationale=f"Menjawab celah riset teridentifikasi pada subtopik ke-{idx}.",
    )


def _make_advisor_output(tags: list[str]) -> AdvisorOutput:
    return AdvisorOutput(
        critique="Topik awal sudah relevan namun perlu diferensiasi metode.",
        research_gaps=[
            "Evaluasi lintas domain belum teruji",
            "Minim baseline efisiensi komputasi",
        ],
        proposals=[_make_proposal(tag, i + 1) for i, tag in enumerate(tags)],
    )


@pytest.fixture()
def synthetic_store() -> ArtifactStore:
    """Build a complete in-memory ArtifactStore with dim=16 (independent of live artifacts)."""
    rng = np.random.default_rng(42)

    # 3 clusters x 20 docs = 60 docs (High=25, Medium=20, Low=15)
    cluster_specs = [(0, 25, "High"), (1, 20, "Medium"), (2, 15, "Low")]
    emb_rows: list[np.ndarray] = []
    rows: list[dict[str, object]] = []
    doc_no = 1

    domain_map = {
        1: "Sistem Cerdas, SPK, & Data Mining Terapan",
        2: "Keamanan Informasi, Kriptografi, & Jaringan Mobile",
        3: "Pemrosesan Bahasa Alami (NLP) & Text Mining",
        4: "Computer Vision, Grafika Citra, & Sistem Informasi",
    }

    for cid, count, _ in cluster_specs:
        for i in range(count):
            noise = rng.normal(0.0, 0.02, size=SYNTHETIC_DIM).astype(np.float32)
            base = _basis_vec(cid) + noise
            emb_rows.append(l2_normalize(base))
            kelas = (cid % 4) + 1
            rows.append(
                {
                    "No": doc_no,
                    "Judul": f"Skripsi Contoh Klaster {cid} Nomor {i + 1}",
                    "Abstrak": f"Abstrak penelitian informatika tentang topik klaster {cid}.",
                    "Kelas_asli": kelas if doc_no <= 20 else np.nan,
                    "predicted_domain": domain_map[kelas],
                    "cluster_id": cid,
                }
            )
            doc_no += 1

    embeddings = np.vstack(emb_rows).astype(np.float32)
    corpus_df = pd.DataFrame(rows)
    kmeans = KMeans(n_clusters=3, n_init=10, random_state=42).fit(embeddings)

    # Map actual fitted cluster IDs to saturation metadata consistently
    counts = np.bincount(kmeans.labels_, minlength=3)
    order = np.argsort(counts)[::-1]
    tier_by_rank = ["High", "Medium", "Low"]
    clusters_summary = []
    for rank, actual_cid in enumerate(order.tolist()):
        clusters_summary.append(
            {
                "cluster_id": int(actual_cid),
                "doc_count": int(counts[actual_cid]),
                "share_pct": round(float(counts[actual_cid]) / len(embeddings) * 100, 2),
                "saturation_tier": tier_by_rank[rank],
                "keywords": [f"kw_{actual_cid}_{j}" for j in range(6)],
                "sample_titles": [f"Sample {actual_cid}"],
            }
        )

    # Tiny calibrated LinearSVC trained on 16 synthetic labeled texts (4 per class)
    train_texts = [
        "sistem pendukung keputusan spk saw topsis data mining",
        "prediksi penyakit menggunakan decision tree dan naive bayes",
        "klastering pelanggan menggunakan k means data mining",
        "sistem pakar diagnosa penyakit berbasis certainty factor",
        "keamanan jaringan kriptografi enkripsi aes rsa",
        "deteksi serangan ddos pada jaringan komputer menggunakan firewall",
        "pengamanan pesan citra menggunakan steganografi dan aes",
        "analisis kerentanan keamanan sistem informasi berbasis mobile",
        "klasifikasi sentimen ulasan nlp menggunakan bert dan svm",
        "peringkasan teks otomatis berita bahasa indonesia text mining",
        "chatbot layanan akademik menggunakan pemrosesan bahasa alami",
        "analisis topik abstrak skripsi dengan latent dirichlet allocation",
        "deteksi objek citra medis menggunakan convolutional neural network",
        "pengenalan wajah real time computer vision dan opencv",
        "sistem informasi manajemen inventaris gudang berbasis web",
        "klasifikasi citra daun tanaman menggunakan transfer learning cnn",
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
        "recommended_thresholds": {
            "domain_floor": 0.45,
            "novelty_threshold": 0.80,
        }
    }

    return ArtifactStore(
        settings=Settings(project_root=PROJECT_ROOT, max_retries=2),
        classifier=clf,
        embeddings=embeddings,
        kmeans=kmeans,
        cluster_summary={"clusters": clusters_summary},
        corpus_index=corpus_df,
        calibration=calibration,
        class_labels=domain_map,
        use_stemming=False,
    )


def test_too_vague_routing(synthetic_store: ArtifactStore) -> None:
    embed = MockEmbeddingClient()
    llm = MockLLMClient([])

    state = run_agent(
        "skripsi AI",
        store=synthetic_store,
        embed_client=embed,
        llm_client=llm,
    )

    assert state["route_decision"] == "too_vague"
    assert state["api_calls_used"] == {"llm": 0, "embedding": 0}
    assert state["final_report"]["status"] == "clarification_required"
    assert len(state["final_report"]["suggested_low_saturation_clusters"]) == 3
    nodes = [e["node"] for e in state["trace_log"]]
    assert nodes == ["input_guard_node", "clarification_node"]


def test_off_topic_routing(synthetic_store: ArtifactStore) -> None:
    embed = MockEmbeddingClient()
    llm = MockLLMClient([])

    state = run_agent(
        "Resep cara membuat rendang daging sapi empuk khas masakan Padang",
        store=synthetic_store,
        embed_client=embed,
        llm_client=llm,
    )

    assert state["route_decision"] == "off_topic"
    assert state["domain_similarity_score"] < 0.45
    assert state["api_calls_used"] == {"llm": 0, "embedding": 1}
    assert state["final_report"]["status"] == "clarification_required"
    nodes = [e["node"] for e in state["trace_log"]]
    assert nodes == ["input_guard_node", "clarification_node"]


def test_valid_first_pass_novel(synthetic_store: ArtifactStore) -> None:
    embed = MockEmbeddingClient()
    llm = MockLLMClient(
        [_make_advisor_output(["novel_angle", "novel_angle", "novel_angle"])]
    )

    state = run_agent(
        "Klasifikasi sentimen ulasan mahasiswa berbahasa Indonesia menggunakan IndoBERT",
        store=synthetic_store,
        embed_client=embed,
        llm_client=llm,
    )

    assert state["route_decision"] == "valid"
    assert state["retry_count"] == 0
    assert state["api_calls_used"] == {"llm": 1, "embedding": 2}
    assert len(embed.calls) == 2
    assert len(embed.calls[1]) == 3  # single batched call for all 3 proposals
    proposals = state["final_report"]["proposals"]
    assert len(proposals) == 3
    assert all(p["status_badge"] == "Verified Novel" for p in proposals)


def test_self_verification_retry_then_pass(synthetic_store: ArtifactStore) -> None:
    embed = MockEmbeddingClient()
    llm = MockLLMClient(
        [
            _make_advisor_output(["saturated_anchor", "novel_angle", "novel_angle"]),
            _make_advisor_output(["novel_angle", "novel_angle", "novel_angle"]),
        ]
    )

    observed_feedbacks: list[str] = []
    final_state: dict = {}
    for update in stream_agent(
        "Analisis sentimen dan deteksi topik berita akademik menggunakan metode SVM",
        store=synthetic_store,
        embed_client=embed,
        llm_client=llm,
    ):
        for node_name, payload in update.items():
            if node_name == "self_verification_node" and payload.get("verification_feedback"):
                observed_feedbacks.append(payload["verification_feedback"])
            final_state.update(payload)

    assert final_state["retry_count"] == 1
    assert len(observed_feedbacks) == 1
    assert "terlalu mirip" in observed_feedbacks[0]
    assert "PERINGATAN VERIFIKASI ULANG" in llm.prompts[1][1]
    assert final_state["api_calls_used"] == {"llm": 2, "embedding": 3}

    nodes = [e["node"] for e in final_state["trace_log"]]
    assert nodes.count("proposal_advisor_node") == 2
    assert nodes.count("self_verification_node") == 2
    assert all(
        p["status_badge"] == "Verified Novel"
        for p in final_state["final_report"]["proposals"]
    )


def test_max_retries_termination_guard(synthetic_store: ArtifactStore) -> None:
    embed = MockEmbeddingClient()
    # Always returns 1 saturated + 2 novel proposals across all attempts
    saturated_output = _make_advisor_output(
        ["saturated_anchor", "novel_angle", "novel_angle"]
    )
    llm = MockLLMClient([saturated_output, saturated_output, saturated_output])

    state = run_agent(
        "Klasifikasi topik abstrak penelitian informatika menggunakan TF-IDF dan SVM",
        store=synthetic_store,
        embed_client=embed,
        llm_client=llm,
        max_retries=2,
    )

    assert state["retry_count"] == 2
    assert state["api_calls_used"] == {"llm": 3, "embedding": 4}
    assert state["final_report"]["status"] == "completed"

    badges = [p["status_badge"] for p in state["final_report"]["proposals"]]
    assert badges[0] == "Best-Effort (Near Existing Work)"
    assert badges[1] == "Verified Novel"
    assert badges[2] == "Verified Novel"


def test_core_has_zero_ui_imports() -> None:
    core_dir = PROJECT_ROOT / "core"
    forbidden = {"streamlit", "fastapi", "gradio", "dash", "flask"}
    py_files = list(core_dir.glob("*.py"))
    assert len(py_files) >= 5

    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0].lower()
                    assert top not in forbidden, f"Forbidden UI import '{top}' in {path}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0].lower()
                assert top not in forbidden, f"Forbidden UI import '{top}' in {path}"


def test_search_similar_theses_deduplicates_titles(
    synthetic_store: ArtifactStore,
) -> None:
    embs = synthetic_store.get_embeddings().copy()
    df = synthetic_store.get_corpus_index().copy()

    # Place 7 controlled documents along axis 15 (orthogonal to baseline clusters)
    # where top-3 entries share normalized duplicates/variants of the same title.
    specs = [
        (1.00, "Sistem Pakar Diagnosa Penyakit - Fuzzy"),
        (0.99, "sistem pakar diagnosa penyakit fuzzy"),
        (0.98, "  Sistem Pakar   Diagnosa Penyakit, Fuzzy!  "),
        (0.95, "Deteksi Anomali Jaringan Berbasis Graph Neural Network"),
        (0.92, "Optimasi Penjadwalan Kuliah Menggunakan Algoritma Genetika"),
        (0.90, "Analisis Sentimen Ulasan Aplikasi Kampus Dengan IndoBERT"),
        (0.88, "Klasifikasi Citra Medis Menggunakan Vision Transformer"),
    ]
    for idx, (cos_sim, title) in enumerate(specs):
        vec = np.zeros(SYNTHETIC_DIM, dtype=np.float32)
        vec[15] = cos_sim
        vec[14] = float(np.sqrt(max(0.0, 1.0 - cos_sim**2)))
        embs[idx] = l2_normalize(vec)
        df.loc[idx, "Judul"] = title

    synthetic_store._embeddings = l2_normalize(embs)
    synthetic_store._corpus_index = df

    res = search_similar_theses(_basis_vec(15), synthetic_store, top_k=5)
    assert res["max_similarity"] == pytest.approx(1.0, abs=1e-4)

    matches = res["matches"]
    assert len(matches) == 5
    titles = [m["title"] for m in matches]
    assert titles == [
        "Sistem Pakar Diagnosa Penyakit - Fuzzy",
        "Deteksi Anomali Jaringan Berbasis Graph Neural Network",
        "Optimasi Penjadwalan Kuliah Menggunakan Algoritma Genetika",
        "Analisis Sentimen Ulasan Aplikasi Kampus Dengan IndoBERT",
        "Klasifikasi Citra Medis Menggunakan Vision Transformer",
    ]
    assert len({normalize_title_key(t) for t in titles}) == 5


def test_gemini_llm_client_fallback_on_503(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace
    from google.genai import errors as genai_errors

    monkeypatch.setattr("core.tools.time.sleep", lambda *_args, **_kwargs: None)

    expected = _make_advisor_output(["novel_angle", "novel_angle", "novel_angle"])
    called_models: list[str] = []

    class _FakeModels:
        def generate_content(self, *, model: str, contents: str, config: object):
            called_models.append(model)
            if model == "gemini-3.5-flash-lite":
                raise genai_errors.APIError(
                    503,
                    {"error": {"message": "Service unavailable", "status": "UNAVAILABLE"}},
                )
            return SimpleNamespace(
                parsed=expected,
                text="",
                usage_metadata=SimpleNamespace(
                    prompt_token_count=100,
                    candidates_token_count=200,
                    thoughts_token_count=None,
                ),
            )

    fake_client = SimpleNamespace(models=_FakeModels())
    llm = GeminiLLMClient(
        settings=Settings(
            project_root=PROJECT_ROOT,
            gemini_llm_model="gemini-3.5-flash-lite",
        ),
        client=fake_client,
    )

    out = llm.generate_structured("sys", "usr")
    assert out == expected
    assert called_models == [
        "gemini-3.5-flash-lite",
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
    ]
    assert llm.last_call_metadata["model"] == "gemini-3.1-flash-lite"
    assert llm.last_call_metadata["fallback_used"] is True
