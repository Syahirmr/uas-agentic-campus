# Agentic Campus — Autonomous Thesis Proposal Advisor & Novelty Checker

**Mata Kuliah:** `CPMK0503 — UAS Natural Language Processing` · **Status:** `FROZEN / READY FOR GITHUB & PADLET` · **Runtime:** `Python 3.14.0` · **Stack:** `LangGraph` + `scikit-learn` + `Google GenAI` + `Streamlit`

> [!TIP]
> **Video Demo Aplikasi & Pengujian Langsung (09:15):**  
> [Tonton Video Demo (09:15) di Google Drive](https://drive.google.com/file/d/1yFvLb1sdxu_QsGspz9iSRPMeC3Tu1kXy/view?usp=sharing)

**Agentic Campus** adalah sistem penasihat proposal skripsi dan pemeriksa kebaruan (*novelty checker*) otonom untuk bidang Teknik Informatika. Sistem mengevaluasi ide atau draf ringkasan skripsi mahasiswa terhadap **1.136 judul & abstrak skripsi Informatika berbahasa Indonesia** sebagai korpus *benchmark* lintas kampus (*campus-agnostic* — **Topic Saturation & Research Gap Analyzer**).

> [!IMPORTANT]
> **Batasan Jujur Dataset:** Korpus berjumlah **1.136 entri** (`200` berlabel `Kelas` 1–4 dan `936` tidak berlabel) **tidak memiliki kolom tahun terbit** maupun identitas kampus/pembimbing. Karena itu, sistem menganalisis kepadatan klaster topik dan kemiripan semantik (*Topic Saturation & Research Gap*), **bukan** peramalan tren tahunan (*year-over-year trend tracker*).

---

## Mengapa Agentic AI (vs. Linear RAG)?

Pendekatan *Linear RAG* konvensional hanya melakukan satu kali pencarian vektor (*retrieve*) lalu satu kali generasi teks (*generate*) tanpa validasi ruang lingkup maupun jaminan bahwa judul baru yang disarankan LLM bebas dari tabrakan topik jenuh di arsip.

**Agentic Campus** mengorkestrasi graf berstatus (`LangGraph StateGraph`) beranggotakan 6 node dengan *Adaptive Input Guard* hemat kuota, audit multi-alat deterministik lokal, dan **Autonomous Self-Verification Loop**:

```text
[Input Ide / Draf Skripsi]
         │
         ▼
1. input_guard_node  (Cek >= 5 token bermakna & cosine similarity vs domain_floor 0.8279)
         │
         ├──(too_vague / off_topic)──► 2a. clarification_node (0 LLM call + 3 klaster Low-Saturation)
         │                                       └──► [Laporan Klarifikasi]
         │
         └──(valid)──────────────────► 2b. domain_and_novelty_audit_node
                                           (LinearSVC + Dedup Cosine Top-5 + K-Means Saturation)
                                                 │
                                                 ▼
                                       3. proposal_advisor_node
                                          (Gemini Flash Structured JSON: Kritik, Celah, 3 Usulan)
                                                 │
                                                 ▼
                                       4. self_verification_node
                                          (1 Batch Embedding: Uji 3 Usulan vs 1.136 Korpus)
                                                 │
             ┌──(Ada tabrakan >= 0.8905 & retry < 2: suntik feedback ke step 3)──┘
             │
             └──(Semua < 0.8905 atau retry == 2)──► 5. report_synthesizer_node
                                                          └──► [Laporan Audit & 3 Usulan]
```

**Keunggulan Arsitektural:**
1. **Zero-Waste Adaptive Guard:** Input terlalu singkat (`< 5` token bermakna) ditolak dengan `0` panggilan API; input di luar ruang lingkup TI (`domain_similarity_score < 0.8279`) langsung diarahkan ke `clarification_node` (`0` panggilan LLM) beserta 3 inspirasi klaster topik berkejenuhan rendah.
2. **Autonomous Self-Verification Loop (`max_retries=2`):** Tiga usulan baru hasil LLM ditembakkan balik dalam satu batch embedding ke seluruh 1.136 vektor arsip. Jika ada usulan yang menabrak (`>= 0.8905`), agen menyuntikkan judul arsip penabrak dan skor kemiripannya ke `verification_feedback` untuk revisi mandiri (anggaran terkunci `1–3` LLM call per kueri valid).
3. **Strict Architectural Isolation:** Seluruh logika orkestrasi berada di `core/` dengan **0 impor UI** (`streamlit`/`fastapi` dilarang dan diverifikasi lewat AST test), terpisah bersih dari lapisan antarmuka *Warm Academic Editorial* di `app/`.

---

## Temuan Ilmiah & Sorotan Rekayasa Empiris

- **Supervised Domain Classifier (`4` Konsentrasi TI):**
  - `TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)` + `CalibratedClassifierCV(LinearSVC(class_weight='balanced', random_state=42), cv=5, method='sigmoid')`.
  - Dilatih **eksklusif** pada **200 entri berlabel ground-truth** (`Kelas` 1–4, bebas kebocoran dari 936 baris tanpa label) menggunakan 5-Fold Stratified CV (`SEED=42`).
  - Mencapai **CV Accuracy `87.50%`** (`± 4.47%`), CV Macro-F1 `0.8528`, dan **OOF Macro-F1 `0.8579`** dengan prapemrosesan `light_clean_natural` (tanpa stemming Sastrawi saat inferensi agar bebas *train-serve skew*).
- **Dense Semantic Space & K-Means Saturation Clustering:**
  - `gemini-embedding-001` (`3,072`-dimensi ternormalisasi L2, `task_type="SEMANTIC_SIMILARITY"`) menghasilkan matriks vektor `(1136, 3072)`.
  - Seleksi jumlah klaster berbasis *Cosine Silhouette Score* (`K in [6, 8, 10, 12, 15]`, syarat ukuran `>= 15`) menetapkan **`K=10` (`cosine silhouette = 0.1246`, ukuran `45–200` dokumen)** dengan ekstraksi top-8 kata kunci **`c-TF-IDF`** untuk tingkat saturasi `High` / `Medium` / `Low`.
- **Audit Duplikat Korpus & Kalibrasi Runtime-Matched:**
  - Audit data menemukan **290 baris judul duplikat (`145` judul unik)** serta `35` pasangan varian kapitalisasi/tanda hubung (`>= 0.99`), yang sebelumnya mengerek ambang doc-to-doc menjadi `0.9935` (`domain_floor = 0.8589`).
  - Diselesaikan lewat deduplikasi hasil pencarian berbasis `normalize_title_key()` di `search_similar_theses()` (tanpa mengubah indeks baris `embeddings.npy`) dan kalibrasi kueri pendek *runtime-matched* (Group A `20` judul berlabel, Group B `8` ide TI modern, Group C `8` probe non-TI) -> **`domain_floor = 0.8279`** dan **`novelty_threshold = 0.8905`**.
- **Optimasi Latensi, Ketahanan API, & Pengujian Offline:**
  - Penggunaan **`gemini-3.5-flash-lite`** dengan bypass `thinking_config` pada varian `*-lite` serta timeout HTTP `30s` mempercepat latensi ~9× dari **`90.88s` → `5.38s–10.07s`**.
  - Dilengkapi cache embedding kueri lokal SHA-256 (`artifacts/query_embed_cache.json`), rantai *fallback* otomatis untuk gangguan transien `503/504` (`gemini-3.5-flash-lite` → `gemini-3.1-flash-lite` → `gemini-3.5-flash`), serta banner error aman (`st.error`) di UI.
  - **`13/13` pengujian otomatis (`pytest`) lolos 100% offline** (`8` pengujian graf, deduplikasi, fallback `503`, & AST `0` impor UI di `tests/test_agent_graph.py`; `5` pengujian UI `AppTest` & anti-XSS/CSS-leak di `tests/test_streamlit_ui.py`).

---

## Ringkasan Validasi Live E2E (`scripts/run_e2e_demo_check.py`)

| Skenario Uji | Route | Similarity Awal | Latency | LLM Calls | Status Verifikasi |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `vague_or_off_topic` | `off_topic` | `0.7852` (`< 0.8279`) | `111.42 ms` | `0` | Ditolak Input Guard (hemat kuota) |
| `saturated_topic` | `valid` | `0.8845` (`High` sat.) | `10,068.52 ms` | `1` | 3 usulan `Verified Novel` (`0.8589–0.8701`) |
| `novel_topic` | `valid` | `0.8574` (`>= 0.8279`) | `5,382.21 ms` | `1` | 3 usulan `Verified Novel` (`0.8488–0.8550`) |
| Uji Sensitivitas (`override=0.8600`) | `valid` | `>= 0.8600` | `12,435.72 ms` | `3` | `retry_count = 2` bersih tanpa error JSON |

---

## Struktur Proyek

```text
uas-agentic-campus/
├── .env.example                    # Template environment variable (salin ke .env; .env di-ignore)
├── .gitignore                      # Mengabaikan .env, .env.* (!.env.example), cache query, venv, __pycache__
├── .streamlit/config.toml          # Tema terang Warm Academic Editorial
├── requirements.txt                # Versi dependensi terkunci (Python 3.14.0)
├── core/                           # Mesin LangGraph & alat lokal (0 impor UI)
│   ├── config.py                   # Loader .env, path artefak, calibration.json
│   ├── state.py                    # Skema Pydantic AdvisorOutput & TypedDict AgentState
│   ├── text_utils.py               # Normalisasi teks untuk embedding & LinearSVC
│   ├── tools.py                    # ArtifactStore, Gemini clients + fallback 503/504, 3 local tools + dedup
│   ├── nodes.py                    # 6 node agen + self-verification loop
│   └── graph.py                    # Kompilasi StateGraph, run_agent(), stream_agent()
├── scripts/                        # Pipeline offline & validasi E2E
│   ├── build_classifier.py
│   ├── build_embeddings_and_clusters.py
│   └── run_e2e_demo_check.py
├── app/                            # Lapisan UI Streamlit tipis + mode pratinjau mock terisolasi
│   ├── streamlit_app.py
│   ├── ui_components.py
│   └── mock_preview.py
├── data/
│   ├── raw/data_gabungan.csv       # 1.136 entri mentah
│   └── processed/data_clean.csv    # 1.136 entri terpraproses
├── artifacts/                      # 8 artefak utama terkalibrasi (< 100 MB per file)
│   ├── domain_classifier.joblib
│   ├── classifier_metrics.json
│   ├── embeddings.npy              # (1136, 3072) float32 ternormalisasi L2 (13.31 MB)
│   ├── kmeans_clusters.joblib
│   ├── cluster_summary.json
│   ├── corpus_index.csv
│   ├── calibration.json
│   └── e2e_validation_report.json
└── tests/                          # Suite pengujian otomatis offline (13 tests)
    ├── test_agent_graph.py
    └── test_streamlit_ui.py
```

---

## Panduan Reproduksi (Windows PowerShell)

Jalankan seluruh perintah berikut dari dalam direktori `uas-agentic-campus`:

```powershell
# 1. Instalasi dependensi pada Python 3.14
C:\Python314\python.exe -m pip install -r requirements.txt

# 2. Konfigurasi environment (.env diabaikan oleh .gitignore)
Copy-Item .env.example .env
# Isi GEMINI_API_KEY=<API_KEY_ANDA> di dalam .env
# Model default: GEMINI_LLM_MODEL=gemini-3.5-flash-lite, GEMINI_EMBEDDING_MODEL=gemini-embedding-001

# 3. (Opsional) Bangun ulang classifier & rekalibrasi tanpa re-embed 1.136 korpus
C:\Python314\python.exe -B scripts\build_classifier.py
C:\Python314\python.exe -B -u scripts\build_embeddings_and_clusters.py --recalibrate-only

# 4. Jalankan suite pengujian unit & UI (100% offline, 0 API call -> 13 passed)
C:\Python314\python.exe -B -m pytest -q -p no:cacheprovider tests

# 5. Validasi alur E2E (--dry-run untuk simulasi offline, atau tanpa flag untuk Live API)
C:\Python314\python.exe -B scripts\run_e2e_demo_check.py --dry-run
C:\Python314\python.exe -B scripts\run_e2e_demo_check.py

# 6. Luncurkan aplikasi web Streamlit (Live Mode aktif otomatis bila artefak lengkap)
C:\Python314\python.exe -m streamlit run app\streamlit_app.py
```
