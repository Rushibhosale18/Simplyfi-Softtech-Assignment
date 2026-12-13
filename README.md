# RAG-Based Dataset Chatbot

A production-structured **Retrieval-Augmented Generation (RAG)** chatbot built in Python that answers user questions strictly from an uploaded **CSV** or **JSON** dataset using semantic embeddings (`all-MiniLM-L6-v2`), **FAISS** (`IndexFlatIP`) vector search, **Groq** open-weight LLMs, multi-layer hallucination prevention, and a **Streamlit** chat interface.

---

## 1. Project Overview

Standard AI chatbots rely on parametric knowledge learned during pre-training, which makes them prone to guessing or inventing facts when asked about private, institutional, or domain-specific records. **RAG-Based Dataset Chatbot** solves this by grounding every response in retrieved rows from a supplied CSV or JSON dataset.

The application ships with a curated sample College FAQ dataset ([data/college_faq.csv](data/college_faq.csv), 35 records) created in line with the assignment's recommended College/University FAQ format, and also allows users to upload any custom CSV or JSON dataset at runtime.

---

## 2. Problem Statement

Given a structured dataset (such as a College FAQ CSV or product/course JSON), users need a natural-language conversational interface that can:
- Understand paraphrased or semantically similar questions (not just exact keyword matches).
- Retrieve the most relevant records with measurable similarity scores.
- Answer strictly from those retrieved records without using outside LLM knowledge.
- Refuse unsupported or out-of-dataset questions using a deterministic fallback response:

```text
I could not find this information in the provided dataset.
```

---

## 3. Project Objectives

- Load, inspect, clean, and deduplicate CSV and JSON datasets while preserving traceable `source_id` references.
- Convert dataset rows into searchable documents (chunking long records when needed).
- Generate normalized dense vector embeddings using Sentence Transformers (`all-MiniLM-L6-v2`).
- Index and search embeddings using FAISS (`IndexFlatIP`) for cosine similarity retrieval.
- Validate retrieved matches against a calibrated cosine similarity threshold before invoking the LLM.
- Generate grounded answers via Groq API using a strict system prompt and post-generation validation.
- Present an interactive, clean Streamlit UI with source transparency and live dataset upload.

---

## 4. Features

- **Multi-format Dataset Ingestion**: Supports `.csv` (UTF-8/UTF-8-SIG/Latin-1) and `.json` (JSON array, wrapped list objects, and NDJSON).
- **Automated Preprocessing**: Detects FAQ columns (`question`, `answer`, `category`, `id`) as well as arbitrary tabular/JSON schemas, strips empty/null markers, removes duplicates, and chunks long records while preserving original `source_id`.
- **Cached Semantic Embeddings**: Loads `all-MiniLM-L6-v2` once and generates L2-normalized 384-dimensional vectors.
- **Persistent FAISS Vector Store**: Uses `faiss.IndexFlatIP` with synchronized metadata persistence (`vector_store/dataset.index` and `vector_store/metadata.json`).
- **4-Layer Hallucination Prevention**:
  1. **Retrieval & Threshold Gate**: Rejects weak/unrelated queries below `SIMILARITY_THRESHOLD` before calling the LLM.
  2. **Strict Grounding Prompt**: Instructs the Groq LLM to treat retrieved context as untrusted reference data and forbid outside knowledge.
  3. **Post-Generation Validation**: Rejects empty outputs, external-knowledge phrases, or answers with zero content-token overlap against retrieved records.
  4. **Source Citation Tracking**: Displays exact `source_id`, original question/answer, and similarity score for every grounded answer.
- **Interactive SaaS UI (`DataMind AI`)**:
  - Dark navy sidebar with `New Chat`, `Chat History` session switcher, dataset upload, active dataset metadata, and system status indicator.
  - Clean light workspace with 4 KPI metric cards (`Total Records`, `Indexed Documents`, `Embedding Model`, `Knowledge Base Status`), collapsible `Upload Your Knowledge Base` and `System Analytics & Diagnostics` panels, `View Sources` citation cards, and 3 dataset-derived suggested questions.
  - Mobile-first responsive design verified across `320px`, `375px`, `390px`, `430px`, `768px`, `1024px`, and `1440px` viewports with zero horizontal overflow.

---

## 5. Technology Stack

- **Python 3.11+**: Core programming language powering data processing, retrieval, and orchestration.
- **Pandas**: Tabular data manipulation library used to read CSV/JSON files, normalize missing values, and deduplicate records.
- **NumPy**: Numerical array library used to manage `float32` embedding matrices and L2 vector normalization.
- **Sentence Transformers (`all-MiniLM-L6-v2`)**: Lightweight neural embedding model that converts sentences into 384-dimensional semantic vectors so paraphrased questions map close to relevant answers.
- **FAISS CPU (`IndexFlatIP`)**: Facebook AI Similarity Search library providing fast exact inner-product search. When vectors are L2-normalized, inner product equals cosine similarity.
- **Groq API**: High-speed LLM inference platform hosting open-weight models (such as `llama-3.3-70b-versatile`, `llama-3.1-8b-instant`, `openai/gpt-oss-120b`, `openai/gpt-oss-20b`).
- **Streamlit**: Python web framework for building interactive data and AI chat interfaces without writing separate frontend code.
- **python-dotenv**: Loads API keys and runtime parameters safely from `.env` files.
- **Pytest**: Automated testing framework verifying dataset loading, retrieval accuracy, and grounding/fallback rules.

---

## 6. System Architecture

```text
Dataset (CSV / JSON)
       |
       v
Data Loading (src/data_loader.py - Pandas)
       |
       v
Data Cleaning & Chunking (src/preprocessing.py)
       |
       v
Sentence Transformers (src/embeddings.py - all-MiniLM-L6-v2)
       |
       v
Normalized Text Embeddings (384-d float32)
       |
       v
FAISS Vector Index (src/vector_store.py - IndexFlatIP)
       |
       |   <--- User Question
       v
Query Embedding -> FAISS Similarity Search -> Top-K Records -> Similarity Threshold Gate
                                                                     |
                                         [Below Threshold] --------->+---------> [Above Threshold]
                                                |                                       |
                                                v                                       v
                                   Exact Fallback Response                    Groq LLM (src/llm.py)
                                                                                        |
                                                                                        v
                                                                      Grounded Answer Validation (src/chatbot.py)
                                                                                        |
                                                                                        v
                                                                             Streamlit Chatbot UI (app.py)
```

---

## 7. RAG Pipeline Explanation

1. **Ingestion & Preprocessing**: Each valid row is assigned a unique `source_id` (e.g., `FAQ-001`) and formatted into a readable text block (`Question: ... \n Answer: ...`). Records longer than `MAX_CHUNK_CHARS` are split into overlapping chunks preserving `source_id`.
2. **Indexing**: `EmbeddingService` encodes all documents using `all-MiniLM-L6-v2` and normalizes vectors to unit length. `FAISSVectorStore` stores them in `IndexFlatIP` alongside synchronized JSON metadata.
3. **Retrieval**: On each user question, `SemanticRetriever` embeds the question using the same model, searches FAISS for the top `TOP_K` (default `3`) records, and computes cosine similarity scores.
4. **Threshold Validation**: Only records with `score >= SIMILARITY_THRESHOLD` pass into the LLM context. If no record meets the threshold, the pipeline skips the LLM call and immediately returns `"I could not find this information in the provided dataset."`.
5. **Grounded Generation & Validation**: `GroqLLMClient` sends the strict grounding system prompt plus the retrieved context to Groq. `validate_grounded_answer()` verifies the response is non-empty, grounded in the retrieved context, and free of external-knowledge disclaimers before displaying the answer and source cards in Streamlit.

---

## 8. Project Folder Structure

```text
rag-dataset-chatbot/
│
├── data/
│   └── college_faq.csv          # Curated sample College FAQ dataset (35 records)
│
├── src/
│   ├── __init__.py
│   ├── config.py                # Environment configuration, constants, logging setup
│   ├── data_loader.py           # CSV/JSON ingestion and validation
│   ├── preprocessing.py         # Cleaning, deduplication, schema detection, chunking
│   ├── embeddings.py            # Cached SentenceTransformer encoding + L2 normalization
│   ├── vector_store.py          # FAISS IndexFlatIP build, search, save/load
│   ├── retriever.py             # Top-k retrieval and similarity threshold filtering
│   ├── llm.py                   # Groq API client, strict grounding prompt, error handling
│   └── chatbot.py               # End-to-end RAG orchestration and answer validation
│
├── vector_store/
│   └── .gitkeep                 # Directory for persisted FAISS index & metadata
│
├── tests/
│   ├── test_data_loader.py      # Dataset loading, cleaning, deduplication, chunking tests
│   ├── test_retriever.py        # Normalization, FAISS roundtrip, semantic retrieval tests
│   └── test_grounding.py        # Fallback enforcement and grounding validation tests
│
├── screenshots/                 # Genuine mobile & desktop UI screenshots and capture guide
│   ├── 01_mobile_sidebar_and_chat_390px.png
│   ├── 02_desktop_fallback_and_sources_1440px.png
│   ├── 03_desktop_home_welcome_1440px.png
│   └── 04_desktop_grounded_answer_and_sources_1440px.png
├── .streamlit/config.toml       # Streamlit theme and server configuration
├── assets/styles.css            # Scoped responsive SaaS CSS (mobile-first breakpoints)
├── app.py                       # DataMind AI Streamlit web application
├── requirements.txt             # Python dependencies
├── .env.example                 # Template for environment variables
├── .gitignore                   # Excludes .env, venv, caches, and binary index files
├── README.md                    # Project documentation
├── test_report.md               # Evaluation report with >=10 test cases
└── INTERVIEW_PREPARATION.md     # Bilingual (English + Marathi) interview study guide
```

---

## 9. Installation Instructions

1. Clone or open the project folder:
   ```powershell
   cd rag-dataset-chatbot
   ```
2. Ensure **Python 3.11+** is installed:
   ```powershell
   python --version
   ```

---

## 10. Virtual Environment Setup (Windows PowerShell)

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

*(If PowerShell blocks script activation, run `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser` once.)*

---

## 11. API Key Configuration

1. Copy `.env.example` to `.env`:
   ```powershell
   Copy-Item .env.example .env
   ```
2. Open `.env` and add your Groq API key from [https://console.groq.com/keys](https://console.groq.com/keys):
   ```env
   GROQ_API_KEY=gsk_your_actual_api_key_here
   GROQ_MODEL=openai/gpt-oss-120b
   SIMILARITY_THRESHOLD=0.35
   TOP_K=3
   ```
3. Never commit `.env` to GitHub (it is already listed in `.gitignore`).

---

## 12. How to Run the Application

```powershell
.\venv\Scripts\Activate.ps1
streamlit run app.py
```

The Streamlit UI will open in your browser at `http://localhost:8501`.

### Deploying to Streamlit Community Cloud

The repository is pre-configured for **Streamlit Community Cloud** ([share.streamlit.io](https://share.streamlit.io)):
1. Push your repository to GitHub (ensure `.env` is **not** committed; it is already in `.gitignore`).
2. In Streamlit Community Cloud, click **New app** and select:
   - **Repository:** `<your-username>/rag-dataset-chatbot`
   - **Branch:** `main`
   - **Main file path:** `app.py`
   - **Advanced settings → Python version:** `3.11`
3. Open **App settings → Secrets** and add:
   ```toml
   GROQ_API_KEY = "gsk_your_actual_api_key_here"
   GROQ_MODEL = "openai/gpt-oss-120b"
   ```
   `app.py` automatically merges `st.secrets` when `.env` is absent and handles ephemeral/read-only filesystems gracefully if `vector_store/` cannot be written.

### UI Screenshots

Genuine screenshots captured from the live running app:
- `screenshots/04_desktop_grounded_answer_and_sources_1440px.png` — Live grounded Groq answer (`openai/gpt-oss-120b`) with green `System Online • Grounded RAG` status and expanded `View Sources` citations.
- `screenshots/03_desktop_home_welcome_1440px.png` — Desktop dashboard (`1440x900`) showing dark navy `DataMind AI` sidebar, 4 KPI cards, and welcome state.
- `screenshots/02_desktop_fallback_and_sources_1440px.png` — Desktop chat (`1440x900`) showing exact fallback response and expanded `View Sources` diagnostics.
- `screenshots/01_mobile_sidebar_and_chat_390px.png` — Mobile (`390x844`) showing accessible dark navy sidebar drawer and responsive chat layout.

---

## 13. Sample Questions

**Supported / Direct Questions (from `data/college_faq.csv`):**
1. `What is the admission process for undergraduate engineering programs?`
2. `What is the annual tuition fee for the B.Tech program?`
3. `What is the minimum attendance requirement to appear in semester exams?`

**Paraphrased Questions:**
1. `How much yearly fees do B.Tech students need to pay?`
2. `What percentage of classes must I attend before finals?`

**Out-of-Dataset / Unsupported Questions:**
1. `Who won the FIFA World Cup in 2022?`
2. `Does the college offer an online MBA in Marine Biology?`

---

## 14. Expected Chatbot Responses

- **Supported question**: Concise factual answer strictly matching the retrieved FAQ record(s), accompanied by a `Retrieved Sources` panel showing `Source ID`, original question, original answer, and cosine similarity score.
- **Unsupported / out-of-dataset question**:
  ```text
  I could not find this information in the provided dataset.
  ```
  with no fabricated citations.

---

## 15. Testing and Evaluation

Run automated unit and integration tests using `pytest`:

```powershell
.\venv\Scripts\Activate.ps1
pytest -v
```

See [test_report.md](test_report.md) for the full evaluation matrix, similarity threshold calibration analysis, and observed test results.

---

## 16. Limitations

- **Dense Semantic Threshold Sensitivity**: Embedding similarity scores from `all-MiniLM-L6-v2` depend on phrasing length and domain vocabulary; overly high thresholds can reject valid short queries, while overly low thresholds may pass weakly related records to the LLM (mitigated by strict LLM prompting and post-generation checks).
- **Single-Turn Retrieval Context**: Each user query is embedded independently without conversational coreference rewriting (e.g., follow-up pronouns like `"What about girls?"` without mentioning `"hostel"`).
- **Exact Flat Index Scaling**: `IndexFlatIP` performs exact search, which is ideal and instantaneous for datasets up to tens of thousands of records, but very large datasets (millions of rows) would benefit from approximate indexes like `IndexIVFFlat` or `IndexHNSW`.
- **Tabular Aggregation Queries**: Standard RAG retrieves top-k individual records rather than executing SQL/Pandas aggregations (e.g., `"How many FAQs are in the Admissions category?"`).

---

## 17. Future Improvements

- **Hybrid Search (BM25 + Dense Embeddings)**: Combine keyword matching with FAISS semantic search using Reciprocal Rank Fusion (RRF) for exact ID/code lookups.
- **Cross-Encoder Re-Ranking**: Add a cross-encoder re-ranker on top-10 FAISS candidates to sharpen precision before passing top-3 context to the LLM.
- **Query Rewriting for Multi-Turn Chat**: Rewrite follow-up questions using recent conversation history prior to retrieval.
- **Pandas Query Agent for Aggregations**: Route count/average/filter questions to a safe structured Pandas tool while keeping descriptive QA on FAISS RAG.
