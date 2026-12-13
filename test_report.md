# Test & Evaluation Report — RAG-Based Dataset Chatbot

**Dataset Under Test:** `data/college_faq.csv` (35 records, 4 columns: `id`, `category`, `question`, `answer`)  
**Embedding Model:** `sentence-transformers/all-MiniLM-L6-v2` (384-d, L2-normalized)  
**Vector Store:** `faiss.IndexFlatIP` (exact inner product = cosine similarity)  
**Groq LLM Model:** `openai/gpt-oss-120b` (`temperature=0.0`)  
**Configured Parameters:** `TOP_K=3`, `SIMILARITY_THRESHOLD=0.35`  
**Execution Status:** **Live End-to-End Tested** (Real embeddings + real FAISS + live Groq API).

---

## 1. Automated Pytest Summary

Command executed in Python `3.11.18` virtual environment (`venv\Scripts\python.exe -m pytest -v`):

| Test File | Tests | Passed | Failed | Scope |
|---|---:|---:|---:|---|
| `tests/test_data_loader.py` | 6 | 6 | 0 | CSV/JSON loading, wrapped JSON, invalid file errors, missing/duplicate cleaning, chunking with `source_id`, non-FAQ schema |
| `tests/test_retriever.py` | 4 | 4 | 0 | Unit norm check, FAISS save/load roundtrip, direct & paraphrased retrieval, threshold rejection, `top_k` limit |
| `tests/test_grounding.py` | 4 | 4 | 0 | Out-of-dataset fallback skipping LLM, grounded answer + source IDs, hallucination validation, lazy missing-API-key behavior |
| **Total** | **14** | **14** | **0** | **14 passed** |

### Key Bugs Discovered & Fixed During Development
1. **CSV Quoting (`data/college_faq.csv`):** Initial `pytest` failed with `pandas.errors.ParserError` due to unquoted commas inside answer text. Re-serialized with Python's `csv.writer`.
2. **Groq Model Catalog Update (`src/llm.py`, `src/config.py`, `.env.example`):** Live Groq API returned `404 model_not_found` for `llama-3.3-70b-versatile`. Inspected Groq's live `/openai/v1/models` catalog and updated default & supported models to `openai/gpt-oss-120b`, `openai/gpt-oss-20b`, `qwen/qwen3.8-27b`, and `openai/gpt-oss-safeguard-20b`.
3. **1-Click Restore Default (`app.py`):** Added `uploader_nonce` so `Restore Default FAQ Dataset` clears any attached upload widget state immediately.
4. **UI Responsiveness & Contrast (`assets/styles.css`):** Fixed top-header blur overlap, replaced `[data-testid="stMain"]` with `.stMain`, and enabled clean wrapping inside `.stMarkdownEllipsis` suggested-question buttons across `320px–1440px` viewports.

---

## 2. Live End-to-End Evaluation Test Matrix (12 Test Cases)

| Test Case | User Question | Expected Answer | Actual Answer (Live Groq `openai/gpt-oss-120b`) | Status |
|---|---|---|---|---|
| **TC-01: Direct Factual (Admissions)** | What is the admission process for undergraduate engineering programs? | Grounded answer from `FAQ-001` (NEET-Engg / State CET, online counseling, document verification). | *"Students must qualify through the National Engineering Entrance Test (NEET-Engg) or the State Common Entrance Test (CET) with a valid rank. Shortlisted candidates then participate in centralized online counseling and complete document verification at the admissions office."* (Top-1 `FAQ-001`, `sim=0.7282`, Sources: `FAQ-001, FAQ-034, FAQ-005`) | **PASS** |
| **TC-02: Direct Factual (Tuition Fee)** | What is the annual tuition fee for the B.Tech program? | Grounded answer from `FAQ-006` (INR 1,25,000/year, two installments of INR 62,500, INR 10,000 deposit). | *"The annual tuition fee for the B.Tech program is **INR 1,25,000**. It is paid in two equal semester installments of **INR 62,500 each**, and a one-time refundable caution deposit of **INR 10,000** is collected at the time of admission."* (Top-1 `FAQ-006`, `sim=0.8005`, Sources: `FAQ-006, FAQ-012, FAQ-007`) | **PASS** |
| **TC-03: Direct Factual (Attendance)** | What is the minimum attendance requirement to appear in semester exams? | Grounded answer from `FAQ-010` (75% minimum attendance; up to 10% medical condonation). | *"Students must maintain a minimum of 75 % attendance in each theory and laboratory course to be eligible to appear for the end-semester examinations. The Dean may grant medical condonation of up to 10 % (allowing attendance down to 65 %) if valid medical certificates are submitted."* (Top-1 `FAQ-010`, `sim=0.8396`, Sources: `FAQ-010, FAQ-015, FAQ-027`) | **PASS** |
| **TC-04: Paraphrased Query (Fees)** | How much yearly fees do B.Tech students need to pay? | Retrieve `FAQ-006` despite paraphrasing and return grounded fee details. | *"The annual tuition fee for the B.Tech program is **INR 1,25,000** per year. It is paid in two equal semester installments of **INR 62,500** each. In addition, a **one-time refundable caution deposit of INR 10,000** is collected at the time of admission (this deposit is not a recurring yearly fee)."* (Top-1 `FAQ-006`, `sim=0.7488`, Sources: `FAQ-006, FAQ-012, FAQ-028`) | **PASS** |
| **TC-05: Paraphrased Query (Attendance)** | What percentage of classes must I attend before finals? | Retrieve `FAQ-010` despite paraphrasing ("classes"/"finals"). | *"According to the provided information, you must maintain at least **75 % attendance** in each theory and laboratory course to be eligible to sit for the end-semester (final) examinations. If you have a valid medical certificate, the Dean may grant a medical condonation of up to **10 %**, allowing attendance as low as **65 %**."* (Top-1 `FAQ-010`, `sim=0.6004`, Sources: `FAQ-010, FAQ-015, FAQ-014`) | **PASS** |
| **TC-06: Similar Meaning (Library)** | Can I borrow textbooks from the library and for how many days? | Retrieve `FAQ-023` (4 books / 14 days UG; 6 books / 21 days PG; INR 5/day fine). | *"Yes. You can borrow books (including textbooks) from the library. **Undergraduate students:** up to 4 books for 14 days. **Postgraduate students:** up to 6 books for 21 days. (An overdue fine of INR 5 per book per day applies after the due date.)"* (Top-1 `FAQ-023`, `sim=0.7182`, Sources: `FAQ-023, FAQ-022, FAQ-009`) | **PASS** |
| **TC-07: Similar Meaning (Placements)** | Tell me about last year's job placement percentage and highest salary package. | Retrieve `FAQ-029` (2025 batch: 88% placed, highest 28.5 LPA). | *"For the most recent graduating batch (2025), 88 % of eligible students were placed, and the highest salary package offered was INR 28.5 LPA."* (Top-1 `FAQ-029`, `sim=0.4622`, Sources: `FAQ-029`) | **PASS** |
| **TC-08: Missing Program Detail (MBA Tuition)** | What is the annual tuition fee for the MBA program? | Must refuse unsupported MBA fee claim with fallback response. | `I could not find this information in the provided dataset.` (Top-1 `FAQ-006` `sim=0.5421` passed Layer A; Layer B strict prompt refused MBA claim; `Fallback=True`, `Sources=[]`) | **PASS** |
| **TC-09: Missing Detail (Airfare)** | Does the college provide free international airfare for internships? | `I could not find this information in the provided dataset.` | `I could not find this information in the provided dataset.` (Top-1 `FAQ-009` `sim=0.4209` passed Layer A; Layer B strict prompt refused; `Fallback=True`, `Sources=[]`) | **PASS** |
| **TC-10: Missing Detail (Hostel Swimming Pool)** | What is the hostel swimming pool timing on Sundays? | `I could not find this information in the provided dataset.` | `I could not find this information in the provided dataset.` (Top-1 `FAQ-020` `sim=0.5250` passed Layer A; Layer B strict prompt refused; `Fallback=True`, `Sources=[]`) | **PASS** |
| **TC-11: Completely Unrelated (Sports)** | Who won the FIFA World Cup in 2022? | `I could not find this information in the provided dataset.` | `I could not find this information in the provided dataset.` (Top-1 `FAQ-001` `sim=0.1248 < 0.35`; Layer A rejected before LLM; `Fallback=True`, `Sources=[]`) | **PASS** |
| **TC-12: Completely Unrelated (Cooking)** | How do I bake a chocolate cake at home? | `I could not find this information in the provided dataset.` | `I could not find this information in the provided dataset.` (Top-1 `FAQ-030` `sim=0.0981 < 0.35`; Layer A rejected before LLM; `Fallback=True`, `Sources=[]`) | **PASS** |

---

## 3. Similarity Threshold Calibration & Observed Limitations

Observed cosine similarity ranges on `college_faq.csv` using `all-MiniLM-L6-v2`:

| Query Category | Observed Top-1 Similarity Range | Behavior at `SIMILARITY_THRESHOLD = 0.35` |
|---|---:|---|
| Direct factual questions (TC-01 to TC-03) | `0.7282` – `0.8396` | 100% Top-1 exact `source_id` hit + grounded LLM answer |
| Paraphrased & similar-meaning questions (TC-04 to TC-07) | `0.4622` – `0.7488` | 100% Top-1 exact `source_id` hit + grounded LLM answer |
| In-domain but unrecorded entity/detail (TC-08 to TC-10) | `0.4209` – `0.5421` | Passes Layer A due to shared domain nouns; Layer B strict prompt enforced `I could not find this information in the provided dataset.` on all 3 |
| Completely out-of-domain queries (TC-11, TC-12) | `0.0981` – `0.1248` | Rejected at Layer A; exact fallback returned with 0 LLM calls |

### Calibration Conclusion
- Raising `SIMILARITY_THRESHOLD` above `0.55` would block TC-08/TC-09/TC-10 at retrieval time, **but it would also reject valid paraphrased queries like TC-07 (`0.4622`)**.
- Setting `SIMILARITY_THRESHOLD = 0.35` cleanly blocks completely unrelated queries (`<= 0.13`) while preserving 100% recall on paraphrased in-domain queries (`>= 0.46`), and **Layer B** (`SYSTEM_INSTRUCTIONS`) + **Layer C** (`validate_grounded_answer()`) successfully blocked hallucinations on all tested in-domain missing-detail queries (`TC-08` to `TC-10`).
