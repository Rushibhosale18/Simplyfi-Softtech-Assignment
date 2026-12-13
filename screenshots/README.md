# Screenshots Guide

Store genuine screenshots captured from the running Streamlit application (`streamlit run app.py`) in this folder.

## Required Screenshots Checklist

1. `01_home_page.png` — **Chatbot Home Page**:
   - Shows the title (`RAG-Based Dataset Chatbot`), welcome banner, 3 dataset-derived sample question buttons, and the sidebar displaying active dataset metadata (`college_faq.csv`, record counts, `all-MiniLM-L6-v2`, `FAISS IndexFlatIP`).
2. `02_supported_question.png` — **Supported Question & Grounded Answer**:
   - Ask: `What is the annual tuition fee for the B.Tech program?`
   - Captures the user message, grounded assistant answer (`INR 1,25,000...`), and no hallucinated claims.
3. `03_paraphrased_question.png` — **Paraphrased Question**:
   - Ask: `How much percentage of classes must I attend before finals?`
   - Demonstrates semantic retrieval finding `FAQ-010` (`75% attendance`) despite different wording.
4. `04_unsupported_question_fallback.png` — **Unsupported Question & Exact Fallback**:
   - Ask: `Who won the FIFA World Cup in 2022?`
   - Shows the exact mandatory fallback response: `I could not find this information in the provided dataset.`
5. `05_retrieved_sources.png` — **Retrieved Source Records**:
   - Expand the `Retrieved Sources` panel beneath a grounded answer showing `Source ID`, `Original Question`, `Original Answer`, and `Similarity Score`.
6. `06_dataset_upload.png` — **Dataset Upload Functionality**:
   - Upload a custom `.csv` or `.json` file in the sidebar, showing updated `Active Dataset Info`, cleared previous chat history, and a question answered from the newly uploaded dataset.
