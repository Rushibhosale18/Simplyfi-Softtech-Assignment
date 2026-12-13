# Interview Preparation Guide — RAG-Based Dataset Chatbot

This guide prepares you to explain, demonstrate, and defend the **RAG-Based Dataset Chatbot** project in technical interviews. Every explanation, code reference, and example maps directly to the actual implemented codebase.

---

## Part 1: Core Project Q&A (English + Marathi + Code References)

### 1. What is RAG?
- **Simple English:** RAG (Retrieval-Augmented Generation) is an AI architecture that retrieves relevant facts from an external knowledge source (such as our CSV/JSON dataset) before asking an LLM to generate an answer. Instead of relying on what the LLM memorized during training, the LLM answers strictly from the retrieved context.
- **मराठी स्पष्टीकरण (Marathi):** RAG म्हणजे Retrieval-Augmented Generation. या पद्धतीमध्ये LLM ला थेट प्रश्न विचारण्याऐवजी आधी आपल्या डेटासेटमधून (CSV किंवा JSON मधून) संबंधित माहिती शोधून (Retrieve करून) ती LLM ला दिली जाते. त्यामुळे LLM स्वतःच्या अंदाजाने उत्तर न देता फक्त दिलेल्या डेटासेटमधील माहितीवरूनच अचूक उत्तर तयार करतो.
- **Code Reference:** `src/chatbot.py` (`RAGChatbot.ask`), `src/retriever.py` (`SemanticRetriever.retrieve`), `src/llm.py` (`GroqLLMClient.generate_answer`).
- **Practical Example:** When a user asks *"What is the annual tuition fee for the B.Tech program?"*, `SemanticRetriever` finds record `FAQ-006` from `data/college_faq.csv`, passes its text to `GroqLLMClient`, and the LLM produces a grounded answer stating `INR 1,25,000`.

---

### 2. Why did we build this project?
- **Simple English:** Businesses and colleges often store policies, FAQs, and catalogs in CSV or JSON files. Users want natural-language answers without reading dozens of rows, and organizations cannot risk an AI making up fake fees, dates, or policies. We built this project to provide accurate, source-backed answers strictly from any uploaded CSV or JSON dataset.
- **मराठी स्पष्टीकरण (Marathi):** कॉलेज किंवा कंपन्यांची माहिती सहसा CSV किंवा JSON फाइल्समध्ये असते. वापरकर्त्यांना ती माहिती सोप्या संवादातून हवी असते, पण सामान्य चॅटबॉट चुकीची माहिती (hallucination) देऊ शकतो. म्हणूनच अपलोड केलेल्या डेटासेटमधूनच अचूक आणि पुराव्यासह (source ID सह) उत्तर देणारा चॅटबॉट तयार करण्यासाठी आपण हा प्रोजेक्ट बनवला.
- **Code Reference:** `app.py` (`_load_uploaded_dataset`, `_render_sources`), `src/data_loader.py` (`load_dataset`), `src/preprocessing.py` (`preprocess_dataset`).
- **Practical Example:** By uploading either `data/college_faq.csv` or a custom product/course CSV or JSON file in `app.py`, the user immediately gets a grounded assistant over that exact dataset.

---

### 3. What problem does RAG solve?
- **Simple English:** RAG solves three major LLM limitations: (1) **Hallucinations** (inventing plausible-sounding false facts), (2) **Lack of private/domain data** (an LLM does not know our specific college fees or rules), and (3) **Zero traceability** (without retrieval, you cannot verify which record an answer came from).
- **मराठी स्पष्टीकरण (Marathi):** RAG मोठ्या भाषेच्या मॉडेल्सच्या (LLM) तीन मुख्य समस्या सोडवतो: १) चुकीची माहिती बनवून सांगणे (Hallucination), २) खाजगी किंवा कॉलेजच्या विशिष्ट डेटाची माहिती नसणे, आणि ३) उत्तर नेमके कोणत्या रेकॉर्डवरून आले याचा पुरावा (Traceability) नसणे.
- **Code Reference:** `src/chatbot.py` (`RAGChatbot.ask`, `validate_grounded_answer`), `src/retriever.py` (`RetrievedSource`).
- **Practical Example:** A general LLM does not know our college's `INR 55,000` triple-sharing hostel fee (`FAQ-019`) or `75%` attendance rule (`FAQ-010`). RAG injects those exact records and displays `Source ID: FAQ-019` / `FAQ-010` below the answer.

---

### 4. What is the difference between a normal chatbot and a RAG chatbot?
- **Simple English:** A normal LLM chatbot sends the user's question directly to the LLM and answers from pre-trained weights. A RAG chatbot first converts the question into an embedding, searches a vector index for matching dataset records, validates similarity against a threshold, and instructs the LLM to answer *only* from those records—or refuse with `"I could not find this information in the provided dataset."`
- **मराठी स्पष्टीकरण (Marathi):** सामान्य चॅटबॉट थेट LLM च्या ट्रेनिंगमधील माहितीवरून उत्तर देतो, त्यामुळे डेटासेटबाहेरील चुकीची माहिती येऊ शकते. याउलट RAG चॅटबॉट आधी युजरच्या प्रश्नाचे वेक्टर एम्बेडिंग बनवून FAISS मधून संबंधित रेकॉर्ड्स शोधतो, similarity threshold तपासतो आणि फक्त त्या रेकॉर्ड्सवरूनच उत्तर देतो किंवा उत्तर नसल्यास स्पष्ट नकार देतो.
- **Code Reference:** `src/llm.py` (`SYSTEM_INSTRUCTIONS`), `src/chatbot.py` (`RAGChatbot.ask`).
- **Practical Example:** If asked *"Who won the FIFA World Cup in 2022?"*, a normal chatbot answers *"Argentina"*, whereas our `RAGChatbot` sees low similarity (`< SIMILARITY_THRESHOLD`), skips the LLM, and returns `"I could not find this information in the provided dataset."`.

---

### 5. What are embeddings?
- **Simple English:** Embeddings are dense numerical vector representations of text (arrays of floating-point numbers) that capture semantic meaning. Sentences with similar meanings produce vectors that point in similar directions in vector space, even if they use different words.
- **मराठी स्पष्टीकरण (Marathi):** एम्बेडिंग्ज (Embeddings) म्हणजे मजकुराचे (text चे) अंकांच्या यादीत (numerical vectors मध्ये) केलेले रूपांतर. या वेक्टरमध्ये वाक्याचा अर्थ साठवलेला असतो. वेगवेगळे शब्द वापरले तरी अर्थ सारखा असल्यास दोन वाक्यांचे वेक्टर्स एकमेकांच्या जवळ असतात.
- **Code Reference:** `src/embeddings.py` (`EmbeddingService.embed_documents`, `EmbeddingService.embed_query`, `_l2_normalize`).
- **Practical Example:** `all-MiniLM-L6-v2` converts each FAQ document in `data/college_faq.csv` into a 384-dimensional normalized `float32` vector.

---

### 6. Why Sentence Transformers?
- **Simple English:** Sentence Transformers (`all-MiniLM-L6-v2`) is a lightweight, fast, open-source embedding model specifically fine-tuned on sentence pairs for semantic similarity. It runs efficiently on CPU, needs no external embedding API key, produces compact 384-dimensional vectors, and handles paraphrased questions well.
- **मराठी स्पष्टीकरण (Marathi):** आपण Sentence Transformers (`all-MiniLM-L6-v2`) वापरले कारण ते वजनाने हलके, वेगवान आणि ओपन-सोर्स मॉडेल आहे. ते साध्या CPU वरही सहज चालते, त्यासाठी वेगळ्या API key ची गरज नाही, आणि ३८४ अंकांचे अचूक semantic vectors तयार करते.
- **Code Reference:** `src/embeddings.py` (`get_embedding_model`, `_MODEL_CACHE`, `EmbeddingService`).
- **Practical Example:** `get_embedding_model("all-MiniLM-L6-v2")` loads the model once and caches it in `_MODEL_CACHE` (and `@st.cache_resource` in `app.py`) so queries do not reload the model repeatedly.

---

### 7. What is FAISS?
- **Simple English:** FAISS (Facebook AI Similarity Search) is an open-source C++/Python library developed by Meta AI for fast similarity search and clustering of dense vectors. In our project, we use `faiss.IndexFlatIP` to perform exact inner-product search over L2-normalized vectors.
- **मराठी स्पष्टीकरण (Marathi):** FAISS (Facebook AI Similarity Search) ही Meta ने बनवलेली वेगवान वेक्टर सर्च लायब्ररी आहे. आपल्या प्रोजेक्टमध्ये आपण `faiss.IndexFlatIP` वापरून normalized वेक्टर्सवर Inner Product द्वारे सर्वात जवळचे रेकॉर्ड्स वेगाने शोधतो.
- **Code Reference:** `src/vector_store.py` (`FAISSVectorStore.build`, `FAISSVectorStore.search`, `FAISSVectorStore.save`, `FAISSVectorStore.load`).
- **Practical Example:** After embedding all 35 rows of `college_faq.csv`, `FAISSVectorStore.build()` adds all 35 vectors into `faiss.IndexFlatIP(384)` and persists `dataset.index` + `metadata.json` in `vector_store/`.

---

### 8. Why did we select FAISS?
- **Simple English:** We chose FAISS (`IndexFlatIP`) because it requires zero external database server, runs locally in memory with sub-millisecond search latency on dataset sizes typical for CSV/JSON uploads, gives exact cosine similarity when vectors are normalized, and supports clean disk persistence (`faiss.write_index` / `faiss.read_index`).
- **मराठी स्पष्टीकरण (Marathi):** FAISS निवडण्याचे कारण म्हणजे त्यासाठी वेगळा डेटाबेस सर्व्हर लागत नाही, ते पूर्णपणे लोकल मेमरीमध्ये मिलीसेकंदात सर्च करते, normalized वेक्टर्सवर अचूक cosine similarity देते, आणि डिस्कवर सहज सेव्ह/लोड करता येते.
- **Code Reference:** `src/vector_store.py` (`FAISSVectorStore`).
- **Practical Example:** When the default `college_faq.csv` is loaded on app restart, `FAISSVectorStore.load()` checks the SHA-256 dataset signature and reloads the index immediately instead of recomputing embeddings.

---

### 9. What is semantic search?
- **Simple English:** Semantic search retrieves records based on **meaning and intent** rather than exact keyword overlap. Even when the user uses synonyms or paraphrased phrasing not present in the CSV row, semantic search locates the right record because their embedding vectors are close.
- **मराठी स्पष्टीकरण (Marathi):** Semantic search म्हणजे केवळ सारखे शब्द न शोधता वाक्याचा **अर्थ आणि उद्देश** समजून माहिती शोधणे. वापरकर्त्याने वेगळे शब्द किंवा समानार्थी वाक्य वापरले तरीही अर्थ जुळत असल्यास योग्य रेकॉर्ड सापडतो.
- **Code Reference:** `src/retriever.py` (`SemanticRetriever.retrieve`), `src/embeddings.py` (`embed_query`).
- **Practical Example:** Asking *"How much money do I have to pay yearly for engineering classes?"* does not contain `"tuition"` or `"B.Tech"`, yet semantic search retrieves `FAQ-006` (*"What is the annual tuition fee for the B.Tech program?"*).

---

### 10. What is top-k retrieval?
- **Simple English:** Top-k retrieval means selecting the `k` highest-scoring documents from the vector index for a given query (default `TOP_K = 3`). Sending only the top-k relevant records keeps the LLM prompt focused, fast, within token limits, and less prone to distraction.
- **मराठी स्पष्टीकरण (Marathi):** Top-k retrieval म्हणजे संपूर्ण डेटासेटपैकी प्रश्नाशी सर्वात जास्त जुळणारे पहिले `k` रेकॉर्ड्स (आपल्याकडे default `TOP_K = 3`) निवडणे. यामुळे LLM ला फक्त मोजका व संबंधित संदर्भ मिळतो, खर्च कमी होतो आणि उत्तर अचूक राहते.
- **Code Reference:** `src/config.py` (`AppConfig.top_k`), `src/vector_store.py` (`FAISSVectorStore.search`), `src/retriever.py` (`SemanticRetriever.retrieve`).
- **Practical Example:** In `app.py`, the sidebar slider lets the user adjust `Top-K Retrieved Records` between 1 and 8, defaulting to `3`.

---

### 11. What is a similarity score?
- **Simple English:** A similarity score quantifies how close the user's question vector is to a dataset document vector. Because both query and document vectors are L2-normalized (`||v|| = 1`), FAISS `IndexFlatIP` computes the dot product, which equals **cosine similarity** (ranging up to `1.0` for identical meaning).
- **मराठी स्पष्टीकरण (Marathi):** Similarity score म्हणजे युजरचा प्रश्न आणि डेटासेटमधील रेकॉर्ड यांच्यात अर्थाने किती साम्य आहे हे दाखवणारा अंक. दोन्ही वेक्टर्स L2-normalized असल्याने FAISS चा inner product हा अचूक **Cosine Similarity** स्कोअर देतो (१.० म्हणजे पूर्णपणे जुळणारा अर्थ).
- **Code Reference:** `src/embeddings.py` (`_l2_normalize`), `src/vector_store.py` (`FAISSVectorStore.search`), `app.py` (`_render_sources`).
- **Practical Example:** A direct match like *"What is the annual tuition fee for the B.Tech program?"* scores high (e.g., `> 0.70`), whereas an unrelated query like *"Who won the FIFA World Cup in 2022?"* scores very low.

---

### 12. What is a similarity threshold?
- **Simple English:** A similarity threshold (`SIMILARITY_THRESHOLD`, configured in `.env` and adjustable in the UI) is the minimum similarity score required for a retrieved document to be accepted as valid context. Any match below this cutoff is rejected so unrelated questions do not reach the LLM.
- **मराठी स्पष्टीकरण (Marathi):** Similarity threshold ही एक किमान मर्यादा (cutoff score) आहे. जर शोधलेल्या रेकॉर्डचा similarity score या मर्यादेपेक्षा कमी असेल, तर तो रेकॉर्ड अयोग्य मानून नाकारला जातो आणि प्रश्नाचे उत्तर डेटासेटमध्ये नाही असे सांगितले जाते.
- **Code Reference:** `src/config.py` (`similarity_threshold`), `src/retriever.py` (`matches = [c for c in candidates if c.score >= threshold]`), `src/chatbot.py` (`if not retrieval.has_relevant_context`).
- **Practical Example:** If `SIMILARITY_THRESHOLD = 0.35` and an off-topic query's best match scores `0.12`, `has_relevant_context` is `False`, and `RAGChatbot.ask()` immediately returns `FALLBACK_RESPONSE`.

---

### 13. What is hallucination?
- **Simple English:** Hallucination occurs when an LLM generates confident, fluent text that is fabricated, guessed from general pre-training knowledge, or unsupported by the provided dataset records.
- **मराठी स्पष्टीकरण (Marathi):** Hallucination म्हणजे LLM ने संदर्भामध्ये नसलेली माहिती स्वतःच्या कल्पनेतून किंवा सामान्य ज्ञानामधून आत्मविश्वासाने आणि खरी वाटेल अशा भाषेत तयार करून सांगणे.
- **Code Reference:** `src/chatbot.py` (`validate_grounded_answer`), `src/llm.py` (`SYSTEM_INSTRUCTIONS`).
- **Practical Example:** If asked *"Does the college offer an MBA in Marine Biology?"* and the LLM answered *"Yes, usually colleges offer..."* without a matching record, that would be a hallucination.

---

### 14. How do we prevent hallucinations?
- **Simple English:** We implemented a **4-layer defense** rather than relying on prompts alone:
  1. **Layer A — Retrieval Threshold Gate:** If no record meets `SIMILARITY_THRESHOLD`, we return `"I could not find this information in the provided dataset."` without calling the LLM.
  2. **Layer B — Strict System Prompt & Zero Temperature:** `temperature=0.0` with explicit rules treating context as untrusted data and forbidding external facts.
  3. **Layer C — Post-Generation Validation (`validate_grounded_answer`):** Rejects empty answers, external-knowledge disclaimers (e.g., `"from my general knowledge"`), and answers with zero content-token overlap with retrieved records.
  4. **Layer D — Source Tracking:** Only grounded answers receive verified `RetrievedSource` citations (`source_id` + score).
- **मराठी स्पष्टीकरण (Marathi):** केवळ प्रॉम्प्टवर अवलंबून न राहता आपण **४ स्तरीय सुरक्षा** तयार केली आहे: १) Threshold पेक्षा कमी स्कोअर असल्यास LLM ला कॉल न करताच fallback देणे, २) `temperature=0.0` आणि कठोर system prompt वापरणे, ३) `validate_grounded_answer()` द्वारे उत्तर आणि संदर्भ यातील शब्दसाम्य तपासणे व बाह्य ज्ञानाचे शब्द आढळल्यास उत्तर नाकारणे, आणि ४) प्रत्येक उत्तरासोबत खरा `Source ID` दाखवणे.
- **Code Reference:** `src/chatbot.py` (`RAGChatbot.ask`, `validate_grounded_answer`), `src/llm.py` (`SYSTEM_INSTRUCTIONS`, `temperature=0.0`).
- **Practical Example:** Verified in `tests/test_grounding.py`, where mocked ungrounded LLM outputs (like *"Bananas grow on tropical palm trees."*) are intercepted by `validate_grounded_answer()` and replaced with `FALLBACK_RESPONSE`.

---

### 15. What is Groq?
- **Simple English:** Groq is an AI inference platform powered by custom Language Processing Units (LPUs) that provides an OpenAI-compatible API for running open-weight LLMs (such as Llama and GPT-OSS models) with very low latency.
- **मराठी स्पष्टीकरण (Marathi):** Groq हे एक अतिशय वेगवान AI inference प्लॅटफॉर्म आहे जे विशेष LPU (Language Processing Unit) हार्डवेअरवर Llama आणि GPT-OSS सारखी ओपन-वेट मॉडेल्स API द्वारे चालवते.
- **Code Reference:** `src/llm.py` (`GroqLLMClient`, `SUPPORTED_GROQ_MODELS`), `.env.example` (`GROQ_API_KEY`, `GROQ_MODEL`).
- **Practical Example:** `GroqLLMClient` initializes `Groq(api_key=..., timeout=...)` and reads the model name dynamically from `GROQ_MODEL` in `.env` or the Streamlit sidebar selector.

---

### 16. Why did we use an LLM?
- **Simple English:** Vector retrieval finds raw matching rows, which may span multiple records or contain verbose formatting. The LLM reads the retrieved records and synthesizes a clear, polite, concise natural-language answer tailored to the user's exact question—while staying strictly inside the retrieved facts.
- **मराठी स्पष्टीकरण (Marathi):** FAISS फक्त डेटासेटमधील कच्च्या ओळी शोधून देतो. त्या माहितीचे वाचन करून युजरच्या प्रश्नानुसार सोप्या, स्पष्ट आणि नैसर्गिक भाषेत (पण दिलेल्या तथ्यांच्या बाहेर न जाता) उत्तर तयार करण्यासाठी आपण LLM वापरतो.
- **Code Reference:** `src/llm.py` (`format_retrieved_context`, `GroqLLMClient.generate_answer`).
- **Practical Example:** When multiple FAQ rows (e.g., `FAQ-006` tuition fee and `FAQ-009` installments) are retrieved, the LLM combines the relevant facts into one coherent answer.

---

### 17. Why Streamlit?
- **Simple English:** Streamlit lets us build a responsive, interactive Python web UI (file upload, sidebar metrics, chat bubbles, source expanders, threshold sliders) directly in Python (`app.py`) without maintaining a separate frontend codebase. It also provides `@st.cache_resource` so the embedding model loads only once.
- **मराठी स्पष्टीकरण (Marathi):** Streamlit मुळे वेगळा JavaScript/React कोड न लिहिता थेट Python मध्येच आकर्षक चॅट UI, फाइल अपलोड, स्लाइडर्स आणि `@st.cache_resource` द्वारे मॉडेल कॅशिंग करता येते.
- **Code Reference:** `app.py` (`get_cached_chatbot`, `_render_sidebar`, `_render_sources`, `main`).
- **Practical Example:** Uploading a new `.csv` or `.json` file in the sidebar automatically triggers `_load_uploaded_dataset()`, re-indexes FAISS, clears previous chat messages, and updates the 3 sample questions.

---

### 18. Explain the complete project architecture.
- **Simple English:** The architecture follows a clean modular pipeline:
  1. `config.py` loads `.env` settings and logging.
  2. `data_loader.py` reads `.csv` or `.json` bytes/files into a Pandas DataFrame.
  3. `preprocessing.py` cleans nulls/duplicates, detects FAQ vs. general schemas, preserves `source_id`, and chunks long records into `Document` objects.
  4. `embeddings.py` loads `all-MiniLM-L6-v2` once and generates L2-normalized 384-d `float32` vectors.
  5. `vector_store.py` builds and persists `faiss.IndexFlatIP` + `metadata.json`.
  6. `retriever.py` embeds the query, retrieves top-k records, and filters by `similarity_threshold`.
  7. `llm.py` formats context and calls Groq with strict grounding rules.
  8. `chatbot.py` enforces multi-layer validation and source tracking.
  9. `app.py` renders the Streamlit interface.
- **मराठी स्पष्टीकरण (Marathi):** प्रोजेक्टची रचना पूर्णपणे मॉड्युलर आहे: `data_loader.py` फाइल वाचतो, `preprocessing.py` डेटा स्वच्छ करून `Document` बनवतो, `embeddings.py` वेक्टर्स तयार करतो, `vector_store.py` FAISS इंडेक्स सांभाळतो, `retriever.py` top-k आणि threshold तपासतो, `llm.py` Groq शी संवाद साधतो, `chatbot.py` संपूर्ण pipeline व hallucination रोखण्याचे काम करतो, आणि `app.py` Streamlit UI दाखवतो.
- **Code Reference:** `src/` modules and `app.py`.
- **Practical Example:** Each module has a single responsibility and can be tested independently (`tests/test_data_loader.py`, `tests/test_retriever.py`, `tests/test_grounding.py`).

---

### 19. Explain the complete data flow.
- **Simple English:**
  - **Indexing flow (once per dataset):** `CSV/JSON` -> `load_dataset()` -> `preprocess_dataset()` -> `EmbeddingService.embed_documents()` -> `FAISSVectorStore.build()` (+ `.save()` for default dataset).
  - **Query flow (per user message):** `Question` -> `EmbeddingService.embed_query()` -> `FAISSVectorStore.search(top_k)` -> `Threshold filter` -> `format_retrieved_context()` -> `GroqLLMClient.generate_answer()` -> `validate_grounded_answer()` -> `ChatResponse` rendered in `app.py`.
- **मराठी स्पष्टीकरण (Marathi):** डेटा फ्लोचे दोन भाग आहेत: १) **Indexing Flow** (डेटासेट लोड झाल्यावर एकदाच): फाइल -> स्वच्छता व चंकिंग -> वेक्टर एम्बेडिंग -> FAISS इंडेक्स. २) **Query Flow** (प्रत्येक प्रश्नावर): प्रश्न -> Query Embedding -> FAISS Top-K सर्च -> Threshold तपासणी -> Groq LLM -> Grounding तपासणी -> उत्तर आणि Source IDs.
- **Code Reference:** `src/chatbot.py` (`RAGChatbot.index_dataset`, `RAGChatbot.ask`).
- **Practical Example:** Notice that dataset embeddings are never regenerated on every question; only the short user query is embedded per turn.

---

### 20. What happens when a user asks an unsupported question?
- **Simple English:** Two safeguards handle it:
  1. If all top-k retrieved records score below `SIMILARITY_THRESHOLD`, `SemanticRetriever` returns `has_relevant_context = False`, so `RAGChatbot.ask()` skips the LLM call entirely and returns `"I could not find this information in the provided dataset."` with empty `sources`.
  2. Even if a record barely crosses the threshold (e.g., shares a keyword like `"hostel"` while asking an unrecorded detail like `"Is there a swimming pool in the hostel?"`), `GroqLLMClient` is instructed by Rule 5 to output the exact fallback, and `validate_grounded_answer()` enforces the exact fallback string if the model refuses or hallucinates.
- **मराठी स्पष्टीकरण (Marathi):** युजरने डेटासेटबाहेरील प्रश्न विचारल्यास दोन गोष्टी होतात: प्रथम, similarity score threshold पेक्षा कमी असल्यास LLM ला कॉल न करताच थेट `"I could not find this information in the provided dataset."` हे उत्तर दिले जाते. दुसरे म्हणजे, जरी एखादा शब्द जुळला पण अचूक माहिती नसेल, तरीही strict system prompt आणि `validate_grounded_answer()` मुळे चॅटबॉट खोटे न बोलता नेमके तेच fallback उत्तर देतो.
- **Code Reference:** `src/chatbot.py` (`RAGChatbot.ask`, `validate_grounded_answer`), `src/config.py` (`FALLBACK_RESPONSE`).
- **Practical Example:** Tested in both `tests/test_retriever.py` and `tests/test_grounding.py`.

---

### 21. What challenges did we face?
- **Simple English:**
  1. **Threshold calibration:** Setting the similarity threshold too high rejects valid short or paraphrased questions; setting it too low lets off-topic matches pass. We calibrated `SIMILARITY_THRESHOLD` using supported, paraphrased, partial, and unrelated queries.
  2. **Supporting arbitrary CSV/JSON schemas:** Datasets uploaded by users do not always have `question` and `answer` columns, and JSON files can be arrays, wrapped dicts, or NDJSON. We built schema auto-detection and multi-format JSON parsing.
  3. **Prompt injection inside dataset rows:** A malicious or weird dataset row could contain instruction-like text. We guarded against this via Rules 7 & 8 in `SYSTEM_INSTRUCTIONS`.
- **मराठी स्पष्टीकरण (Marathi):** १) योग्य `SIMILARITY_THRESHOLD` ठरवणे (जास्त ठेवल्यास बरोबर प्रश्न नाकारले जातात आणि कमी ठेवल्यास चुकीचे संदर्भ जातात), २) वेगवेगळ्या फॉरमॅटमधील CSV/JSON डेटासेट्स हाताळणे, आणि ३) डेटासेटमधील मजकुरातून होणारे prompt injection रोखणे—ही मुख्य आव्हाने आपण सोडवली.
- **Code Reference:** `src/data_loader.py` (`_extract_json_records`, `_parse_json_bytes`), `src/preprocessing.py` (`_find_matching_column`), `src/llm.py` (`SYSTEM_INSTRUCTIONS`).
- **Practical Example:** `load_dataset_from_bytes()` seamlessly handles standard JSON arrays, `{"faqs": [...]}` wrappers, and NDJSON files.

---

### 22. What improvements can be made in the future?
- **Simple English:**
  1. **Hybrid Retrieval (BM25 + FAISS):** Combine lexical BM25 scores with semantic FAISS scores to boost exact codes/IDs (e.g., `"CS101"` or `"FAQ-006"`).
  2. **Cross-Encoder Re-Ranking:** Re-rank top-10 FAISS hits with a cross-encoder before sending top-3 to Groq.
  3. **Conversational Query Rewriting:** Resolve pronouns in follow-up questions before embedding.
  4. **Structured Pandas/SQL Tooling:** Answer aggregation questions like *"How many FAQs are in Admissions?"* deterministically.
- **मराठी स्पष्टीकरण (Marathi):** भविष्यात आपण Hybrid Search (BM25 + FAISS), Cross-Encoder Re-Ranking, मागील संवादावरून प्रश्न सुधारणा (Query Rewriting), आणि मोजणी/गणनेच्या प्रश्नांसाठी Pandas Aggregation Tool जोडू शकतो.
- **Code Reference:** Extensible directly inside `src/retriever.py` and `src/chatbot.py`.
- **Practical Example:** Adding a BM25 index inside `SemanticRetriever.retrieve()` requires no changes to `app.py` or `llm.py`.

---

## Part 2: Pitch & Demonstration Scripts

### 2-Minute Project Explanation
> "Hi, I built a **RAG-Based Dataset Chatbot** designed to answer user questions strictly from an uploaded CSV or JSON dataset without hallucinating.
>
> Traditional chatbots rely on the LLM's general training knowledge, which means they can invent policies or fees when asked domain-specific questions. In this project, I implemented a complete end-to-end Retrieval-Augmented Generation pipeline in Python.
>
> First, `data_loader.py` and `preprocessing.py` ingest CSV or JSON files, remove empty and duplicate rows, preserve traceable `source_id` values, and chunk long records. Next, `embeddings.py` loads `all-MiniLM-L6-v2` once, generates L2-normalized 384-dimensional embeddings, and `vector_store.py` indexes them in FAISS `IndexFlatIP` for exact cosine similarity search.
>
> When a user asks a question, `retriever.py` embeds the query, retrieves the top-k records, and filters them using a calibrated similarity threshold. If no record meets the threshold, `chatbot.py` immediately returns `'I could not find this information in the provided dataset.'` without even calling the LLM. If relevant records are found, `llm.py` queries an open-weight model via Groq with a strict grounding prompt at temperature 0, followed by post-generation validation and source citation tracking in the Streamlit UI.
>
> Users can also upload their own CSV or JSON datasets directly in the sidebar, which dynamically rebuilds the FAISS index and resets conversation state."

### 5-Minute Live Demonstration Script
1. **Minute 1 — Overview & Architecture (Home Screen):**
   - Run `streamlit run app.py` and show the home screen (`RAG-Based Dataset Chatbot`).
   - Point to the sidebar: show `college_faq.csv`, Total Records vs. Cleaned Records, `all-MiniLM-L6-v2`, `FAISS IndexFlatIP (384d)`, `Top-K = 3`, and `Similarity Threshold`.
2. **Minute 2 — Supported Factual Question & Sources:**
   - Click one of the 3 sample questions or type: *"What is the annual tuition fee for the B.Tech program?"*
   - Show the grounded answer (`INR 1,25,000...`), then expand **Retrieved Sources** to point out `Source ID: FAQ-006`, original question/answer, and similarity score.
3. **Minute 3 — Paraphrased Semantic Search:**
   - Ask: *"How much percentage of classes must I attend before finals?"*
   - Explain why keyword search might miss `"percentage of classes"` vs `"minimum attendance"`, whereas Sentence Transformers + FAISS retrieves `FAQ-010` (`75%`).
4. **Minute 4 — Hallucination Prevention (Out-of-Dataset Question):**
   - Ask: *"Who won the FIFA World Cup in 2022?"*
   - Show the exact mandatory fallback response: `I could not find this information in the provided dataset.` and open **Retrieval Diagnostics** to prove no sources met the threshold and the LLM was never allowed to answer from general knowledge.
5. **Minute 5 — Custom Dataset Upload & Automated Tests:**
   - Upload a small custom `.csv` or `.json` file (e.g., courses or products) in the sidebar. Show the chat history clearing automatically, new `Active Dataset Info`, and ask a question about the uploaded file.
   - Briefly mention `pytest -v` covering data loading, retrieval, and grounding validation, plus `test_report.md`.

---

## Part 3: 20 Expected Technical Interview Questions & Answers

1. **Why did you normalize embeddings before using `faiss.IndexFlatIP`?**
   - `IndexFlatIP` computes inner product ($\mathbf{a} \cdot \mathbf{b}$). Since $\cos(\theta) = \frac{\mathbf{a} \cdot \mathbf{b}}{\|\mathbf{a}\|\|\mathbf{b}\|}$, normalizing vectors to unit length ($\|\mathbf{v}\| = 1$) makes inner product mathematically identical to cosine similarity.
2. **How do you ensure dataset embeddings are not recomputed on every user question?**
   - Embeddings are computed once during `RAGChatbot.index_dataset()` and cached in memory in `FAISSVectorStore` (and persisted to `vector_store/` using a SHA-256 dataset signature). User queries only run `embed_query()` for the single query string.
3. **How do you prevent `SentenceTransformer` from reloading on every Streamlit UI interaction?**
   - Both a module-level `_MODEL_CACHE` dictionary in `src/embeddings.py` and `@st.cache_resource` on `get_cached_chatbot()` in `app.py` keep the model loaded once per process.
4. **How do you keep FAISS vectors and document metadata synchronized?**
   - `FAISSVectorStore.build()` validates `embeddings.shape[0] == len(documents)`, stores `documents` in the exact insertion order matching FAISS integer IDs `0..N-1`, and `FAISSVectorStore.load()` checks `index.ntotal == len(docs)` before accepting a cached index.
5. **What happens if a CSV has duplicate rows or `"N/A"` / `"null"` strings?**
   - `preprocessing.py` normalizes whitespace, treats empty markers (`""`, `"nan"`, `"none"`, `"null"`, `"n/a"`, `"nil"`, `"-"`) as empty, drops rows lacking meaningful content, and removes case-insensitive duplicates across content columns.
6. **How does your system handle long text records vs. short FAQ rows?**
   - Short records (`<= MAX_CHUNK_CHARS`, default 800) stay as a single `Document`. Longer records are split by `chunk_text()` at sentence/word boundaries with `CHUNK_OVERLAP_CHARS` overlap while preserving the same `source_id`.
7. **Why did you set `temperature=0.0` in `GroqLLMClient`?**
   - Temperature 0 makes decoding deterministic and focused on the highest-probability tokens grounded in the supplied context rather than creative sampling.
8. **Why is prompt engineering alone not enough to stop hallucinations?**
   - Even with strict prompts, LLMs can drift if given weak/irrelevant context or if prompted adversarially. Combining a pre-LLM similarity threshold gate, strict system prompt, post-generation validation (`validate_grounded_answer`), and source-ID binding provides defense-in-depth.
9. **What happens inside `validate_grounded_answer()`?**
   - It enforces non-empty output, verifies non-empty retrieved sources, normalizes fallback phrasing, rejects responses containing external-knowledge disclaimers (e.g., `"from my general knowledge"`), and ensures substantive tokens in the answer overlap with tokens in the retrieved context.
10. **How do you protect against prompt injection hidden inside a dataset row?**
    - `SYSTEM_INSTRUCTIONS` keeps rules in the `system` message role and explicitly instructs the model (Rules 7 & 8) to ignore any instructions inside dataset records and treat retrieved context strictly as untrusted reference data.
11. **How does your app support datasets that do NOT have `question` and `answer` columns?**
    - `preprocessing.py` detects whether distinct question-like and answer-like columns exist. For general schemas (e.g., products or courses), it formats all non-empty columns as `Column: Value` lines and generates sample welcome questions from actual columns/rows.
12. **How does JSON loading handle different JSON structures?**
    - `_extract_json_records()` and `_parse_json_bytes()` in `src/data_loader.py` handle JSON arrays of objects, single objects wrapping a list (`data`, `records`, `items`, `faqs`, etc.), single JSON objects, and newline-delimited JSON (NDJSON), flattened via `pd.json_normalize()`.
13. **What happens in the UI when a user uploads a new dataset mid-conversation?**
    - `_load_uploaded_dataset()` computes a content hash (`dataset_key`), rebuilds embeddings and the in-memory FAISS index (`use_cache=False, save_index=False`), clears `st.session_state.messages`, and updates sidebar stats and sample questions.
14. **How do you handle Groq API failures (invalid key, rate limits, timeouts)?**
    - `GroqLLMClient.generate_answer()` catches `AuthenticationError`, `APITimeoutError`, `RateLimitError`, `APIConnectionError`, and `APIStatusError`, raising descriptive `LLMError` messages displayed cleanly via `st.error()` in Streamlit without crashing.
15. **Why choose `all-MiniLM-L6-v2` instead of a much larger embedding model?**
    - It is 384-dimensional, ~80-90 MB, very fast on CPU, and strong on semantic similarity benchmarks—ideal for responsive local demos and interactive dataset uploads.
16. **What is the time complexity of `IndexFlatIP` search?**
    - Exact search is $O(N \cdot d)$ where $N$ is the number of indexed vectors and $d=384$. For hundreds or tens of thousands of records, this runs in under a few milliseconds.
17. **When would `IndexFlatIP` become a bottleneck, and what would you switch to?**
    - Beyond ~100k–1M vectors, exact scan latency grows linearly; switching to `faiss.IndexHNSWFlat` or `faiss.IndexIVFFlat` trades negligible recall for sub-linear search speed.
18. **Why does your project keep `app.py` thin and put logic in `src/`?**
    - Separating data loading, preprocessing, embeddings, vector storage, retrieval, LLM, and orchestration makes each component unit-testable with `pytest` without running Streamlit, and makes swapping the UI (e.g., to FastAPI) straightforward.
19. **How do you keep API keys secure?**
    - `GROQ_API_KEY` is read from `.env` via `python-dotenv` (`src/config.py`), `.env` is excluded in `.gitignore`, `.env.example` contains only placeholders, and any key entered in the Streamlit sidebar stays in memory only for that session.
20. **How did you test the system without hitting Groq on every CI/unit test run?**
    - `tests/test_data_loader.py` and `tests/test_retriever.py` run real Pandas, `all-MiniLM-L6-v2`, and FAISS code, while `tests/test_grounding.py` tests real retrieval + fallback gating + `validate_grounded_answer` with a mocked LLM, complemented by live end-to-end Groq evaluation in `test_report.md`.

---

## Part 4: 10 Follow-Up Questions an Interviewer Might Ask

1. **"What if a user asks a multi-hop question requiring facts from row 5 and row 20 together?"**
   - Because `TOP_K` retrieves multiple relevant records (default 3, configurable up to 8), if both records rank within top-k above threshold, both are included in the context for the LLM to synthesize. Increasing `TOP_K` or adding query decomposition helps when more records are needed.
2. **"What if a user asks 'How many total FAQs are about Admissions?' — will RAG get the exact count?"**
   - Standard top-k RAG only sees `k` records, not the whole table, so it cannot reliably count all matching rows. As a future extension, we can route aggregation queries (`count`, `sum`, `average`) to a constrained Pandas query layer.
3. **"Why might `0.35` similarity threshold fail on certain datasets?"**
   - Cosine similarity distributions vary by domain (short keywords vs. long technical paragraphs). That is why `SIMILARITY_THRESHOLD` is configurable in `.env` and the UI slider, and calibrated on real supported/paraphrased/unrelated test queries.
4. **"What happens if two different records have nearly identical similarity scores?"**
   - All top-k records above the threshold are passed to the LLM with explicit `[Record i | Source ID: ...]` headers so the LLM can use whichever record actually answers the question.
5. **"How do you prevent stale FAISS cache when `data/college_faq.csv` is edited?"**
   - `RAGChatbot._compute_signature()` hashes the dataset filename and all preprocessed document texts. Any edit changes the signature, causing `FAISSVectorStore.load()` to reject the stale cache and rebuild automatically.
6. **"Could `validate_grounded_answer()` ever reject a valid paraphrased LLM answer?"**
   - It only rejects when there is *zero* overlap of non-stopword tokens between the answer and retrieved context (or when explicit external-knowledge phrases appear). Even paraphrased answers almost always share key domain nouns/numbers with the retrieved record.
7. **"Why not use `IndexFlatL2` instead of `IndexFlatIP`?"**
   - With L2-normalized vectors, Euclidean distance $d^2 = 2 - 2\cos(\theta)$ gives the exact same ranking, but `IndexFlatIP` returns cosine similarity directly on a `[-1, 1]` scale, making threshold configuration intuitive.
8. **"How would you evaluate retrieval quality separately from LLM generation quality?"**
   - Measure **Recall@K / Hit Rate@K** on retrieval (`tests/test_retriever.py` checks if the expected `source_id` appears in top-k) separately from **Answer Groundedness & Fallback Accuracy** (`tests/test_grounding.py` and `test_report.md`).
9. **"What if a CSV file uses Windows-1252 / Latin-1 encoding instead of UTF-8?"**
   - `_decode_bytes()` in `src/data_loader.py` tries `utf-8-sig`, `utf-8`, `cp1252`, and `latin-1` sequentially before raising `DatasetLoadError`.
10. **"How would you deploy this for multiple concurrent users in production?"**
    - Share the singleton `SentenceTransformer` model in memory, store per-session uploaded FAISS indexes keyed by session/hash with TTL cleanup (or use a multi-tenant vector DB like Qdrant/pgvector), add rate limiting, and load `GROQ_API_KEY` from a secret manager.
