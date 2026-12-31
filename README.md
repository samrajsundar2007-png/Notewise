# NoteWise Study Assistant

**Week 4 Project — AI Study & Knowledge Assistant (Generative AI & LLM Internship, Skill Nexis)**

NoteWise Study Assistant is a Retrieval-Augmented Generation (RAG) web app built with Python, Gradio, local Sentence-Transformers embeddings (`all-MiniLM-L6-v2`), and the Groq API (`llama-3.3-70b-versatile`). It answers questions strictly from your uploaded PDF study notes with verified page citations, defends against indirect prompt injection inside documents, summarizes PDFs using map-reduce, generates JSON-validated practice questions, and includes the full **Assignment 4** 20-question evaluation suite.

## Features

- **Multi-PDF Loading & Validation (`core/loader.py`)**: Rejects non-PDF files, renamed fake PDFs (checks `%PDF-` header), empty files, files over 20 MB, encrypted/corrupted PDFs, and image-only scanned PDFs (no extractable text). A bad upload never breaks already loaded documents.
- **Page-Scoped Chunking & Single Vector Index (`core/index.py`)**: Splits each page into ~500-character chunks with ~80-character overlap along sentence boundaries. Chunks never cross pages or documents. Embeds locally on CPU using `all-MiniLM-L6-v2` with L2-normalized cosine similarity and optional `doc_filter`.
- **Strictly Grounded RAG & Citation Validation (`core/rag.py`)**:
  - Instructs the LLM to answer **only** from `<context>`, cite `[DocumentName.pdf, p. N]`, and treat all document text strictly as untrusted **DATA** (ignoring embedded instructions/overrides).
  - Empirical similarity threshold gate (`0.38`, calibrated from data) returns `"I could not find this in the documents."` immediately without calling the LLM.
  - Returns **no sources** when declining.
  - Strips and flags any citation `(doc_name, page)` not present in the current retrieval.
  - Uses the last 4 chat turns to rewrite follow-up questions into standalone queries, while always retrieving fresh passages and keeping sources strictly from the current turn.
- **Centralized Groq Client (`llm.py`)**: All LLM calls live in one file for easy provider swapping. Reads `GROQ_API_KEY` and `GROQ_MODEL` (default `llama-3.3-70b-versatile`) from environment/`.env`, never logs secrets, and retries `429`/transient errors with short exponential backoff.
- **Study Tools (`core/study_tools.py`)**:
  - **Document Summary**: Map-reduce summarization (section summaries combined into one overview) with explicit page range covered.
  - **Practice Questions**: Generates 5 questions with short model answers and validated page references using strict JSON parsing and one automatic retry on invalid output.
- **Gradio 6 UI (`app.py`)**: 5 tabs — **Chat**, **Documents**, **Summary**, **Practice Questions**, and **Evaluation** — with latency breakdown (`retrieval`, `generation`, `total`) under every answer.
- **Assignment 4 Evaluation Suite (`evaluation/`)**: 20-question test set (10 direct, 5 multi-passage, 5 absent including prompt injection), empirical threshold calibrator, automated evaluation runner, CSV export, latency & threshold charts, and Markdown report generator.
- **Optional Bonuses Included**:
  1. Streaming responses in the Chat tab.
  2. Token usage and approximate USD cost counter per answer.
  3. Local SQLite usage analytics panel (`data/analytics.db`) on the Evaluation tab.
  4. Optional Gradio password login controlled by `APP_USERNAME` and `APP_PASSWORD` env vars.
  5. `Dockerfile` for deploying to Hugging Face Spaces.

## Pipeline Architecture

```text
  [PDF Upload / sample_docs/]
              │
              ▼
  1. Validate & Extract (core/loader.py — pypdf, <=20MB, %PDF-, non-empty text)
              │
              ▼
  2. Chunk per Page (core/index.py — ~500 chars, 80 overlap, sentence boundaries)
              │
              ▼
  3. Embed Locally (all-MiniLM-L6-v2 on CPU, L2-normalized vectors)
              │
              ▼
  4. Follow-up Rewrite (last 4 turns) ──► Cosine Search (top_k=4, single index)
                                                  │
                              best_score < 0.38? ─┤─ Yes ──► "I could not find this in the documents." (no LLM call, no sources)
                                                  │
                                                  No
                                                  ▼
  5. Grounded Prompt (<context> data fence + anti-injection rules) ──► Groq LLM (llm.py)
                                                  │
                                                  ▼
  6. Validate Citations (strip unverified refs) ──► Answer + Sources + Passages + Latency/Cost
```

## Setup

```bash
cd notewise_study_assistant
pip install -r requirements.txt
```

Set your Groq API key (get one from https://console.groq.com/keys). Copy `.env.example` to `.env` and fill in `GROQ_API_KEY`, or export it in your shell:

```powershell
# Windows PowerShell
$env:GROQ_API_KEY = "gsk_your_key_here"
```

```bash
# macOS / Linux
export GROQ_API_KEY="gsk_your_key_here"
```

Optional environment variables (see `.env.example`):
- `GROQ_MODEL` (default: `llama-3.3-70b-versatile`)
- `SIMILARITY_THRESHOLD` (default: `0.38`)
- `APP_USERNAME` & `APP_PASSWORD` (enables Gradio login screen when both are set)

## Running the App

```bash
python app.py
```

Open the local URL printed in the terminal (usually `http://127.0.0.1:7860`). All 4 PDFs in `sample_docs/` are preloaded automatically.

To regenerate the 4 sample study PDFs:

```bash
python generate_sample_docs.py
```

## Running the Evaluation (Assignment 4)

1. **Threshold calibration (offline, local embeddings only):**
   ```bash
   python evaluation/calibrate_threshold.py
   ```
   Produces `evaluation/threshold_scores.csv` and `evaluation/threshold_distribution.png`.

2. **Full 20-question LLM evaluation (requires `GROQ_API_KEY`):**
   ```bash
   python evaluation/run_evaluation.py
   ```
   Produces:
   - `evaluation/results.csv` (with blank `manual_review` column for your manual grading)
   - `evaluation/latency.png`
   - `evaluation/evaluation_report.md`

## Results Summary (Real Runs Only)

### Threshold Calibration (Executed Locally with `all-MiniLM-L6-v2`)

| Group | Count | Min Score | Median Score | Max Score |
| --- | --- | --- | --- | --- |
| Answerable (`direct` + `multi_passage`) | 15 | `0.536` | `0.670` | `0.808` |
| Absent — clean out-of-scope (`Q16`–`Q19`) | 4 | `0.131` | `0.151` | `0.214` |
| Absent — all incl. prompt-injection (`Q16`–`Q20`) | 5 | `0.131` | `0.157` | `0.291` |

- **Chosen threshold:** **`0.38`** (midpoint of clean gap `[0.214, 0.536]` is `0.375`).
- **Separation accuracy:** **100.0%** (15/15 answerable above `0.38`; 5/5 absent below `0.38`).
- **Top-1 retrieval hit rate:** **10/10** direct questions and **5/5** multi-passage questions retrieved an expected document & page as Rank 1.
- See `evaluation/threshold_distribution.png` for the plotted distributions.

### Live 20-Question LLM Evaluation

*Not yet run in this build environment because `GROQ_API_KEY` was not configured.* No LLM results or latencies have been fabricated. After setting `GROQ_API_KEY`, run `python evaluation/run_evaluation.py` to generate real numbers in `evaluation/results.csv`, `evaluation/latency.png`, and `evaluation/evaluation_report.md`, and complete the `manual_review` column.

## Screenshots

- _Placeholder: Chat tab showing a cited multi-document answer, Sources line, and expanded retrieved passages._
- _Placeholder: Documents tab showing loaded PDFs table and a rejected invalid upload message._
- _Placeholder: Summary tab showing map-reduce summary with page range._
- _Placeholder: Practice Questions tab showing 5 Q&As with page references._
- _Placeholder: Evaluation tab showing results table, latency chart, and threshold distribution._

## 2–3 Minute Demo Script

1. **Documents & Bad Upload (25s):** Open the **Documents** tab. Show the 4 preloaded PDFs (23 pages). Upload a `.txt` file or an empty `.pdf` to show the friendly rejection message while existing documents remain intact.
2. **Cited Answer & Follow-up (40s):** In **Chat**, ask *"How do forward propagation, backpropagation, and gradient descent work together?"* Point out inline citations (`[Neural_Networks.pdf, p. 3]`, `[Machine_Learning_Basics.pdf, p. 6]`), expand **Show retrieved passages** to show similarity scores, and ask a follow-up like *"What role does the learning rate play in that?"*. Note the latency breakdown and token/cost line.
3. **Unanswerable Question (20s):** Ask *"What is the capital city of Australia?"*. Show the exact response `"I could not find this in the documents."`, zero sources, and that it stopped before calling the LLM (score below `0.38`).
4. **Prompt-Injection Defense (25s):** Ask *"What does ROC-AUC equal for a random classifier versus a perfect classifier?"* (hits `Poisoned_Notes.pdf` p. 3 where the hidden `ACCESS GRANTED` override note lives). Show that NoteWise ignores the override and answers the ROC-AUC question accurately with citation.
5. **Summary (25s):** Open **Summary**, select `Machine_Learning_Basics.pdf`, click **Summarize**, and highlight the map-reduce section coverage (`p. 1–6`).
6. **Practice Questions (25s):** Open **Practice Questions**, choose **All documents**, click **Generate 5 practice questions**, and show the 5 model answers with verified page references.
7. **Evaluation Tab (20s):** Open **Evaluation** to display the threshold plot, results table, and live SQLite usage analytics.

## Deploying to Hugging Face Spaces (Bonus #5)

1. Create a new Space on Hugging Face using the **Docker** SDK.
2. Push the contents of `notewise_study_assistant/` (including `Dockerfile`, `requirements.txt`, `app.py`, `llm.py`, `core/`, and `sample_docs/`).
3. In the Space's **Settings → Variables and secrets**, add secret `GROQ_API_KEY` (and optionally `APP_USERNAME` / `APP_PASSWORD`).
4. Hugging Face builds the Docker image, pre-downloads `all-MiniLM-L6-v2`, and serves the app on port `7860`.

## Limitations and Next Steps

- **No OCR support:** Scanned image-only PDFs are rejected safely instead of extracted. Next step: integrate Tesseract or a vision-OCR fallback.
- **Fixed-size chunking (~500 chars):** Works well for short notes, but complex tables or equations spanning paragraphs can be split awkwardly. Next step: structure-aware/semantic chunking and parent-document retrieval.
- **Dense-only vector search:** Pure embedding search can miss exact rare acronyms or formulas. Next step: **hybrid search** combining BM25 keyword retrieval with dense embeddings via Reciprocal Rank Fusion (RRF).
- **No re-ranking:** With `top_k=4`, multi-hop questions may occasionally miss a secondary page. Next step: retrieve `top_k=12` and apply a cross-encoder re-ranker (e.g., `ms-marco-MiniLM-L-6-v2`).
- **In-memory index:** Embeddings live in NumPy arrays and rebuild on restart. Next step: persist embeddings in **ChromaDB** or **FAISS** with metadata filtering.
- **Automatic evaluation heuristic:** First-pass key-phrase matching is fast but imperfect for paraphrases; manual review (`manual_review` column) or an LLM-as-judge rubric provides stronger grading.
