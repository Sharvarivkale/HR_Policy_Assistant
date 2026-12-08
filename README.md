# AZ4C Campus Assignment, Level 4: HR policy assistant

Welcome. This is the level 4 problem in AZ4C's campus drive. It should take **about 15 to 20 hours**, and you have
**4 days** to submit it. You only need free tools: Python 3.10 or newer, Git and a GitHub account. A free local
model (Ollama) is optional.

Level 4 is hard on purpose. **An unfinished solution with clear reasoning can score more than a finished level 1.**
If you run out of time, stop, and write down what works, what doesn't, and what you would do next.

> **Keep the `assistant` folder and its function names as they are.** Our hidden tests run your code through
> them, so a renamed or moved folder can't be graded. Add your own files and modules around them. We grade
> one problem: if you started another level first, delete that level's folder before you hand in.

## The business problem

Tarangini Softworks (a made-up company) has 1,200 employees and a long employee handbook: 25 chapters, over 100
numbered sections, tables and appendices. Every day HR answers
the same questions: "How many leaves do I have?", "Can I work from home on Friday?", "What is the hotel limit in
Pune?". The answers are all in the handbook, but nobody reads it.

HR wants an assistant that:

1. answers **only from the handbook**, never from general knowledge;
2. says **which section** the answer comes from (for example "4.2 Earned leave"), so people can check it;
3. replies **"Please ask HR"** when the handbook doesn't cover the question, instead of guessing.

A wrong answer here is worse than no answer: an employee who is told the wrong notice period can lose money.

## Get started

```bash
python data/generate.py --me your.email@example.com   # use the email your invitation was sent to
pip install -r requirements.txt
python -m pytest            # the sample tests: they fail until you write your code
```

`generate.py` makes **your own** `data/handbook.md` and `data/sample_qa.json`. Every student's handbook has
different numbers, so please use the email your invitation was sent to.

Read the handbook before you write code. Look for the tricky parts: an old policy replaced by a new one, exceptions,
tables, sections that look alike, worked examples.

## Step 1: research first (RESEARCH.md)

Before you build, find out how this is usually done, and fill in `RESEARCH.md` (one page). Compare at least:

- **Chunking:** how to split a long document (by heading, by fixed size, with overlap...). What goes wrong with each?
- **Retrieval:** keyword search (for example BM25), vector search (embeddings), and hybrid (both). Which fits a
  handbook full of numbers and section names?
- **Stopping made-up answers:** how does your assistant know when the handbook doesn't answer the question?
- **Your test set:** write **at least 20 questions** with the right answer and section (include some the handbook
  does not cover, and some phrased differently from the handbook). Report your own accuracy on them.

## Step 2: build the assistant

Write `answer(question)` in `assistant/qa.py`. Its docstring is the contract:

```python
answer("How many earned leaves do I get?")
# {"answer": "You get 18 days of earned leave a year.", "section": "4.2 Earned leave"}

answer("Does the company pay for my gym?")
# {"answer": "The handbook does not cover this. Please ask HR.", "section": None}
```

You choose the method. Some options:

- **No model:** keyword retrieval plus rules to pull out the right sentence. Free, fast, and you can explain every
  answer.
- **With a model:** retrieve the right sections, then ask a model to answer from them only. `assistant/llm.py` calls
  any OpenAI-compatible endpoint (Ollama on your laptop is free; Azure for Students also works). Read its docstring.

You may use any library (list it in `requirements.txt`). Two rules:

- Always read the handbook with `load_handbook()`: we test on a handbook you have not seen (same sections, different
  numbers), so answers typed into your code will be wrong.
- We test with **our own model settings** (`LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY`), so don't hard-code yours, and
  never commit an API key.

## Deliverables

1. A **public GitHub repository** with your code, your own tests in `tests/`, and this README with your notes below.
2. `RESEARCH.md`, filled in.
3. A **video of at most 5 minutes** (screen and voice): run your assistant on a few questions, including one it
   should refuse, and explain one design choice in your own words. Upload it unlisted to YouTube, Loom or Google
   Drive.

## Rules

- Your own work. AI tools (ChatGPT, Copilot, others) are allowed: say how you used them in your notes. Be honest: it
  counts, and you must be able to explain your code in the video.
- Don't edit the generated data files. Don't commit API keys.

## Submit

Push your work to a public GitHub repository, then use the submit link in your invitation email to send us the
repository link and the video link before the deadline.

## Your notes

### Repository & Project Overview

- **GitHub Repository:** [Sharvarivkale/HR_Policy_Assistant](https://github.com/Sharvarivkale/HR_Policy_Assistant)
- **Clone URL:** `https://github.com/Sharvarivkale/HR_Policy_Assistant.git`

This repository implements an end-to-end **Retrieval-Augmented Generation (RAG)** HR Policy Assistant for Tarangini Softworks (25 chapters, 100+ sections, tables, and appendices). Given an employee question in natural language, the assistant retrieves relevant policy chunks using semantic + keyword hybrid search, refuses out-of-scope or prompt-injection queries with `"Please ask HR"`, and returns grounded answers backed by actual document chapter/section metadata via both the Python `assistant.answer()` contract and an integrated Web UI (`app.py` + `frontend/`).

### Technologies Used

| Technology | Purpose |
| --- | --- |
| Python 3.10+ | Core application, backend HTTP server, and CLI |
| Ollama (`llama3.2`) / OpenAI-compatible API | Local or configured LLM answer synthesis |
| Sentence Transformers (`all-MiniLM-L6-v2`) | 384-dimensional dense text embeddings |
| FAISS (`IndexFlatIP`) | Cosine similarity vector search |
| scikit-learn `TfidfVectorizer` | Sparse keyword retrieval and hybrid reranking |
| PyPDF & `fpdf2` | PDF parsing, page tracking, and PDF test generation |
| HTML, CSS, JavaScript | Integrated web chat UI (`frontend/`) |
| Pytest | Unit, integration, UI server, and starter-pack tests |

### Project Folder Structure

```text
HR_Policy_Assistant/
├── assistant/
│   ├── __init__.py          # Starter-pack export (`answer`)
│   ├── qa.py                # Mandatory starter-pack contract (`handbook_path`, `load_handbook`, `answer`, `answer_with_rag`)
│   ├── llm.py               # Modular Ollama / OpenAI-compatible LLM service, system prompt, and typed errors
│   ├── rag.py               # End-to-end Day 3 RAG pipeline (threshold check, metadata context, source attribution)
│   ├── server.py            # Local HTTP server serving `frontend/` and `/api/health`, `/api/samples`, `/api/ask`
│   ├── document_loader.py   # PyPDF & Markdown loading + chapter/section/page extraction
│   ├── chunker.py           # Fixed-size, section-level, and section-aware overlapping chunkers
│   ├── embeddings.py        # Sentence-Transformer (`all-MiniLM-L6-v2`) embedding generation
│   ├── vector_store.py      # FAISS `IndexFlatIP` persistence and cosine similarity search
│   ├── tfidf_retriever.py   # TF-IDF sparse baseline retriever (Day 1 comparison & hybrid scoring)
│   ├── retriever.py         # End-to-end semantic/hybrid retrieval with threshold & injection guards
│   └── pdf_utils.py         # Helper to render Markdown handbooks to multi-page PDFs for testing
├── frontend/
│   ├── index.html           # Web UI markup
│   ├── styles.css           # Web UI styling
│   └── app.js               # Frontend chat, sample question loader, and citation display
├── data/
│   ├── generate.py          # Starter-pack per-student handbook generator
│   ├── handbook.md          # Generated handbook (untouched, gitignored)
│   └── sample_qa.json       # Generated sample QA checks (untouched, gitignored)
├── scripts/
│   └── run_day1_experiments.py  # Reproducible Day 1 benchmark script for RESEARCH.md
├── tests/
│   ├── test_sample.py       # Official starter-pack sample tests (calls `assistant.answer`)
│   ├── test_pipeline.py     # Day 2 unit & integration tests (PDF, chunking, FAISS, metadata, unknowns)
│   ├── test_rag.py          # Day 3 unit & integration tests (RAG, grounding, thresholds, Ollama failures)
│   ├── test_ui_server.py    # Web UI HTTP server and API endpoint tests
│   └── eval_questions.json  # 28-question evaluation set for RESEARCH.md
├── .env.example             # Sample environment configuration for Ollama / Azure OpenAI & RAG settings
├── app.py                   # Launcher for the integrated Web UI (`http://127.0.0.1:8000`)
├── conftest.py              # Pytest path setup
├── pytest.ini               # Pytest configuration for Windows FAISS compatibility
├── requirements.txt         # Python dependencies
├── RESEARCH.md              # Day 1 research findings and measured benchmark tables
└── README.md                # Assignment guide, setup instructions, and project notes
```

### How the System Works (RAG Workflow & Retrieval)

1. **Document Loading & Chunking (`assistant/document_loader.py`, `assistant/chunker.py`):** Loads Markdown or PDF handbooks, extracts `chapter`, `section`, and `page_number`, skips Table of Contents and empty chapter intros, flags superseded `Appendix A` sections (`is_superseded=True`), and splits oversized sections using section-aware overlapping chunks (`max_words=180`, `overlap_words=40`).
2. **Question Validation & Guardrails (`assistant/rag.py`, `assistant/retriever.py`):** Rejects empty/invalid input (`status="empty_question"`) and blocks pure prompt-injection attempts with `"Please ask HR"`.
3. **Hybrid Retrieval & Similarity Gate (`assistant/retriever.py`):** Encodes queries with `all-MiniLM-L6-v2`, filters FAISS `IndexFlatIP` cosine similarity at `score_threshold` (default `0.42`), excludes `Appendix A` policies, and reranks using:
   ```text
   final_score = 0.75 * semantic_score + 0.25 * tfidf_score
   ```
   For substantial two-part questions joined by `" and "`, it retrieves context for both clauses while keeping the first part as the primary `section`.
4. **Grounded Ollama Synthesis (`assistant/llm.py`):** If no chunks meet the threshold, returns `"The handbook does not cover this. Please ask HR."` (`section=None`) without calling the LLM. Otherwise formats retrieved chunks with chapter/section/page metadata and sends `HR_SYSTEM_PROMPT` + context + question to Ollama (`/v1/chat/completions`, default `llama3.2`) or any configured `LLM_BASE_URL` / `LLM_MODEL` / `LLM_API_KEY`.
5. **Metadata-Backed Attribution & Error Separation (`assistant/rag.py`):** Attaches `section` and `sources` strictly from retrieved chunk metadata (never LLM-generated text) and separates `LLMUnavailableError` / `LLMTimeoutError` / `LLMResponseError` (`status="service_error"`) from missing-policy refusals.

### Local Evaluation Results (`tests/eval_questions.json`)

Measured locally with `python scripts/run_day1_experiments.py` (see [RESEARCH.md](RESEARCH.md) for the full breakdown):

| Metric | Result |
| --- | --- |
| Total Evaluation Questions | `28` (`23` covered, `5` uncovered/trick) |
| Semantic Retrieval Top-1 Section Accuracy (`threshold=0.42`) | `20 / 23` (`87.0%`) |
| Hybrid Retrieval Top-1 Section Accuracy (`0.75` semantic + `0.25` TF-IDF) | `21 / 23` (`91.3%`) |
| Top-3 Section Recall | `23 / 23` (`100.0%`) |
| End-to-End Fact & Section Accuracy | `22 / 23` (`95.7%`) |
| Uncovered / Trick Questions Rejected (`"Please ask HR"`) | `5 / 5` (`100.0%`) |
| Covered False Refusals | `0 / 23` (`0.0%`) |

### Installation and Setup (Clone to Run Locally)

#### 1. Clone the Repository
```bash
git clone https://github.com/Sharvarivkale/HR_Policy_Assistant.git
cd HR_Policy_Assistant
```

#### 2. Create and Activate a Virtual Environment (Python 3.10+)

- **Windows (PowerShell):**
  ```powershell
  py -3 -m venv .venv
  .\.venv\Scripts\Activate.ps1
  ```
  *(If PowerShell blocks script execution, run `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned` once, or run `.venv\Scripts\python.exe` directly. In VS Code, select `.venv\Scripts\python.exe` via `Ctrl+Shift+P` -> `Python: Select Interpreter`.)*

- **macOS / Linux (Bash):**
  ```bash
  python3 -m venv .venv
  source .venv/bin/activate
  ```

#### 3. Install Dependencies
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

#### 4. Generate Handbook Data (Required After Cloning)
`data/handbook.md` and `data/sample_qa.json` are gitignored, so generate them locally before running tests or starting the app:
```bash
python data/generate.py --me your.email@example.com
```

#### 5. Install and Start Ollama (Local LLM)
Download Ollama from [ollama.com](https://ollama.com), pull the default `llama3.2` model, and ensure the service is running:
```bash
ollama --version
ollama pull llama3.2
ollama serve
```
*(Ollama Desktop on Windows starts the server automatically in the background; run `ollama serve` if the service is not already active.)*

#### 6. Configure Environment Variables (Optional)
To override defaults or point to another OpenAI-compatible / Azure OpenAI endpoint, copy `.env.example` to `.env`:
```ini
LLM_BASE_URL=http://localhost:11434/v1
LLM_MODEL=llama3.2
LLM_API_KEY=
RAG_SCORE_THRESHOLD=0.42
RAG_HYBRID_ALPHA=0.75
```
*(Never commit `.env` or any real API keys.)*

#### 7. Run the Application and Tests

- **Launch the Integrated Web UI (`http://127.0.0.1:8000`):**
  ```bash
  python app.py
  ```
  *(Pass `--no-browser` to skip opening a browser tab automatically, or `--port 8080` to change the port.)*

- **Query the Assistant from Python CLI:**
  ```bash
  python -c "from assistant.qa import answer_with_rag; print(answer_with_rag('Can I take earned leave during probation?').to_dict())"
  ```

- **Run Unit, Pipeline, RAG, and Web UI Tests (mocked LLM — works without Ollama running):**
  ```bash
  python -m pytest tests/test_pipeline.py tests/test_rag.py tests/test_ui_server.py -v
  ```

- **Run the Full Test Suite (includes live starter-pack checks in `tests/test_sample.py` against Ollama / `LLM_*`):**
  ```bash
  python -m pytest -v
  ```

- **Run the Day 1 Retrieval Benchmark:**
  ```bash
  python scripts/run_day1_experiments.py
  ```

### What Was Hard and How I Solved It

- **Extracting clean structure & page numbers from PDFs:** Plain PDF text lacks `#`/`##`/`###` Markdown markers, and numbered steps inside sections (e.g. `1. Open the HR portal...`) look similar to chapter headings (`1. Introduction`). I built a heading classifier in `assistant/document_loader.py` that skips Table of Contents blocks, distinguishes chapter titles from numbered list sentences, filters out bare chapter-intro blurbs, tracks per-line PDF page numbers across section splits, and tags Appendix A as `is_superseded=True`.
- **Stopping out-of-scope guesses without false refusals:** Pure TF-IDF could not cleanly separate covered from uncovered questions (`0/5` rejected at threshold `0.12`; `6/23` false refusals at `0.16`). Measuring Sentence-Transformer cosine scores across the 28-question set revealed a clear margin between covered questions (min `0.4272`, mean `0.6499`) and uncovered questions (max `0.4102`, mean `0.3451`), allowing `score_threshold = 0.42` to reject `5/5` uncovered/trick questions with `0/23` false refusals.
- **Disambiguating closely related sections:** Pure semantic search ranked `5.2 Working fully remotely for a time` slightly above `5.1 Hybrid work policy` for *"How many days a week can I work from home?"*. Combining the `0.42` semantic gate with hybrid lexical reranking (`0.75 * semantic + 0.25 * tfidf`) improved Top-1 section accuracy from `20/23` (`87.0%`) to `21/23` (`91.3%`) in retrieval and `22/23` (`95.7%`) end-to-end.
- **Windows `faiss-cpu` + `pytest` FD capture collision:** On Python 3.13 Windows, pytest's default `--capture=fd` file-descriptor redirection triggered `0xc0000008` when loading `_swigfaiss` during test collection. Setting `addopts = --capture=sys` in `pytest.ini` resolves it cleanly so `python -m pytest` passes without extra flags.
- **Separating LLM failures from `"Please ask HR"` and preventing false refusals:** Naive checks like `"ask hr" in reply.lower()` would misclassify real handbook rules (e.g., *"you may ask HR for a mentor"* in Chapter 20). `assistant/llm.py` uses strict refusal pattern matching, while `assistant/rag.py` maps unavailable Ollama endpoints, timeouts, and malformed JSON into `status="service_error"` instead of `"Please ask HR"`.

### What I Would Improve Next

- Expand handbook-specific abbreviations parsed dynamically from `Appendix B` (e.g., `WFH` -> `work from home`) to improve retrieval on acronym-heavy queries (`q21` in `tests/eval_questions.json`).
- Add conversation history / follow-up question support in the Web UI while keeping every turn strictly grounded in the retrieved handbook sections.

### Honest AI-Use Note

I used AI coding assistants (such as ChatGPT / Copilot / agentic coding tools) during development in the following ways:
- **Architecture & Boilerplate:** Brainstorming the modular layout across `assistant/` (`document_loader.py`, `chunker.py`, `retriever.py`, `llm.py`, `rag.py`, `server.py`) and scaffolding the HTML/CSS/JS frontend (`frontend/`).
- **Testing & Benchmarking:** Drafting initial `pytest` test cases (`tests/test_pipeline.py`, `tests/test_rag.py`, `tests/test_ui_server.py`) and the `scripts/run_day1_experiments.py` benchmark runner.
- **Debugging & Documentation:** Troubleshooting Windows `faiss-cpu` pytest capture issues, refining refusal/prompt-injection guardrails, and polishing `RESEARCH.md` and `README.md` formatting.

**What remained my own verification and decisions:** All design choices (such as section-aware chunking, excluding `Appendix A`, choosing the `0.42` semantic gate + `0.75/0.25` hybrid reranking, and separating LLM errors from `"Please ask HR"`), test question design (`tests/eval_questions.json`), code review, and local execution of benchmarks and `pytest` suites were checked and run locally so that every reported metric reflects actual measured results.
