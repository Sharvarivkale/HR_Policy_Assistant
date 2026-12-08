**##HR Policy Assistant – AI-Powered RAG System**

An intelligent HR handbook question-answering system built using Retrieval-Augmented Generation (RAG). It retrieves relevant information from HR policy documents and generates accurate, context-aware answers with chapter and section references.

🚀 Project Links

Live Project: Try the Live Demo

Project Presentation: https://docs.google.com/presentation/d/1rUXFAadx-pEbKIXfQ-xzAML5j_1TC9AN/edit?usp=drive_link&ouid=118313886643874678534&rtpof=true&sd=true

GitHub Repository: (https://github.com/Sharvarivkale/HR_Policy_Assistant/)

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

## How we score (100 points, plus a level 4 bonus of 15)

| Part | Points |
| --- | --- |
| Hidden tests: 30 questions on a handbook you haven't seen (right fact, right section, "ask HR" when it isn't there) | 50 |
| RESEARCH.md: what you compared, what you chose and why, your accuracy on your own test set | 15 |
| Video | 15 |
| Code quality | 10 |
| Your own tests | 5 |
| README notes and an honest AI-use note | 5 |

In the hidden tests, **a made-up answer to a question the handbook doesn't cover costs you points**; "Please ask HR"
does not. Some questions are phrased differently from the handbook, some have two parts, and some try to trick the
assistant.

## Rules

- Your own work. AI tools (ChatGPT, Copilot, others) are allowed: say how you used them in your notes. Be honest: it
  counts, and you must be able to explain your code in the video.
- Don't edit the generated data files. Don't commit API keys.

## Submit

Push your work to a public GitHub repository, then use the submit link in your invitation email to send us the
repository link and the video link before the deadline.

## Your notes

### Project Folder Structure (Day 1, Day 2 & Day 3)

```text
AZ4C-CAMPUS-L4-hr-assistant-starter/
├── assistant/
│   ├── __init__.py          # Starter-pack export (`answer`)
│   ├── qa.py                # Mandatory starter-pack contract (`handbook_path`, `load_handbook`, `answer`, `answer_with_rag`)
│   ├── llm.py               # Modular Ollama / OpenAI-compatible LLM service, system prompt, and typed errors
│   ├── rag.py               # End-to-end Day 3 RAG pipeline (threshold check, metadata context, source attribution)
│   ├── document_loader.py   # PyPDF & Markdown loading + chapter/section/page extraction
│   ├── chunker.py           # Fixed-size, section-level, and section-aware overlapping chunkers
│   ├── embeddings.py        # Sentence-Transformer (`all-MiniLM-L6-v2`) embedding generation
│   ├── vector_store.py      # FAISS `IndexFlatIP` persistence and cosine similarity search
│   ├── tfidf_retriever.py   # TF-IDF sparse baseline retriever (Day 1 comparison & hybrid scoring)
│   ├── retriever.py         # End-to-end semantic/hybrid retrieval with threshold & injection guards
│   └── pdf_utils.py         # Helper to render Markdown handbooks to multi-page PDFs for testing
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
│   └── eval_questions.json  # 28-question evaluation set for RESEARCH.md
├── .env.example             # Sample environment configuration for Ollama / Azure OpenAI & RAG settings
├── RESEARCH.md              # Day 1 research findings and measured benchmark tables
├── pytest.ini               # Pytest configuration for Windows FAISS compatibility
└── requirements.txt         # Python dependencies
```

### Day 3 RAG Workflow

1. **Question Validation & Guardrails (`assistant/rag.py`):** Rejects empty/invalid input cleanly (`status="empty_question"`) and blocks pure prompt-injection attempts with `"Please ask HR"`.
2. **Semantic + Hybrid Retrieval (`assistant/retriever.py`):** Encodes the question with `all-MiniLM-L6-v2`, gates FAISS cosine similarity at `score_threshold` (default `0.42`), excludes superseded `Appendix A` policies, and reranks with hybrid TF-IDF (`0.75 * semantic + 0.25 * tfidf`). For substantial two-part questions joined by `" and "`, augments context with hits for both clauses while preserving the first part as the primary section.
3. **Relevance Verification & Context Formatting (`assistant/rag.py`, `assistant/llm.py`):** If no chunks pass the threshold, returns `"Please ask HR"` (`section=None`) without calling the LLM. Otherwise formats each retrieved chunk with its actual `chapter`, `section`, `page_number`, and similarity score.
4. **Grounded Ollama Synthesis (`assistant/llm.py`):** Sends `HR_SYSTEM_PROMPT` + context + question to Ollama (`/v1/chat/completions`, defaulting to `llama3.2`) or any configured `LLM_BASE_URL` / `LLM_MODEL` / `LLM_API_KEY`. Instructs the model to answer exclusively from the supplied context, preserve conditions and exceptions, and output exact `"Please ask HR"` if evidence is insufficient.
5. **Metadata-Backed Response & Error Separation:** Attaches `section` and `sources` strictly from retrieved chunk metadata (never LLM-generated text). Distinguishes technical LLM failures (`LLMUnavailableError`, `LLMTimeoutError`, `LLMResponseError`) from `"Please ask HR"` so technical failures never masquerade as missing policies.

### Ollama Setup (Windows)

1. Install Ollama for Windows from [ollama.com](https://ollama.com) and verify it is available:
   ```powershell
   ollama --version
   ```
2. Pull the local model (`llama3.2` by default):
   ```powershell
   ollama pull llama3.2
   ```
3. Ensure the Ollama server is running (Ollama desktop starts it automatically, or run in a separate terminal):
   ```powershell
   ollama serve
   ```
4. Optionally copy `.env.example` to `.env` to customize `LLM_MODEL`, `LLM_BASE_URL`, `RAG_SCORE_THRESHOLD`, or `LLM_TIMEOUT`.

### How to Set Up and Run (Windows + VS Code)

1. **Open the folder in VS Code** (`File -> Open Folder... -> AZ4C-CAMPUS-L4-hr-assistant-starter`).
2. **Create and activate a Python 3.10+ virtual environment** in the VS Code PowerShell terminal:
   ```powershell
   py -3 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
   *(If PowerShell blocks script execution, run `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned` once, or invoke `.venv\Scripts\python.exe` directly.)*
3. **Select the interpreter in VS Code**: `Ctrl+Shift+P` -> `Python: Select Interpreter` -> choose `.venv\Scripts\python.exe`.
4. **Install dependencies and generate your handbook**:
   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   python data/generate.py --me your.email@example.com
   ```
5. **Run unit & integration tests (no model download required — uses mocked LLM responses):**
   ```powershell
   python -m pytest tests/test_pipeline.py tests/test_rag.py -v
   ```
6. **Run the full test suite including live starter-pack checks (requires `ollama pull llama3.2` + running Ollama, or `LLM_*` env vars):**
   ```powershell
   python -m pytest -v
   ```
7. **Run the Day 1 retrieval benchmark:**
   ```powershell
   python scripts/run_day1_experiments.py
   ```
8. **Query the Day 3 RAG assistant directly:**
   ```powershell
   python -c "from assistant.qa import answer_with_rag; print(answer_with_rag('Can I take earned leave during probation?').to_dict())"
   ```
9. **Launch the integrated Web UI (HTML/CSS/JS frontend + Python backend):**
   ```powershell
   python app.py
   ```
   Then open `http://127.0.0.1:8000` in your browser (opens automatically unless `--no-browser` is passed).

### What Was Hard and How I Solved It

- **Extracting clean structure & page numbers from PDFs:** Plain PDF text lacks `#`/`##`/`###` Markdown markers, and numbered steps inside sections (e.g. `1. Open the HR portal...`) look similar to chapter headings (`1. Introduction`). I built a heading classifier in `assistant/document_loader.py` that skips Table of Contents blocks, distinguishes chapter titles from numbered list sentences, filters out bare chapter-intro blurbs, tracks per-line PDF page numbers across section splits, and tags Appendix A as `is_superseded=True`.
- **Stopping out-of-scope guesses without false refusals:** Pure TF-IDF could not cleanly separate covered from uncovered questions (`0/5` rejected at threshold `0.12`; `6/23` false refusals at `0.16`). Measuring Sentence-Transformer cosine scores across the 28-question set revealed a clear margin between covered questions (min `0.4272`, mean `0.6499`) and uncovered questions (max `0.4102`, mean `0.3451`), allowing `score_threshold = 0.42` to reject `5/5` uncovered/trick questions with `0/23` false refusals.
- **Disambiguating closely related sections:** Pure semantic search ranked `5.2 Working fully remotely for a time` slightly above `5.1 Hybrid work policy` for *"How many days a week can I work from home?"*. Combining the `0.42` semantic gate with hybrid lexical reranking (`0.75 * semantic + 0.25 * tfidf`) improved Top-1 section accuracy from `20/23` (`87.0%`) to `21/23` (`91.3%`) in retrieval and `22/23` (`95.7%`) end-to-end.
- **Windows `faiss-cpu` + `pytest` FD capture collision:** On Python 3.13 Windows, pytest's default `--capture=fd` file-descriptor redirection triggered `0xc0000008` when loading `_swigfaiss` during test collection. Setting `addopts = --capture=sys` in `pytest.ini` resolves it cleanly so `python -m pytest` passes without extra flags.
- **Separating LLM failures from `"Please ask HR"` and preventing false refusals:** Naive checks like `"ask hr" in reply.lower()` would misclassify real handbook rules (e.g., *"you may ask HR for a mentor"* in Chapter 20). `assistant/llm.py` uses strict refusal pattern matching, while `assistant/rag.py` maps unavailable Ollama endpoints, timeouts, and malformed JSON into `status="service_error"` instead of `"Please ask HR"`.

### What I Would Improve Next

- Expand handbook-specific abbreviations parsed dynamically from `Appendix B` (e.g., `WFH` -> `work from home`) to improve retrieval on acronym-heavy queries.
- Add an optional Streamlit or FastAPI web UI on top of `assistant.qa.answer_with_rag()` to display clickable source citations (chapter, section, and PDF page number).

### AI-Use Note

An AI coding assistant was used to help architect the modular Day 2 retrieval pipeline and Day 3 Ollama RAG service, write the Day 1 benchmark harness and pytest tests, and draft documentation. Every benchmark experiment and test run was executed locally, and all reported metrics and test results reflect actual measured outputs.
 ### Snapshots of project
 <img width="1415" height="705" alt="Screenshot 2026-12-07 223803" src="https://github.com/user-attachments/assets/dd45e05d-7dcc-468b-bfd3-1271e3a0c45c" />
<img width="1472" height="713" alt="Screenshot 2026-12-07 223739" src="https://github.com/user-attachments/assets/4fd58855-beb5-4380-a647-2e58418b0440" />
