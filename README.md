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
│   ├── qa.py                # Mandatory starter-pack contract (`handbook_path`, `load_handbook`, `answer`, `answer_with_sources`)
│   ├── llm.py               # Modular Ollama / OpenAI-compatible LLM service, prompt builder & typed error classes
│   ├── rag.py               # Complete Day 3 RAG pipeline (threshold validation, metadata context, verified sources)
│   ├── document_loader.py   # PyPDF & Markdown loading + chapter/section/page extraction
│   ├── chunker.py           # Fixed-size, section-level, and section-aware overlapping chunkers
│   ├── embeddings.py        # Sentence-Transformer (`all-MiniLM-L6-v2`) embedding generation
│   ├── vector_store.py      # FAISS `IndexFlatIP` persistence and cosine similarity search
│   ├── tfidf_retriever.py   # TF-IDF sparse baseline retriever (Day 1 comparison & hybrid scoring)
│   ├── retriever.py         # End-to-end semantic/hybrid retrieval with threshold & injection guards
│   └── pdf_utils.py         # Helper to render Markdown handbooks to multi-page PDFs for testing
├── data/
│   ├── generate.py          # Starter-pack per-student handbook generator
│   ├── handbook.md          # Generated handbook (untouched)
│   └── sample_qa.json       # Generated sample QA checks (untouched)
├── scripts/
│   └── run_day1_experiments.py  # Reproducible Day 1 benchmark script for RESEARCH.md
├── tests/
│   ├── test_sample.py       # Official starter-pack sample tests
│   ├── test_pipeline.py     # Day 2 unit & integration tests (PDF, chunking, FAISS, metadata, unknowns)
│   ├── test_rag.py          # Day 3 unit & integration RAG tests (mocked Ollama, thresholds, sources, failures)
│   └── eval_questions.json  # 28-question evaluation set for RESEARCH.md
├── .env.example             # Sample environment configuration for Ollama / OpenAI-compatible endpoints
├── RESEARCH.md              # Day 1 research findings and measured benchmark tables
├── pytest.ini               # Pytest configuration for Windows FAISS compatibility
└── requirements.txt         # Python dependencies
```

### Day 3 RAG Architecture & Workflow

1. **Question Validation (`assistant/rag.py`):** Empty, whitespace-only, `None`, or pure prompt-injection queries are caught early and return `"Please ask HR"` (`section: None`, `sources: []`) without calling embeddings or Ollama.
2. **Semantic-Gated Hybrid Retrieval (`assistant/retriever.py` & `assistant/rag.py`):** Uses the Day 2 `HandbookRetriever` (`all-MiniLM-L6-v2` + FAISS `IndexFlatIP` + TF-IDF reranking) with configurable `score_threshold` (`0.42` default, `RAG_SCORE_THRESHOLD`) and `exclude_superseded=True` (blocking Appendix A). Two-part `"and"` questions retrieve chunks for both clauses while preserving the first clause's section as primary.
3. **Relevance Gate:** If no chunk clears `score_threshold`, the pipeline stops before calling Ollama and returns `"Please ask HR"` (`section: None`).
4. **Metadata Context & Grounded Prompt (`assistant/llm.py`):** Retrieved chunks are formatted with `Chapter`, `Section`, `Page`, and `Policy Text`. The `SYSTEM_PROMPT` instructs the model to answer exclusively from the provided context, preserve all numeric limits/conditions/exceptions, resist untrusted prompt overrides, and return exact `"Please ask HR"` if evidence is insufficient.
5. **Ollama / OpenAI-Compatible API Call (`assistant/llm.py`):** `OllamaLLMService` calls `POST /chat/completions` on `LLM_BASE_URL` (default `http://localhost:11434/v1`, model `llama3.2`) and raises typed errors (`LLMServiceUnavailableError`, `LLMTimeoutError`, `LLMMalformedResponseError`) on technical failures—never disguising them as `"Please ask HR"`.
6. **Post-Processing & Verified Citations (`assistant/rag.py`):** Model refusals are normalized to `"Please ask HR"` with `section=None`; valid answers attach `SourceReference` objects (`chapter`, `section`, `section_id`, `page_number`, `page_numbers`, `filename`, `score`) strictly from `RetrievalResult.metadata`.

### Ollama Setup & Windows + VS Code Execution Commands

1. **Open the folder in VS Code** (`File -> Open Folder... -> AZ4C-CAMPUS-L4-hr-assistant-starter`).
2. **Create and activate a Python 3.10+ virtual environment** in the VS Code PowerShell terminal:
   ```powershell
   py -3 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
   *(If PowerShell blocks script execution, run `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned` once, or invoke `.venv\Scripts\python.exe` directly.)*
3. **Select the interpreter in VS Code**: `Ctrl+Shift+P` -> `Python: Select Interpreter` -> choose `.venv\Scripts\python.exe`.
4. **Install dependencies**:
   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```
5. **Install and start Ollama (for live Day 3 LLM answers)**:
   ```powershell
   # Install Ollama for Windows (if not already installed)
   winget install Ollama.Ollama

   # Pull Llama 3.2 (once) and ensure the Ollama server is running
   ollama pull llama3.2
   ollama serve
   ```
6. **Configure environment variables (PowerShell)**:
   ```powershell
   $env:LLM_BASE_URL = "http://localhost:11434/v1"
   $env:LLM_MODEL = "llama3.2"
   $env:RAG_SCORE_THRESHOLD = "0.42"
   ```
   *(See [.env.example](.env.example) for all supported variables.)*
7. **Run the full test suite (runs without needing a live Ollama daemon via mocks in `tests/test_rag.py`)**:
   ```powershell
   python -m pytest -v
   ```
8. **Query the Day 3 RAG pipeline directly in PowerShell** (works on `.pdf` or `.md` handbooks):
   ```powershell
   python -c "from assistant.qa import answer, answer_with_sources; print(answer('How many casual leaves do I get in a year?')); print(answer_with_sources('Can I take earned leave during probation?').to_dict())"
   ```
9. **Run the Day 1 research benchmark**:
   ```powershell
   python scripts/run_day1_experiments.py
   ```

### What Was Hard and How I Solved It

- **Extracting clean structure & page numbers from PDFs:** Plain PDF text lacks `#`/`##`/`###` Markdown markers, and numbered steps inside sections (e.g. `1. Open the HR portal...`) look similar to chapter headings (`1. Introduction`). I built a heading classifier in `assistant/document_loader.py` that skips Table of Contents blocks, distinguishes chapter titles from numbered list sentences, filters out bare chapter-intro blurbs, tracks per-line PDF page numbers across section splits, and tags Appendix A as `is_superseded=True`.
- **Stopping out-of-scope guesses without false refusals:** Pure TF-IDF could not cleanly separate covered from uncovered questions (`0/5` rejected at threshold `0.12`; `6/23` false refusals at `0.16`). Measuring Sentence-Transformer cosine scores across the 28-question set revealed a clear margin between covered questions (min `0.4272`, mean `0.6499`) and uncovered questions (max `0.4102`, mean `0.3451`), allowing `score_threshold = 0.42` to reject `5/5` uncovered/trick questions with `0/23` false refusals.
- **Disambiguating closely related sections:** Pure semantic search ranked `5.2 Working fully remotely for a time` slightly above `5.1 Hybrid work policy` for *"How many days a week can I work from home?"*. Combining the `0.42` semantic gate with hybrid lexical reranking (`0.75 * semantic + 0.25 * tfidf`) improved Top-1 section accuracy from `20/23` (`87.0%`) to `21/23` (`91.3%`) in retrieval and `22/23` (`95.7%`) end-to-end.
- **Separating technical LLM errors from `"Please ask HR"` while keeping starter-pack tests compatible:** In Day 3, `assistant/llm.py` classifies timeouts (`LLMTimeoutError`), unreachable/HTTP errors (`LLMServiceUnavailableError`), and broken JSON payloads (`LLMMalformedResponseError`) separately from insufficient-context refusals (`"Please ask HR"`). `answer_with_rag()` strictly propagates LLM errors without masking them. Inside `qa.answer()`, explicit LLM configs (`LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY`, or `RAG_REQUIRE_LLM=1`) also strictly propagate errors, while unconfigured local runs gracefully fall back to Day 2 extractive QA if optional local Ollama is not started.
- **Preventing hallucinated citations:** `RAGResponse.section` and `RAGResponse.sources` are populated exclusively from `RetrievalResult.chunk.metadata` (`chapter`, `section`, `section_id`, `page_number`, `page_numbers`, `filename`) rather than parsing LLM output text.
- **Windows `faiss-cpu` + `pytest` FD capture collision:** On Python 3.13 Windows, pytest's default `--capture=fd` file-descriptor redirection triggered `0xc0000008` when loading `_swigfaiss` during test collection. Setting `addopts = --capture=sys` in `pytest.ini` resolves it cleanly so `python -m pytest` passes without extra flags.

### What I Would Improve Next

- Expand handbook-specific abbreviations parsed dynamically from `Appendix B` (e.g., `WFH` -> `work from home`) to fix the one remaining miss (`q21`).
- Add a lightweight CLI or Streamlit UI displaying the generated answer alongside clickable chapter/section/page source badges.

### AI-Use Note

An AI coding assistant was used to help architect the modular Day 2 retrieval and Day 3 Ollama RAG pipelines, write the Day 1 benchmark harness and pytest tests, and draft documentation. Every benchmark experiment and test run was executed locally, and all reported metrics in `RESEARCH.md` and test results reflect actual measured outputs.
