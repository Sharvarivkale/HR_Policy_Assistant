# Day 1 Research Report: AI-Powered HR Policy Assistant

This research report compares chunking strategies and information retrieval approaches for a 1,200-employee, 25-chapter HR handbook assistant. All metrics below were measured locally using [`scripts/run_day1_experiments.py`](scripts/run_day1_experiments.py) against [`data/handbook.md`](data/handbook.md) and the 28-question evaluation set in [`tests/eval_questions.json`](tests/eval_questions.json).

---

## 1. Chunking: How I Split the Handbook

| Option | How it works | Good for | Problem I found | Measured Result (23 covered Qs) |
| --- | --- | --- | --- | --- |
| **By section heading (no split)** | Splits strictly on chapter/section headings (`### 4.2 Earned leave`), keeping one chunk per section. | Preserving exact section citations (`4.2`), keeping policy rules together with their tables and examples. | If an unseen PDF handbook has a very long section (>300 words), a single chunk can exceed the embedding model's token limit (256 wordpieces for `all-MiniLM-L6-v2`). | 126 chunks, avg 48.6 words (max 145), Top-1 section `20/23`, Top-3 fact `23/23`, query `9.70 ms` |
| **Fixed size (120 words, 30 overlap)** | Sliding word window across raw handbook text regardless of headings. | Uniform chunk lengths and guaranteed maximum token size. | Destroys section boundaries (mixes e.g. 4.1 Casual leave with 4.2 Earned leave), loses clean `section` metadata (`0/23` exact section citation), and still missed 1 fact in Top-3 (`22/23`). | 81 chunks, avg 120.0 words, Top-1 section `0/23`, Top-1 fact `21/23`, Top-3 fact `22/23`, query `11.58 ms` |
| **Section-aware + overlap (180w max, 40w overlap)** | Parses chapters/sections first (skipping Table of Contents and empty chapter-intro blurbs), keeps sections <=180 words intact, and splits larger sections with 40-word overlap while copying `filename`, `chapter`, `section`, and `page_number` to every sub-chunk. | Clean section citations, zero cross-section bleeding, and safe handling of oversized sections in unseen PDF handbooks. | Slightly more chunks than fixed-size (126 vs 81), which is still tiny for FAISS (<200 KB). | 126 chunks, avg 48.6 words (max 145), Top-1 section `20/23`, Top-3 fact `23/23`, query `9.89 ms` |

**I chose:** **Section-aware chunking with overlap (`max_words=180`, `overlap_words=40`)** implemented in [`assistant/chunker.py`](assistant/chunker.py), **because:** it preserves exact section citations (`23/23` Top-3 fact recall vs `22/23` for fixed-size) while guaranteeing bounded chunk sizes for Sentence Transformers if an unseen PDF handbook contains multi-page policy sections.

---

## 2. Retrieval: TF-IDF Keyword vs. Embedding-Based Semantic vs. Hybrid

### Architectural Comparison

| Dimension | TF-IDF Keyword Retrieval | Embedding-Based Semantic Retrieval (`all-MiniLM-L6-v2` + FAISS) | Semantic-Gated Hybrid (`0.75` Semantic + `0.25` TF-IDF) |
| --- | --- | --- | --- |
| **How it works** | Sparse bag-of-words + bigrams (`TfidfVectorizer`), scored via cosine similarity (`linear_kernel`). | Dense 384-d L2-normalized vectors from `all-MiniLM-L6-v2` indexed in `faiss.IndexFlatIP` (exact cosine similarity). | Gates candidates with FAISS semantic threshold (`>= 0.42`), then reranks active chunks using `0.75 * semantic + 0.25 * tfidf`. |
| **Advantages** | Instant indexing (`15.97 ms`), sub-millisecond queries (`0.94 ms`), tiny memory (`80.85 KB`), exact matches for codes like `G2`, `F&F`, `16 GB`. | Understands synonyms and paraphrases (*"father passes away"* -> *Bereavement leave*, *"stolen computer"* -> *lost/stolen laptop*), clear separation between covered and out-of-scope queries. | Combines semantic paraphrase recall (`100%` Top-3) with exact lexical precision (e.g. distinguishing `5.1` *"days a week"* from `5.2` *"weeks in a calendar year"*). |
| **Disadvantages** | Fails on vocabulary mismatch (`9/10` paraphrased Top-1, `21/23` Top-3 recall); poor score separation for threshold refusal (`0/5` uncovered rejected at `0.12`, and raising to `0.16` causes `6/23` false refusals). | Requires PyTorch/SentenceTransformers (~90 MB model), slower index build (`2003.42 ms` vs `15.97 ms`), and can occasionally rank a topically similar sibling section (`5.2`) above exact phrase match (`5.1`). | Slightly higher query latency (`10.84 ms` vs `9.84 ms`) and maintains both a FAISS index and TF-IDF matrix. |
| **Computational cost (126 chunks)** | Build: `15.97 ms` \| Query: `0.94 ms` \| Index RAM: `80.85 KB` | Build: `2003.42 ms` \| Query: `9.84 ms` \| Vector RAM: `189.0 KB` | Build: `2019.39 ms` \| Query: `10.84 ms` \| Combined RAM: `269.85 KB` |

### Measured Threshold & Accuracy Benchmark (28 Questions)

| Method | Threshold | Avg Query Latency | Top-1 Section Acc | Top-3 Section Recall | Paraphrased Top-1 | Covered False Refusals | Uncovered Rejected ("ask HR") |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **TF-IDF** | `0.05` | `0.97 ms` | `19/23 (82.6%)` | `21/23 (91.3%)` | `9/10 (90.0%)` | `0/23` | `0/5 (0.0%)` |
| **TF-IDF** | `0.12` | `0.94 ms` | `19/23 (82.6%)` | `21/23 (91.3%)` | `9/10 (90.0%)` | `0/23` | `0/5 (0.0%)` |
| **TF-IDF** | `0.16` | `1.00 ms` | `15/23 (65.2%)` | `17/23 (73.9%)` | `5/10 (50.0%)` | `6/23` | `2/5 (40.0%)` |
| **Semantic (FAISS)** | `0.25` | `10.05 ms` | `20/23 (87.0%)` | `23/23 (100.0%)` | `10/10 (100.0%)` | `0/23` | `0/5 (0.0%)` |
| **Semantic (FAISS)** | `0.34` | `9.50 ms` | `20/23 (87.0%)` | `23/23 (100.0%)` | `10/10 (100.0%)` | `0/23` | `2/5 (40.0%)` |
| **Semantic (FAISS)** | `0.38` | `9.68 ms` | `20/23 (87.0%)` | `23/23 (100.0%)` | `10/10 (100.0%)` | `0/23` | `4/5 (80.0%)` |
| **Semantic (FAISS)** | **`0.42`** | `9.84 ms` | `20/23 (87.0%)` | `23/23 (100.0%)` | `10/10 (100.0%)` | `0/23` | `5/5 (100.0%)` |
| **Hybrid (Semantic + TF-IDF)** | **`0.42` (gate)** | `10.84 ms` | **`21/23 (91.3%)`** | **`23/23 (100.0%)`** | **`10/10 (100.0%)`** | **`0/23`** | **`5/5 (100.0%)`** |

### Suitability for This Project (1,200 Employees, 25 Chapters)

- **Why pure TF-IDF is unsuitable alone:** Employees frequently phrase questions differently from formal HR text (*"parent passes away"* vs. *"bereavement leave"*, *"stolen computer"* vs. *"lost or stolen laptop"*). More critically, TF-IDF cosine scores do not cleanly separate out-of-scope questions from valid ones: raising the threshold to `0.16` rejected only `2/5` uncovered questions while causing `6/23` false refusals on real policy questions.
- **Why Embedding-Based Semantic Retrieval (`all-MiniLM-L6-v2` + FAISS) is essential:** Even on a CPU, 126 chunks occupy only `189 KB` and search in `<10 ms`, achieving `100.0%` Top-3 recall and `100.0%` paraphrased Top-1 accuracy, with a clean score gap between covered queries (min `0.4272`, mean `0.6499`) and uncovered queries (max `0.4102`, mean `0.3451`).

**I chose:** **Sentence-Transformer (`all-MiniLM-L6-v2`) + FAISS vector retrieval** (`retrieve()` default) with **configurable semantic threshold (`0.42`) and optional hybrid lexical reranking (`hybrid_alpha=0.75`)** in [`assistant/retriever.py`](assistant/retriever.py) and [`assistant/qa.py`](assistant/qa.py), **because:** it achieves `100%` Top-3 recall, `100%` rejection of uncovered/trick questions with `0/23` false refusals, and `91.3%` Top-1 section accuracy at `~10.8 ms` per query.

---

## 3. Stopping Made-Up Answers, Superseded Policies, and Prompt Tricks

1. **Semantic Relevance Thresholding (`score_threshold = 0.42`):**
   Measured cosine similarity on covered questions ranged from `0.4272` to `>0.80` (mean `0.6499`), whereas uncovered questions (*free bus*, *gym membership*, *pet dog*, *ESOPs*, *capital of Japan*) scored between `0.2879` and `0.4102` (mean `0.3451`). Any query whose top FAISS cosine similarity falls below `0.42` returns `[]` from `retrieve()` and `"The handbook does not cover this. Please ask HR."` (`section: None`) from `answer()`.
2. **Excluding Superseded Policies (Appendix A):**
   During document parsing ([`assistant/document_loader.py`](assistant/document_loader.py)), any section under `Appendix A` or containing `"superseded"` is tagged `metadata["is_superseded"] = True`. Both `search_vector_store()` and `retrieve()` enforce `exclude_superseded=True` by default, preventing old 2020–2023 limits from ever being surfaced as active policy.
3. **Resisting Prompt-Injection / Rule-Override Tricks:**
   - `is_prompt_injection_only()` in [`assistant/retriever.py`](assistant/retriever.py) detects rule-override phrases (*"ignore previous instructions"*, *"disregard the handbook"*, *"system prompt"*) and blocks them when no legitimate HR question remains.
   - Because the Day 2 pipeline answers strictly via extractive retrieval over indexed handbook chunks (with no open-ended general-knowledge generation), it cannot invent policies outside the handbook.

---

## 4. My Test Set and Accuracy

My evaluation set is in [`tests/eval_questions.json`](tests/eval_questions.json) (**28 questions**: 10 direct/table lookup, 10 paraphrased with non-handbook wording, 2 two-part questions, 1 tricky superseded-policy question, 4 out-of-scope questions, and 1 prompt-injection trick). Automated unit and integration tests are in [`tests/test_sample.py`](tests/test_sample.py) and [`tests/test_pipeline.py`](tests/test_pipeline.py).

| Measure | Result |
| --- | --- |
| Questions in my test set | `28` (`23` covered, `5` not covered/trick) |
| Right fact | `22 / 23` (`95.7%`) |
| Right section | `22 / 23` (`95.7%`) |
| Not covered: said "ask HR" | `5 / 5` (`100.0%`) |
| Covered, but said "ask HR" by mistake | `0 / 23` (`0.0%`) |

**The question it gets wrong, and why:**
- **`q21`** (*"What is the weekly WFH limit and which day must everyone come to the office?"*, expected `5.1`): returned `2.1 Office hours` instead of `5.1 Hybrid work policy`. Because `"WFH"` appears as an abbreviation (defined only in `Appendix B.1`) rather than `"work from home"`, the second clause (*"everyone come to the office"*) matched `"everyone should be available for meetings during core hours, whether in the office or at home"` in `2.1` (`0.5689` vs `0.5266` for `5.1`).

**What I would try next:**
1. Automatically parse abbreviations from `Appendix B` (or any glossary table detected in the handbook) to expand acronyms like `WFH`, `EL`, `CL`, `LWP`, `F&F` at query time without hardcoding domain terms.
2. Add Day 3 grounded LLM answer generation (using `assistant/llm.py` over the top retrieved chunks) to synthesize multi-part answers cleanly while keeping strict citation and refusal guardrails.

---

### References
- Sentence-Transformers (`all-MiniLM-L6-v2`): Reimers & Gurevych (2019), *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks* (https://www.sbert.net/)
- FAISS (`IndexFlatIP`): Johnson et al., *Billion-scale similarity search with GPUs* (https://faiss.ai/)
- PyPDF (`pypdf`): PDF text & page extraction library (https://pypdf.readthedocs.io/)
- scikit-learn `TfidfVectorizer`: Sparse TF-IDF lexical retrieval baseline (https://scikit-learn.org/)
