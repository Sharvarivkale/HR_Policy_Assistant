# HR Policy Assistant – AI-Powered RAG System

An intelligent HR handbook question-answering system built using **Retrieval-Augmented Generation (RAG)**. The application retrieves relevant information from HR policy documents and generates accurate, context-aware answers with chapter and section references.

## 🚀 Project Links

- **Live Project:** [Try the Live Demo](ADD_YOUR_LIVE_LINK)
- **Project Presentation:** [View PPT](https://docs.google.com/presentation/d/1rUXFAadx-pEbKIXfQ-xzAML5j_1TC9AN/edit?usp=drive_link)
- **GitHub Repository:** [HR Policy Assistant](https://github.com/Sharvarivkale/HR_Policy_Assistant)

## 📌 About the Project

The project is designed for Tarangini Softworks, a fictional company with 1,200 employees and a large HR handbook containing 25 chapters, more than 100 sections, tables, and appendices.

Employees often need information about leave policies, work-from-home rules, travel allowances, and other company policies. Finding this information manually can be time-consuming.

To solve this problem, I developed an AI-powered HR assistant that allows employees to ask questions in natural language and receive answers directly from the employee handbook.

### Main Objectives

- Provide answers based only on the HR handbook.
- Retrieve relevant information using semantic and keyword-based search.
- Generate answers with chapter and section references.
- Avoid incorrect or fabricated information.
- Return **"Please ask HR"** when the required information is not available in the handbook.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Ollama (Llama 3.2) | Local LLM integration |
| Sentence Transformers | Text embedding generation |
| all-MiniLM-L6-v2 | Embedding model |
| FAISS | Vector storage and similarity search |
| TF-IDF | Keyword-based retrieval |
| NumPy | Numerical operations |
| PyPDF | PDF document processing |
| HTML, CSS, JavaScript | Frontend development |
| Pytest | Testing |
| Git & GitHub | Version control |

## 🧠 How the System Works

The application follows a Retrieval-Augmented Generation architecture.

1. **Document Loading:** Loads HR handbook documents in PDF or Markdown format.
2. **Text Extraction:** Extracts chapters, sections, page numbers, and document metadata.
3. **Chunking:** Divides the handbook into smaller meaningful text chunks.
4. **Embedding Generation:** Converts text chunks into 384-dimensional numerical vectors using Sentence Transformers.
5. **Vector Storage:** Stores embeddings in FAISS for efficient similarity search.
6. **Question Processing:** Converts the employee's question into an embedding.
7. **Hybrid Retrieval:** Combines semantic search and TF-IDF keyword retrieval to find relevant sections.
8. **Relevance Checking:** Checks the similarity score before generating an answer.
9. **LLM Integration:** Sends the retrieved context to Ollama for answer generation.
10. **Response Generation:** Returns the answer along with the relevant chapter and section.

### RAG Architecture
<img width="1536" height="1024" alt="HR Policy Assistant RAG Architecture" src="https://github.com/user-attachments/assets/784e025e-7fb4-4673-af3f-1f260e890fe9" />

## 📂 Project Structure

```text
HR_Policy_Assistant/
│
├── assistant/
│   ├── __init__.py
│   ├── qa.py
│   ├── llm.py
│   ├── rag.py
│   ├── document_loader.py
│   ├── chunker.py
│   ├── embeddings.py
│   ├── vector_store.py
│   ├── tfidf_retriever.py
│   ├── retriever.py
│   └── pdf_utils.py
│
├── data/
│   ├── generate.py
│   ├── handbook.md
│   └── sample_qa.json
│
├── scripts/
│   └── run_day1_experiments.py
│
├── tests/
│   ├── test_sample.py
│   ├── test_pipeline.py
│   ├── test_rag.py
│   └── eval_questions.json
│
├── .env.example
├── RESEARCH.md
├── pytest.ini
├── requirements.txt
├── app.py
└── README.md
```

## 📅 Development Process

### Day 1 – Research and Experiments

- Studied different RAG approaches and document retrieval techniques.
- Implemented fixed-size, section-level, and section-aware chunking.
- Compared TF-IDF and semantic retrieval.
- Experimented with Sentence Transformers and FAISS.
- Created a 28-question evaluation dataset.
- Compared retrieval performance using different approaches.

### Day 2 – Document Processing and Retrieval Pipeline

- Implemented PDF and Markdown document loading.
- Extracted chapter, section, and page information.
- Developed multiple chunking strategies.
- Generated embeddings using Sentence Transformers.
- Integrated FAISS for vector similarity search.
- Implemented TF-IDF retrieval.
- Added metadata handling and automated tests.

### Day 3 – RAG and Ollama Integration

- Integrated Ollama with the Llama 3.2 model.
- Developed the complete RAG pipeline.
- Implemented semantic and hybrid retrieval.
- Added similarity threshold validation.
- Implemented prompt-injection protection.
- Added support for multi-part questions.
- Integrated source attribution using document metadata.
- Added error handling for LLM failures and timeouts.
- Tested the complete question-answering workflow.

## 🔍 Retrieval Approach

I implemented a hybrid retrieval strategy to improve the accuracy of retrieving relevant HR policies.

**1. Semantic Search**

Uses Sentence Transformers (`all-MiniLM-L6-v2`) to understand the meaning of questions and document chunks.

**2. TF-IDF Search**

Identifies important keywords, policy names, section numbers, and numerical information.

**3. Hybrid Retrieval**

Combines semantic and lexical scores using the following formula:

```python
final_score = (
    0.75 * semantic_score +
    0.25 * tfidf_score
)
```

A similarity threshold of `0.42` is used to filter irrelevant questions before sending context to the LLM.

## 📊 Evaluation Results

I evaluated the retrieval pipeline using 28 questions covering relevant, differently phrased, uncovered, and tricky questions.

| Metric | Result |
|---|---:|
| Total Evaluation Questions | 28 |
| Covered Questions | 23 |
| Uncovered / Trick Questions | 5 |
| Semantic Retrieval Accuracy | 87.0% |
| Hybrid Retrieval Accuracy | 91.3% |
| End-to-End Accuracy | 95.7% |
| Uncovered Questions Rejected | 5/5 |
| False Refusals | 0/23 |

These results are based on my local evaluation experiments.

## 🛡️ Reliability and Error Handling

Since HR policy information must be accurate, I added several checks to make the system more reliable.

- Answers are generated using retrieved handbook context.
- Questions with insufficient relevant information are rejected.
- Outdated policies from Appendix A are excluded.
- Chapter and section references are obtained from document metadata.
- Prompt-injection attempts are handled using guardrails.
- Multi-part questions are handled by retrieving relevant context for both parts.
- Ollama connection failures and timeouts are handled separately.
- The system does not treat technical errors as missing handbook information.

**Example response when information is unavailable:**

```json
{
    "answer": "The handbook does not cover this. Please ask HR.",
    "section": null
}
```

## 🧪 Testing

Used Pytest to test different components of the application.

Test cases include:

- Direct HR policy questions.
- Questions with different wording.
- Questions about missing information.
- Irrelevant questions.
- Empty input.
- Prompt-injection attempts.
- PDF and Markdown processing.
- Text chunking and metadata extraction.
- FAISS similarity search.
- Correct chapter and section references.
- Ollama failures and timeout handling.
- Fallback response validation.

Run the tests using:

```bash
python -m pytest -v
```

Run individual test files:

```bash
python -m pytest tests/test_pipeline.py -v

python -m pytest tests/test_rag.py -v
```

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Sharvarivkale/HR_Policy_Assistant.git

cd HR_Policy_Assistant
```

### 2. Create a Virtual Environment

```powershell
py -3 -m venv .venv

.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip

pip install -r requirements.txt
```

### 4. Generate Handbook Data

```bash
python data/generate.py --me your.email@example.com
```

### 5. Install Ollama

Download Ollama from https://ollama.com/

Pull the Llama 3.2 model:

```bash
ollama pull llama3.2
```

Start the Ollama service if required:

```bash
ollama serve
```

### 6. Configure Environment Variables

Create a `.env` file using `.env.example` and configure:

```env
LLM_BASE_URL=http://localhost:11434/v1
LLM_MODEL=llama3.2
LLM_API_KEY=ollama
RAG_SCORE_THRESHOLD=0.42
LLM_TIMEOUT=60
```

### 7. Run the Application

```bash
python app.py
```

Open the application in your browser:

```text
http://127.0.0.1:8000
```

### 8. Run Retrieval Experiments

```bash
python scripts/run_day1_experiments.py
```

## 💡 Challenges Faced and Solutions

**1. Extracting PDF Structure**

Extracting chapter names, section headings, and page numbers from PDF documents was challenging because numbered lists could be confused with actual headings.

I implemented heading classification and metadata extraction to identify the correct document structure.

**2. Handling Uncovered Questions**

TF-IDF alone was not sufficient to distinguish covered and uncovered questions.

I evaluated semantic similarity scores and selected a threshold of 0.42 to improve rejection of unsupported questions.

**3. Retrieving the Correct Section**

Some HR policies had similar meanings, which sometimes caused incorrect section retrieval.

I combined semantic search with TF-IDF reranking to improve section-level accuracy.

**4. FAISS Compatibility on Windows**

I faced a pytest file-descriptor capture issue while loading FAISS.

I resolved it by configuring `--capture=sys` in `pytest.ini`.

**5. Handling LLM Failures**

I implemented separate error handling for unavailable Ollama services, request timeouts, and invalid responses so that technical failures would not be confused with missing policy information.

## 🔮 Future Improvements

- Add clickable source references with page numbers.
- Improve retrieval using advanced reranking techniques.
- Add conversation history for follow-up questions.
- Support additional document formats.
- Add employee authentication and role-based access.
- Deploy the application to a cloud platform.

## 🤖 AI Usage Note

I used AI coding assistants during development to understand RAG concepts, improve the project architecture, assist with debugging, develop test cases, and prepare documentation.

I reviewed the implementation, executed the experiments and tests locally, and verified the reported evaluation results.

## 👩‍💻 Author

**Sharvari Vijay Kale**

Information Technology Engineering | 2027 Graduate

- GitHub: [Sharvarivkale](https://github.com/Sharvarivkale)
- LinkedIn: [Sharvari Kale](https://www.linkedin.com/in/sharvari-kale-6459232a9/)

---

<img width="1415" height="705" alt="Screenshot 2026-12-07 223803" src="https://github.com/user-attachments/assets/30969d71-53a9-47b8-b5bf-41d649fa4a58" />
<img width="1472" height="713" alt="Screenshot 2026-12-07 223739" src="https://github.com/user-attachments/assets/d14de932-8d83-4ceb-a884-5298d8ab822d" />


⭐ If you find this project interesting, feel free to star the repository!
