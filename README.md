

# Corrective RAG Workflow

An Agentic RAG implementation built using LangGraph that improves retrieval quality through document evaluation, query rewriting, web search fallback, and answer reflection.

<img width="1920" height="1200" alt="Screenshot (2343)" src="https://github.com/user-attachments/assets/1896087c-06a2-4eef-9bc7-59d49b57bc76" />
<img width="1920" height="1200" alt="Screenshot (2344)" src="https://github.com/user-attachments/assets/2c6d4093-b38d-481a-b817-d6980ad1548e" />
<img width="1920" height="1200" alt="Screenshot (2345)" src="https://github.com/user-attachments/assets/df9aac83-ca5b-426d-a942-89942e86562b" />
<img width="1920" height="1200" alt="Screenshot (2346)" src="https://github.com/user-attachments/assets/dc186911-dd61-410c-9339-94f05ea5e5db" />
<img width="1920" height="1200" alt="Screenshot (2347)" src="https://github.com/user-attachments/assets/0439e392-36a9-4f28-8454-a9413cb56bc7" />
<img width="1920" height="1200" alt="Screenshot (2348)" src="https://github.com/user-attachments/assets/1b5ef5d8-2755-4e76-b267-329e1a4dd015" />
<img width="1920" height="1200" alt="Screenshot (2349)" src="https://github.com/user-attachments/assets/6160a4fe-ffeb-4359-b8e8-fd552cb9e0fb" />
<img width="1920" height="1200" alt="Screenshot (2350)" src="https://github.com/user-attachments/assets/adc18bc2-417b-4dc1-ad1b-4d66ab95b2db" />

## Key Features

- Persistent thread IDs for conversation continuity.
- Source and page references for document-based answers.
- PDF-based retrieval using FAISS.
- Hybrid retrieval combining dense and sparse search.
- BM25 keyword-based retrieval.
- Reciprocal Rank Fusion (RRF).
- Cross-encoder reranking for improved relevance.
- LLM-based retrieval coverage evaluation.
- Tavily-powered web search fallback.
- Context refinement and answer reflection.
- SQLite-based conversation persistence.

## Available Implementations

| File | Description |
|---|---|
| `corrective_rag.py` | Corrective RAG workflow using FAISS similarity retrieval and sentence filtering. |
| `corrective_rag_v2.py` | Enhanced workflow using hybrid retrieval, BM25, reciprocal rank fusion, and cross-encoder reranking. |
| `streamlit_app.py` | Interactive Streamlit interface using `corrective_rag_v2.py`. |
| `requirements.txt` | Python dependencies. |

## Workflow

### Standard Corrective RAG Workflow

1. Resolve the latest question using recent conversation history.
2. Retrieve PDF chunks using FAISS.
3. Evaluate retrieved chunks.
4. Use PDF evidence when coverage is sufficient.
5. Rewrite the question for web search if PDF evidence is insufficient.
6. Search the web using Tavily.
7. Filter and refine the retrieved evidence.
8. Generate an answer.
9. Reflect on the generated answer.
10. Revise the answer or perform another web search when permitted.
11. Save the conversation turn in SQLite.

### Hybrid Retrieval Workflow

The enhanced implementation improves retrieval quality by combining multiple retrieval techniques.

**Retrieval Pipeline:**

1. Dense semantic retrieval using FAISS.
2. Sparse lexical retrieval using BM25.
3. Reciprocal Rank Fusion (RRF) to combine retrieval results.
4. Cross-encoder reranking to identify the most relevant chunks.
5. LLM-based coverage judgment.
6. Tavily web search fallback when PDF evidence is insufficient.
7. Context reranking and refinement.
8. Answer generation and reflection.

The hybrid PDF retrieval stage collects up to **30 candidate chunks** and retains up to **6 reranked chunks** for the final answer context.

## Requirements

- Python 3.x
- Groq API key
- Tavily API key
- Internet access for model APIs and web search.
- CPU support for Hugging Face embedding and reranking models.
- A PDF file at `Documents/dltd.pdf` for the default setup.

### Main Dependencies

- `langchain-community`
- `langchain-core`
- `langchain-groq`
- `langchain-huggingface`
- `langchain-text-splitters`
- `langgraph`
- `langgraph-checkpoint-sqlite`
- `faiss-cpu`
- `sentence-transformers`
- `rank-bm25`
- `pypdf`
- `streamlit`
- `python-dotenv`
- `pydantic`
- `requests`

## Installation

### 1. Clone the Repository

```bash
git clone <repository-url>
cd corrective-rag
```

### 2. Create a Virtual Environment

**Windows:**

```bash
python -m venv .venv
```

### 3. Activate the Virtual Environment

**Windows:**

```bash
.venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure Environment Variables

Create a `.env` file in the project root directory:

```env
GROQ_API_KEY=your_groq_api_key
TAVILY_API_KEY=your_tavily_api_key
```

### 6. Add Your PDF

Place your PDF document inside the `Documents` directory.

For the default configuration, use:

```text
Documents/
    dltd.pdf
```

## Running the Application

Launch the Streamlit interface:

```bash
streamlit run streamlit_app.py
```

Open the local URL displayed in your terminal to interact with the application.

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| LangGraph | Agentic workflow orchestration |
| LangChain | LLM and retrieval integration |
| FAISS | Dense vector retrieval |
| BM25 | Sparse keyword retrieval |
| Cross-Encoder | Document reranking |
| Groq | LLM inference |
| Tavily | Web search |
| Hugging Face | Embedding and reranking models |
| SQLite | Conversation persistence |
| Streamlit | Interactive user interface |

## Project Goal

The goal of this project is to build a more reliable RAG system that goes beyond traditional similarity-based retrieval.

By combining hybrid retrieval, intelligent document evaluation, web search fallback, and answer reflection, the system aims to improve the relevance, coverage, and reliability of generated responses.
