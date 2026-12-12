# Adaptive / Corrective RAG Workflow

An interactive Retrieval-Augmented Generation (RAG) application that answers questions about PDF documents, decides when the retrieved PDF evidence is sufficient, and falls back to bounded Tavily web searches when it is not.

The project provides both a Streamlit chat interface and a command-line workflow. LangGraph coordinates retrieval, evidence evaluation, web fallback, answer generation, reflection, and conversation memory.

## Features

- Hybrid PDF retrieval with FAISS vector search and BM25
- Reciprocal Rank Fusion and cross-encoder reranking
- LLM-based PDF coverage judgment
- Tavily web search when PDF evidence is insufficient
- Answer generation and reflection with configured limits
- Follow-up question context and SQLite conversation memory
- Streamlit document upload and thread restoration
- Step-by-step workflow output in the CLI and dashboard

## Project structure

```text
adaptive-rag-workflow/
├── streamlit_app.py
├── corrective_rag_v2.py
├── corrective_rag.py
├── correctiveragv3.py
├── basic-rag.ipynb
├── Documents/
│   ├── dltd.pdf
│   ├── book1.pdf
│   ├── book2.pdf
│   └── book3.pdf
├── requirements.txt
└── .gitignore
