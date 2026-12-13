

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

# 🔍 Corrective RAG – Agentic PDF Question Answering System

An **Agentic Corrective Retrieval-Augmented Generation (RAG)** system built using **LangGraph** that enables users to interact with PDF documents through an intelligent conversational interface.

Unlike traditional RAG systems, this project introduces retrieval evaluation, corrective retrieval, hybrid search, cross-encoder reranking, web search fallback, and answer reflection to improve response relevance and reliability.

Upload your documents, ask questions, explore contextual follow-ups, and receive AI-generated answers with supporting document references and page numbers.

---

## ✨ Features

### 📄 1. PDF Document Ingestion
- Upload PDF documents directly through the Streamlit interface.
- Extract and index document content for retrieval.
- Support querying uploaded documents.
- Maintain a list of active documents.
- Option to use a default PDF for testing.

### 🧠 2. Agentic Corrective RAG
- Built using LangGraph for orchestrating the retrieval and reasoning workflow.
- Evaluates retrieved context using LLM-based coverage judgment.
- Determines whether retrieved information is sufficient to answer a query.
- Automatically triggers corrective retrieval when context is insufficient.
- Generates context-grounded responses.

### 🔎 3. Advanced Retrieval Pipeline
- Hybrid retrieval combining semantic vector search and BM25.
- Reciprocal Rank Fusion (RRF) to combine retrieval results.
- Cross-encoder reranking for improved relevance.
- Context refinement to retain the most useful document chunks.

### 🌐 4. Web Search Fallback
- Rewrites queries when document retrieval is insufficient.
- Performs web search to acquire additional information.
- Combines document and web search context.
- Reranks the combined context before answer generation.

### 🪞 5. Answer Reflection
- Evaluates generated answers against the available context.
- Checks whether responses are adequately supported.
- Uses reflection to improve answer reliability and grounding.

### 💬 6. Persistent Conversational Memory
- Maintains conversation history across interactions.
- Supports contextual follow-up questions.
- Uses persistent thread IDs to resume previous conversations.
- SQLite-based conversation persistence.

### 📚 7. Source Attribution
- Displays the sources used to generate responses.
- Provides document references and page numbers.
- Helps users verify answers against the original documents.

---

## ⚙️ How It Works

The system implements an Agentic Corrective RAG pipeline using LangGraph.

The workflow combines contextual retrieval, hybrid search, relevance evaluation, corrective retrieval, and answer reflection.

### Architecture

```mermaid
flowchart TD
    A([START]) --> B[Contextualize Query]
    B --> C[Hybrid Retrieve PDF]
    C --> D[Reciprocal Rank Fusion]
    D --> E[Cross-Encoder Reranking]
    E --> F[LLM Coverage Judgment]

    F -->|Sufficient| G[Rerank Combined Context]
    F -->|Insufficient| H[Rewrite Query + Web Search]

    H --> G

    G --> I[Generate Answer]
    I --> J[Reflect on Answer]
    J --> K[Save Assistant Turn]
    K --> L([END])

    style A fill:#198754,color:#fff
    style L fill:#198754,color:#fff
    style F fill:#d97706,color:#fff
    style J fill:#2563eb,color:#fff
```

### Workflow Breakdown

| Step | Component | Description |
|---|---|---|
| 1 | Contextualization | Resolves the user's query using conversation history. |
| 2 | Hybrid Retrieval | Retrieves relevant PDF chunks using semantic search and BM25. |
| 3 | Reciprocal Rank Fusion | Combines results from multiple retrieval methods. |
| 4 | Cross-Encoder Reranking | Reorders retrieved chunks based on relevance. |
| 5 | LLM Coverage Judgment | Evaluates whether retrieved context sufficiently answers the query. |
| 6 | Corrective Retrieval | If context is insufficient, rewrites the query and performs web search. |
| 7 | Combined Context Reranking | Reranks the combined PDF and web search context. |
| 8 | Answer Generation | Generates an answer using the refined context. |
| 9 | Reflection | Evaluates the generated answer for correctness and grounding. |
| 10 | Conversation Persistence | Saves the assistant turn for future follow-up interactions. |

---

## 🖥️ Application Preview

### 1. Main Interface

Upload PDF documents, manage active documents, and interact with the chatbot.

![Corrective RAG Main Interface](screenshots/main-interface.png)

### 2. Agentic RAG Execution

Observe the workflow execution, including retrieval progress, context evaluation, and answer generation.

![Corrective RAG Workflow](screenshots/workflow-execution.png)

### 3. Generated Answers and Sources

Receive contextual answers with supporting document references and page numbers.

![Corrective RAG Response](screenshots/generated-response.png)

*Note: Add your actual screenshots to a `screenshots` folder and update the image filenames if necessary.*

---

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Frontend | Streamlit |
| Agentic Workflow | LangGraph |
| LLM Orchestration | LangChain |
| Retrieval | Vector Search, BM25 |
| Ranking | Reciprocal Rank Fusion, Cross-Encoder |
| Memory | SQLite |
| Document Processing | PDF Loaders and Text Splitters |
| AI | Large Language Models |

---

## 🧪 Example Interaction

The following example demonstrates how the chatbot handles document-related questions and contextual follow-ups.

**User:**
> What's the document about?

**System:**

The document is a fictional Northstar Robotics handbook that serves as the operations, support, and product knowledge base for the company.

It contains:

- Overview of customer sites and robot fleets.
- Deployment readiness and support policies.
- Troubleshooting procedures and error codes.
- Data privacy and system integration information.
- Change logs and document-control information.

The system also provides supporting document references and page numbers.

**Follow-up Question:**

> Name one policy.

**System:**

One of the policies is the **Support Policy and Service Levels**.

The system understands the follow-up using conversational memory rather than treating it as an entirely independent question.

---

## 📂 Project Structure

A simplified representation of the project structure:

```text
corrective-rag/
│
├── streamlit_app.py
├── corrective_rag.py
├── corrective_rag_v2.py
│
├── requirements.txt
├── .env
├── .gitignore
│
├── screenshots/
│   ├── main-interface.png
│   ├── workflow-execution.png
│   └── generated-response.png
│
└── README.md
```

*Update the structure according to the actual files in your repository.*

---

## 🚀 Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/TELIBO/corrective-rag.git

cd corrective-rag
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment:

**Windows**

```bash
venv\Scripts\activate
```

**Linux / macOS**

```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root.

Add the API credentials required by your configured LLM, embedding, and web search providers.

```env
LLM_API_KEY=your_api_key
```

*Use the exact environment variable names expected by your implementation.*

### 5. Run the Application

```bash
streamlit run streamlit_app.py
```

Open the application in your browser:

```text
http://localhost:8501
```

---

## 🔮 Future Enhancements

- Multi-format document ingestion.
- Improved multi-document retrieval.
- Advanced query decomposition.
- Retrieval evaluation and observability.
- Document-level metadata filtering.
- Better source verification.
- Cloud deployment and scalable infrastructure.
- Enhanced conversational memory management.

---

## 👨‍💻 Author

### Sanjay Sajnani

Software Engineer | Agentic AI | Cloud Computing

Passionate about building intelligent applications, exploring Agentic AI architectures, and developing practical solutions using emerging technologies.

- **GitHub:** [TELIBO](https://github.com/TELIBO)
- **LinkedIn:** [Connect with me](YOUR_LINKEDIN_URL)
- **LeetCode:** [TELIBO](https://leetcode.com/TELIBO/)

---

<p align="center">
  <b>Making Retrieval-Augmented Generation more intelligent, contextual, and reliable.</b>
</p>

<p align="center">
  ⭐ If you find this project interesting, consider giving it a star!
</p>
