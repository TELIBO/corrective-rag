import argparse
import math
import os
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Annotated, List, TypedDict

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import END, START, StateGraph
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph.message import add_messages
from pydantic import BaseModel
from sentence_transformers import CrossEncoder


class BM25Okapi:
    """Small dependency-free BM25 implementation for local document ranking."""

    def __init__(self, corpus: List[List[str]], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.corpus = corpus
        self.document_count = len(corpus)
        self.average_document_length = (
            sum(len(document) for document in corpus) / self.document_count
            if self.document_count
            else 0.0
        )
        self.term_frequencies = [Counter(document) for document in corpus]
        document_frequencies = Counter(
            term for document in self.term_frequencies for term in document
        )
        self.inverse_document_frequencies = {
            term: math.log(1 + (self.document_count - frequency + 0.5) / (frequency + 0.5))
            for term, frequency in document_frequencies.items()
        }

    def get_scores(self, query: List[str]) -> List[float]:
        scores = []
        for document, frequencies in zip(self.corpus, self.term_frequencies):
            length = len(document)
            length_ratio = (
                length / self.average_document_length
                if self.average_document_length
                else 0.0
            )
            score = 0.0
            for term in query:
                term_frequency = frequencies.get(term, 0)
                if not term_frequency:
                    continue
                numerator = term_frequency * (self.k1 + 1)
                denominator = term_frequency + self.k1 * (1 - self.b + self.b * length_ratio)
                score += self.inverse_document_frequencies.get(term, 0.0) * numerator / denominator
            scores.append(score)
        return scores


SCRIPT_DIR = Path(__file__).resolve().parent
PDF_PATH = SCRIPT_DIR / "Documents" / "dltd.pdf"
MEMORY_DIR = Path.home() / ".adaptive-rag-workflow"
MEMORY_DB_PATH = MEMORY_DIR / "conversation_memory.sqlite"
HYBRID_CANDIDATE_COUNT = 30
RERANKED_CONTEXT_COUNT = 6
RRF_K = 60
MAX_WEB_SEARCHES = 2
MAX_GENERATION_ATTEMPTS = 2
MAX_GRAPH_STEPS = 16
MAX_HISTORY_MESSAGES = 8

WORKFLOW_DIAGRAM = r"""
START -> Contextualize -> Hybrid retrieve PDF
                       -> Reciprocal rank fusion
                       -> Rerank with cross-encoder
                       -> LLM coverage judgment
                              |
                  +-----------+-----------+
                  |                       |
             Sufficient              Insufficient
                  |                       |
                  |                  Rewrite + web search
                  +-----------+-----------+
                              |
                         Rerank combined context
                              |
                         Generate -> Reflect
                              |
                         Save assistant turn -> END
"""


class State(TypedDict):
    question: str
    search_question: str
    messages: Annotated[List[AnyMessage], add_messages]
    docs: List[Document]
    good_docs: List[Document]
    rrf_scores: dict[str, float]
    rerank_details: List[dict]
    verdict: str
    reason: str
    strips: List[str]
    kept_strips: List[str]
    refined_context: str
    web_query: str
    web_docs: List[Document]
    web_search_count: int
    answer: str
    generation_attempts: int
    reflection_ok: bool
    reflection_feedback: str
    needs_more_evidence: bool


class CoverageJudgment(BaseModel):
    sufficient: bool
    needs_more_evidence: bool
    feedback: str


class WebQuery(BaseModel):
    query: str


class StandaloneQuestion(BaseModel):
    question: str


class AnswerReflection(BaseModel):
    sufficient: bool
    needs_more_evidence: bool
    feedback: str


def safe_console_text(value: object) -> str:
    return str(value).encode("ascii", "backslashreplace").decode("ascii")


def make_initial_state(question: str) -> State:
    return {
        "question": question,
        "search_question": "",
        "messages": [HumanMessage(content=question)],
        "docs": [],
        "good_docs": [],
        "rrf_scores": {},
        "rerank_details": [],
        "verdict": "",
        "reason": "",
        "strips": [],
        "kept_strips": [],
        "refined_context": "",
        "web_query": "",
        "web_docs": [],
        "web_search_count": 0,
        "answer": "",
        "generation_attempts": 0,
        "reflection_ok": False,
        "reflection_feedback": "",
        "needs_more_evidence": False,
    }


@lru_cache(maxsize=1)
def get_embeddings() -> HuggingFaceEmbeddings:
    encode_kwargs = {
        "normalize_embeddings": True,
        "batch_size": 8,
    }
    encode_kwargs.pop("show_progress_bar", None)

    return HuggingFaceEmbeddings(
        model_name="BAAI/bge-base-en-v1.5",
        model_kwargs={"device": "cpu"},
        encode_kwargs=encode_kwargs,
        show_progress=False,
    )


@lru_cache(maxsize=1)
def get_reranker() -> CrossEncoder:
    return CrossEncoder(
        "BAAI/bge-reranker-base",
        device="cpu",
    )


@lru_cache(maxsize=1)
def load_pdf_resources(
    pdf_paths: tuple[str, ...],
) -> tuple[FAISS, BM25Okapi, List[Document], HuggingFaceEmbeddings]:
    docs: List[Document] = []
    for pdf_path in pdf_paths:
        docs.extend(PyPDFLoader(pdf_path).load())

    chunks = RecursiveCharacterTextSplitter(
        chunk_size=900,
        chunk_overlap=150,
    ).split_documents(docs)
    docs.clear()
    del docs

    for doc in chunks:
        doc.page_content = doc.page_content.encode(
            "utf-8", "ignore"
        ).decode("utf-8", "ignore")

    embeddings = get_embeddings()
    vectorstore = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings,
    )
    bm25 = BM25Okapi(
        [re.findall(r"\w+", doc.page_content.lower()) for doc in chunks]
    )
    return vectorstore, bm25, chunks, embeddings


def rerank(reranker: CrossEncoder, pairs: list[tuple[str, str]]) -> list:
    if not pairs:
        return []
    return reranker.predict(
        pairs,
        batch_size=8,
        show_progress_bar=False,
        convert_to_numpy=True,
        convert_to_tensor=False,
    )


def build_app(checkpointer: SqliteSaver, pdf_paths: List[Path] | None = None):
    load_dotenv(SCRIPT_DIR / ".env")

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY is missing from the environment or .env file.")

    selected_pdf_paths = pdf_paths or [PDF_PATH]
    missing_paths = [path for path in selected_pdf_paths if not path.exists()]
    if missing_paths:
        raise ValueError(f"PDF file not found: {missing_paths[0]}")

    vectorstore, bm25, chunks, _ = load_pdf_resources(
        tuple(str(path) for path in selected_pdf_paths)
    )

    llm = ChatGroq(
        model="openai/gpt-oss-120b",
        temperature=0,
        api_key=api_key,
    )
    standalone_question_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Rewrite the latest user message as a standalone question using "
                "conversation history only to resolve references and omitted context. "
                "Preserve the user's intent, do not answer, and do not add assumptions. "
                "If the latest message is already standalone, return it unchanged. "
                "Return the result in the question field.",
            ),
            (
                "human",
                "Conversation history:\n{history}\n\n"
                "Latest user message:\n{question}",
            ),
        ]
    )
    standalone_question_chain = standalone_question_prompt | llm.with_structured_output(
        StandaloneQuestion,
        method="json_schema",
        strict=True,
    )

    coverage_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Determine whether the provided evidence context is sufficient to answer "
                "the question. Consider completeness across all parts of the question. "
                "Do not introduce facts from outside the context. "
                "Set sufficient=true only when the context provides the evidence needed "
                "for a grounded answer. Set needs_more_evidence=true when web or external "
                "evidence is required. Give concise feedback naming any missing information.",
            ),
            ("human", "Question: {question}\n\nEvidence context:\n{context}"),
        ]
    )
    coverage_chain = coverage_prompt | llm.with_structured_output(
        CoverageJudgment,
        method="json_schema",
        strict=True,
    )

    rewrite_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Rewrite the user question into a web search query composed of keywords.\n"
                "Rules:\n"
                "- Keep it short (6-14 words).\n"
                "- Use the missing-information feedback when it is provided.\n"
                "- If the question implies recency, add a constraint like (last 30 days).\n"
                "- Do NOT answer the question.\n"
                "- Return valid JSON with a single key named query.\n"
                'Example: {{"query": "deep learning definition and applications"}}',
            ),
            (
                "human",
                "Question: {question}\n"
                "Reflection feedback about missing information (if any): {feedback}",
            ),
        ]
    )
    rewrite_chain = rewrite_prompt | llm.with_structured_output(
        WebQuery,
        method="json_schema",
        strict=True,
    )
    tavily = TavilySearchResults(max_results=5)

    reflection_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a strict answer reviewer for a retrieval-augmented assistant.\n"
                "Check whether the answer addresses the question and is supported by "
                "the provided context.\n"
                "Mark sufficient=true only when the answer is clear, relevant, and "
                "grounded in the context. If the answer says it does not know because "
                "the context lacks evidence, mark sufficient=false and "
                "needs_more_evidence=true.\n"
                "If the context contains enough evidence but the answer needs clarity "
                "or correction, mark sufficient=false and needs_more_evidence=false.\n"
                "Give concise, actionable feedback. Do not introduce facts.\n"
                "Return structured output only.",
            ),
            (
                "human",
                "Question: {question}\n\nContext:\n{context}\n\nAnswer:\n{answer}",
            ),
        ]
    )
    reflection_chain = reflection_prompt | llm.with_structured_output(
        AnswerReflection,
        method="json_schema",
        strict=True,
    )

    answer_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a helpful ML tutor. Use conversation history to understand "
                "references and follow-up questions, but use ONLY the provided context "
                "as factual evidence.\n"
                "If the context is empty or insufficient, say: 'I don't know.'\n"
                "Use the reflection feedback to improve clarity or correct issues, "
                "but treat it as guidance only, not as evidence.",
            ),
            (
                "human",
                "Recent conversation (for resolving references only):\n{history}\n\n"
                "Question: {question}\n\nContext:\n{context}\n\n"
                "Reflection feedback:\n{feedback}",
            ),
        ]
    )

    def format_history(messages: List[AnyMessage]) -> str:
        lines = []
        for message in messages[-MAX_HISTORY_MESSAGES:]:
            if message.type in ("human", "ai"):
                role = "User" if message.type == "human" else "Assistant"
                lines.append(f"{role}: {message.content}")
        return "\n".join(lines)

    def contextualize_question(state: State) -> dict:
        previous_messages = state["messages"][:-1]
        history = format_history(previous_messages)
        if not history:
            return {"search_question": state["question"]}

        result = standalone_question_chain.invoke(
            {"history": history, "question": state["question"]}
        )
        return {"search_question": result.question}

    def retrieve(state: State) -> dict:
        question = state["search_question"]
        vector_docs = vectorstore.similarity_search(
            question, k=HYBRID_CANDIDATE_COUNT
        )

        query_tokens = re.findall(r"\w+", question.lower())
        bm25_scores = bm25.get_scores(query_tokens)
        bm25_ranking = sorted(
            range(len(chunks)),
            key=lambda index: bm25_scores[index],
            reverse=True,
        )[:HYBRID_CANDIDATE_COUNT]

        rrf_scores: dict[str, float] = {}
        combined_docs: dict[str, Document] = {}

        def add_ranked_docs(ranked_docs: List[Document]) -> None:
            for rank, doc in enumerate(ranked_docs, start=1):
                key = doc.page_content
                rrf_scores[key] = rrf_scores.get(key, 0.0) + 1.0 / (RRF_K + rank)
                combined_docs.setdefault(key, doc)

        add_ranked_docs(vector_docs)
        add_ranked_docs([chunks[index] for index in bm25_ranking])

        fused_docs = [
            combined_docs[key]
            for key in sorted(rrf_scores, key=rrf_scores.get, reverse=True)
        ]
        limited_fused_docs = fused_docs[:HYBRID_CANDIDATE_COUNT]
        return {
            "docs": limited_fused_docs,
            "rrf_scores": {
                doc.page_content: rrf_scores[doc.page_content]
                for doc in limited_fused_docs
            },
        }

    def eval_each_doc_node(state: State) -> dict:
        question = state["search_question"]
        if not state["docs"]:
            return {
                "good_docs": [],
                "verdict": "INCORRECT",
                "reason": "No documents were retrieved.",
            }

        pairs = [(question, doc.page_content) for doc in state["docs"]]
        rerank_scores = rerank(get_reranker(), pairs)
        ranked = sorted(
            zip(state["docs"], rerank_scores),
            key=lambda item: item[1],
            reverse=True,
        )
        good_docs = [
            doc for doc, _ in ranked[:RERANKED_CONTEXT_COUNT]
        ]
        context = "\n\n".join(doc.page_content for doc in good_docs).strip()
        result = coverage_chain.invoke(
            {"question": question, "context": context}
        )

        verdict = "CORRECT" if result.sufficient else "INCORRECT"
        return {
            "good_docs": good_docs,
            "rerank_details": [
                {
                    "score": float(score),
                    "page": doc.metadata.get("page"),
                    "source": doc.metadata.get("source"),
                    "preview": doc.page_content[:240].replace("\n", " "),
                }
                for doc, score in ranked[:RERANKED_CONTEXT_COUNT]
            ],
            "verdict": verdict,
            "reason": result.feedback,
            "reflection_feedback": result.feedback,
            "needs_more_evidence": result.needs_more_evidence,
        }

    def rewrite_query_node(state: State) -> dict:
        result = rewrite_chain.invoke(
            {
                "question": state["search_question"],
                "feedback": state["reflection_feedback"],
            }
        )
        return {"web_query": result.query}

    def web_search_node(state: State) -> dict:
        if state["web_search_count"] >= MAX_WEB_SEARCHES:
            raise RuntimeError("Maximum web search attempts reached.")

        query = state.get("web_query") or state["question"]
        results = tavily.invoke({"query": query})
        web_docs: List[Document] = []
        for result in results or []:
            title = result.get("title", "")
            url = result.get("url", "")
            content = result.get("content", "") or result.get("snippet", "")
            text = f"TITLE: {title}\nURL: {url}\nCONTENT:\n{content}"
            web_docs.append(
                Document(page_content=text, metadata={"url": url, "title": title})
            )
        return {
            "web_docs": state.get("web_docs", []) + web_docs,
            "web_search_count": state["web_search_count"] + 1,
        }

    def refine(state: State) -> dict:
        question = state["search_question"]
        if state.get("verdict") == "CORRECT" and state["web_search_count"] == 0:
            docs_to_use = state["good_docs"]
        elif state.get("verdict") == "INCORRECT":
            docs_to_use = state["web_docs"]
        else:
            docs_to_use = state["good_docs"] + state["web_docs"]

        if docs_to_use:
            pairs = [(question, doc.page_content) for doc in docs_to_use]
            rerank_scores = rerank(get_reranker(), pairs)
            ranked = sorted(
                zip(docs_to_use, rerank_scores),
                key=lambda item: item[1],
                reverse=True,
            )
            docs_to_use = [
                doc for doc, _ in ranked[:RERANKED_CONTEXT_COUNT]
            ]

        context = "\n\n".join(doc.page_content for doc in docs_to_use).strip()

        return {
            "strips": [doc.page_content for doc in docs_to_use],
            "kept_strips": [doc.page_content for doc in docs_to_use],
            "good_docs": docs_to_use,
            "refined_context": context,
        }

    def generate(state: State) -> dict:
        result = (answer_prompt | llm).invoke(
            {
                "question": state["question"],
                "history": format_history(state["messages"][:-1]),
                "context": state["refined_context"],
                "feedback": state["reflection_feedback"],
            }
        )
        return {
            "answer": result.content,
            "generation_attempts": state["generation_attempts"] + 1,
        }

    def route_after_eval(state: State) -> str:
        return "use_pdf" if state["verdict"] == "CORRECT" else "search_web"

    def reflect_on_answer(state: State) -> dict:
        result = reflection_chain.invoke(
            {
                "question": state["search_question"],
                "context": state["refined_context"],
                "answer": state["answer"],
            }
        )
        print(f"\nReflection sufficient: {result.sufficient}")
        print(f"Reflection feedback: {safe_console_text(result.feedback)}")
        return {
            "reflection_ok": result.sufficient,
            "reflection_feedback": result.feedback,
            "needs_more_evidence": result.needs_more_evidence,
        }

    def route_after_reflection(state: State) -> str:
        if state["reflection_ok"] or state["generation_attempts"] >= MAX_GENERATION_ATTEMPTS:
            return "finish"
        if (
            state["needs_more_evidence"]
            and state["web_search_count"] < MAX_WEB_SEARCHES
        ):
            return "retrieve_web"
        return "revise"

    def record_turn(state: State) -> dict:
        return {"messages": [AIMessage(content=state["answer"])]}

    graph = StateGraph(State)
    graph.add_node("contextualize_question", contextualize_question)
    graph.add_node("retrieve", retrieve)
    graph.add_node("eval_each_doc", eval_each_doc_node)
    graph.add_node("rewrite_query", rewrite_query_node)
    graph.add_node("web_search", web_search_node)
    graph.add_node("refine", refine)
    graph.add_node("generate", generate)
    graph.add_node("reflect", reflect_on_answer)
    graph.add_node("record_turn", record_turn)
    graph.add_edge(START, "contextualize_question")
    graph.add_edge("contextualize_question", "retrieve")
    graph.add_edge("retrieve", "eval_each_doc")
    graph.add_conditional_edges(
        "eval_each_doc",
        route_after_eval,
        {"use_pdf": "refine", "search_web": "rewrite_query"},
    )
    graph.add_edge("rewrite_query", "web_search")
    graph.add_edge("web_search", "refine")
    graph.add_edge("refine", "generate")
    graph.add_edge("generate", "reflect")
    graph.add_conditional_edges(
        "reflect",
        route_after_reflection,
        {
            "finish": "record_turn",
            "retrieve_web": "rewrite_query",
            "revise": "generate",
        },
    )
    graph.add_edge("record_turn", END)
    return graph.compile(checkpointer=checkpointer)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the corrective RAG workflow.")
    parser.add_argument(
        "question",
        nargs="?",
        default="What is machine learning.",
        help="Question to answer (defaults to the notebook's first example).",
    )
    parser.add_argument(
        "--thread-id",
        required=True,
        help="Conversation ID. Reuse it to continue a conversation; use a new ID to start fresh.",
    )
    args = parser.parse_args()

    print(WORKFLOW_DIAGRAM)
    print(f"Thread ID: {args.thread_id}")
    print(f"Local conversation database: {MEMORY_DB_PATH}")
    MEMORY_DIR.mkdir(parents=True, exist_ok=True)
    with SqliteSaver.from_conn_string(str(MEMORY_DB_PATH)) as checkpointer:
        app = build_app(checkpointer)
        initial_state = make_initial_state(args.question)
        final_state = dict(initial_state)
        for update in app.stream(
            initial_state,
            config={
                "recursion_limit": MAX_GRAPH_STEPS,
                "configurable": {"thread_id": args.thread_id},
            },
            stream_mode="updates",
        ):
            for node_name, node_update in update.items():
                final_state.update(node_update)
                print(f"\n[{node_name}]")
                if node_name == "contextualize_question":
                    print(f"Standalone retrieval question: {node_update['search_question']}")
                elif node_name == "retrieve":
                    print(f"Retrieved {len(node_update.get('docs', []))} PDF chunks.")
                    for index, doc in enumerate(node_update["docs"], start=1):
                        page = doc.metadata.get("page")
                        preview = doc.page_content[:180].replace("\n", " ")
                        print(
                            f"  {index:02d}. page={page + 1 if isinstance(page, int) else 'n/a'} "
                            f"| RRF={final_state['rrf_scores'].get(doc.page_content, 0.0):.4f}"
                            f" | {preview}"
                        )
                elif node_name == "eval_each_doc":
                    print(
                        f"PDF verdict: {node_update['verdict']} - "
                        f"{node_update['reason']}"
                    )
                    print("Top reranked PDF chunks:")
                    for index, detail in enumerate(node_update["rerank_details"], start=1):
                        print(
                            f"  {index:02d}. rerank={detail['score']:.4f} "
                            f"| page={detail['page'] + 1 if isinstance(detail['page'], int) else 'n/a'}"
                            f" | {detail['preview']}"
                        )
                elif node_name == "rewrite_query":
                    print(f"Search query: {node_update['web_query']}")
                elif node_name == "web_search":
                    print(
                        f"Web search {node_update['web_search_count']}/"
                        f"{MAX_WEB_SEARCHES}: "
                        f"{len(node_update['web_docs'])} total results retained."
                    )
                elif node_name == "refine":
                    print(
                        f"Reranked and kept {len(node_update['kept_strips'])} "
                        f"of {len(node_update['strips'])} refined chunks."
                    )
                elif node_name == "generate":
                    print(
                        f"Answer attempt {node_update['generation_attempts']}/"
                        f"{MAX_GENERATION_ATTEMPTS}:\n{node_update['answer']}"
                    )
                elif node_name == "reflect":
                    print(
                        f"Accepted: {node_update['reflection_ok']}; "
                        f"more evidence needed: {node_update['needs_more_evidence']}"
                    )
                    print(f"Reviewer feedback: {node_update['reflection_feedback']}")

        print("\n========== FINAL STATE ==========")
        print(f"Standalone question: {final_state.get('search_question')}")
        print(f"PDF verdict: {final_state.get('verdict')}")
        print(f"Verdict reason: {final_state.get('reason')}")
        print(f"Web searches: {final_state.get('web_search_count')}/{MAX_WEB_SEARCHES}")
        print(f"Refined context length: {len(final_state.get('refined_context', ''))} characters")
        print(f"Final evidence chunks: {len(final_state.get('good_docs', []))}")
        print(
            f"Reflection accepted: {final_state.get('reflection_ok')}; "
            f"more evidence needed: {final_state.get('needs_more_evidence')}"
        )
        print("==================================")

        if not final_state.get("answer"):
            raise RuntimeError("The workflow ended without producing an answer.")

        if not final_state["reflection_ok"]:
            print(
                "\nNote: The answer did not pass reflection within the configured "
                f"limits ({MAX_WEB_SEARCHES} web searches, "
                f"{MAX_GENERATION_ATTEMPTS} answer attempts)."
            )


if __name__ == "__main__":
    main()
