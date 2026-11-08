import argparse
import os
import re
from pathlib import Path
from typing import Annotated, List, TypedDict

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


SCRIPT_DIR = Path(__file__).resolve().parent
PDF_PATH = SCRIPT_DIR / "Documents" / "dltd.pdf"
MEMORY_DIR = Path.home() / ".adaptive-rag-workflow"
MEMORY_DB_PATH = MEMORY_DIR / "conversation_memory.sqlite"
UPPER_TH = 0.7
LOWER_TH = 0.3
MAX_WEB_SEARCHES = 2
MAX_GENERATION_ATTEMPTS = 2
MAX_GRAPH_STEPS = 16
MAX_HISTORY_MESSAGES = 8

WORKFLOW_DIAGRAM = r"""
START (thread_id loads prior turns from SQLite)
  |
Append user turn -> Contextualize follow-up -> Retrieve PDF -> Score chunks
                                                 |
                                    +------------+-----------+
                                    |                        |
                              PDF sufficient           PDF insufficient
                                    |                        |
                                    |                  Rewrite query
                                    |                        |
                                    |                  Web search (max 2)
                                    +------------+-----------+
                                                 |
                                          Refine context
                                                 |
                                          Generate answer
                                                 |
                                             Reflect
                                                 |
                              +------------------+------------------+
                              |                  |                  |
                         Sufficient       Need evidence       Edit answer
                              |                  |                  |
                              |          Search left? -> Rewrite     |
                              |                  |                  |
                              |          Search -> Refine            |
                              |                  +-------> Generate <-+
                              |                             (max 2)
                              +------------------+------------------+
                                                 |
                                         Save assistant turn
                                                 |
                                                END
"""


class State(TypedDict):
    question: str
    search_question: str
    messages: Annotated[List[AnyMessage], add_messages]
    docs: List[Document]
    good_docs: List[Document]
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


class DocEvalScore(BaseModel):
    score: float
    reason: str


class KeepOrDrop(BaseModel):
    keep: bool


class WebQuery(BaseModel):
    query: str


class StandaloneQuestion(BaseModel):
    question: str


class AnswerReflection(BaseModel):
    sufficient: bool
    needs_more_evidence: bool
    feedback: str


def make_initial_state(question: str) -> State:
    return {
        "question": question,
        "search_question": "",
        "messages": [HumanMessage(content=question)],
        "docs": [],
        "good_docs": [],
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


def build_app(checkpointer: SqliteSaver):
    load_dotenv(SCRIPT_DIR / ".env")

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY is missing from the environment or .env file.")

    docs = PyPDFLoader(str(PDF_PATH)).load()
    chunks = RecursiveCharacterTextSplitter(
        chunk_size=900, chunk_overlap=150
    ).split_documents(docs)
    for doc in chunks:
        doc.page_content = doc.page_content.encode("utf-8", "ignore").decode("utf-8", "ignore")

    embeddings = HuggingFaceEmbeddings(
        model_name="BAAI/bge-base-en-v1.5",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    vectorstore = FAISS.from_documents(documents=chunks, embedding=embeddings)
    retriever = vectorstore.as_retriever(
        search_type="similarity", search_kwargs={"k": 4}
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
        StandaloneQuestion
    )

    doc_eval_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a strict retrieval evaluator for RAG.\n"
                "You will be given ONE retrieved chunk and a question.\n"
                "Return a relevance score in [0.0, 1.0].\n"
                "- 1.0: chunk alone is sufficient to answer fully/mostly\n"
                "- 0.0: chunk is irrelevant\n"
                "Be conservative with high scores.\n"
                "Also return a short reason.\n"
                "Output JSON only.",
            ),
            ("human", "Question: {question}\n\nChunk:\n{chunk}"),
        ]
    )
    doc_eval_chain = doc_eval_prompt | llm.with_structured_output(DocEvalScore)

    filter_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a strict relevance filter.\n"
                "Return keep=true only if the sentence directly helps answer the question.\n"
                "Use ONLY the sentence. Output JSON only.",
            ),
            ("human", "Question: {question}\n\nSentence:\n{sentence}"),
        ]
    )
    filter_chain = filter_prompt | llm.with_structured_output(KeepOrDrop)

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
        WebQuery, method="json_mode"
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
    reflection_chain = reflection_prompt | llm.with_structured_output(AnswerReflection)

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
        return {"docs": retriever.invoke(state["search_question"])}

    def eval_each_doc_node(state: State) -> dict:
        question = state["search_question"]
        scores: List[float] = []
        good_docs: List[Document] = []

        for doc in state["docs"]:
            result = doc_eval_chain.invoke(
                {"question": question, "chunk": doc.page_content}
            )
            scores.append(result.score)
            print(f"\nChunk score: {result.score}")
            print(f"Chunk reason: {result.reason}")
            if result.score > LOWER_TH:
                good_docs.append(doc)

        print("\n========== DEBUG ==========")
        print("All scores:", scores)
        print("LOWER_TH:", LOWER_TH)
        print("UPPER_TH:", UPPER_TH)
        print("CORRECT condition:", any(score > UPPER_TH for score in scores))
        print("INCORRECT condition:", all(score < LOWER_TH for score in scores))
        print("===========================\n")

        if not scores:
            return {
                "good_docs": [],
                "verdict": "INCORRECT",
                "reason": "No documents were retrieved.",
            }

        if any(score > UPPER_TH for score in scores):
            print(">>> ENTERED CORRECT")
            return {
                "good_docs": good_docs,
                "verdict": "CORRECT",
                "reason": f"At least one retrieved chunk scored > {UPPER_TH}.",
            }

        if all(score < LOWER_TH for score in scores):
            print(">>> ENTERED INCORRECT")
            return {
                "good_docs": [],
                "verdict": "INCORRECT",
                "reason": f"All retrieved chunks scored < {LOWER_TH}.",
            }

        print(">>> ENTERED AMBIGUOUS")
        return {
            "good_docs": good_docs,
            "verdict": "AMBIGUOUS",
            "reason": f"No chunk scored > {UPPER_TH}, but not all were < {LOWER_TH}.",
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

        context = "\n\n".join(doc.page_content for doc in docs_to_use).strip()
        sentences = re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", context).strip())
        sentences = [sentence.strip() for sentence in sentences if len(sentence.strip()) > 20]

        kept: List[str] = []
        for sentence in sentences:
            if filter_chain.invoke(
                {"question": question, "sentence": sentence}
            ).keep:
                kept.append(sentence)

        return {
            "strips": sentences,
            "kept_strips": kept,
            "refined_context": "\n".join(kept).strip(),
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
        print(f"Reflection feedback: {result.feedback}")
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
                elif node_name == "eval_each_doc":
                    print(
                        f"PDF verdict: {node_update['verdict']} - "
                        f"{node_update['reason']}"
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
                        f"Kept {len(node_update['kept_strips'])} of "
                        f"{len(node_update['strips'])} sentences."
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
