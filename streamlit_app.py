import sqlite3
import uuid
import hashlib
from pathlib import Path

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver

from corrective_rag_v2 import (
    MAX_GENERATION_ATTEMPTS,
    MAX_WEB_SEARCHES,
    MEMORY_DB_PATH,
    MEMORY_DIR,
    MAX_GRAPH_STEPS,
    build_app,
    make_initial_state,
)


st.set_page_config(page_title="Corrective RAG Chat", page_icon=":material/forum:")
st.title("Corrective RAG chatbot")
st.caption("Ask questions about the indexed PDFs. Follow-up questions use thread memory.")


@st.cache_resource(max_entries=1)
def get_graph(pdf_paths: tuple[str, ...]):
    MEMORY_DIR.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(str(MEMORY_DB_PATH), check_same_thread=False)
    checkpointer = SqliteSaver(connection)
    return build_app(checkpointer, [Path(path) for path in pdf_paths])


def load_thread_messages(thread_id: str) -> list[dict[str, str]]:
    graph = get_graph(st.session_state.active_pdf_paths)
    snapshot = graph.get_state(
        {"configurable": {"thread_id": thread_id}}
    )
    messages = snapshot.values.get("messages", [])
    restored = []
    for message in messages:
        if isinstance(message, HumanMessage):
            restored.append({"role": "user", "content": str(message.content)})
        elif isinstance(message, AIMessage):
            restored.append({"role": "assistant", "content": str(message.content)})
    return restored


def describe_update(node_name: str, update: dict) -> str:
    if node_name == "contextualize_question":
        return f"Resolved follow-up: {update['search_question']}"
    if node_name == "retrieve":
        return f"Retrieved {len(update.get('docs', []))} PDF chunks."
    if node_name == "eval_each_doc":
        return f"PDF assessment: {update['verdict']} — {update['reason']}"
    if node_name == "rewrite_query":
        return f"Prepared web query: {update['web_query']}"
    if node_name == "web_search":
        return (
            f"Web search {update['web_search_count']}/{MAX_WEB_SEARCHES}; "
            f"{len(update['web_docs'])} results retained."
        )
    if node_name == "refine":
        return (
            f"Refined context: reranked and kept "
            f"{len(update['kept_strips'])} chunks."
        )
    if node_name == "generate":
        return f"Generated answer {update['generation_attempts']}/{MAX_GENERATION_ATTEMPTS}."
    if node_name == "reflect":
        verdict = "accepted" if update["reflection_ok"] else "needs improvement"
        evidence = "More evidence is needed." if update["needs_more_evidence"] else ""
        return f"Reflection: {verdict}. {evidence} {update['reflection_feedback']}".strip()
    return f"Completed workflow step: {node_name}."


def get_source_links(state: dict) -> list[str]:
    sources = []
    seen = set()
    for doc in state.get("good_docs", []) + state.get("web_docs", []):
        metadata = doc.metadata
        url = metadata.get("url")
        source = metadata.get("source")
        page = metadata.get("page")
        key = url or (source, page)
        if key in seen:
            continue
        seen.add(key)
        if url:
            sources.append(f"- [{metadata.get('title') or url}]({url})")
        elif source:
            label = f"{source}, page {page + 1}" if isinstance(page, int) else source
            sources.append(f"- `{label}`")
    return sources


def render_sources(state: dict) -> None:
    sources = get_source_links(state)
    if sources:
        with st.expander("Sources used"):
            st.markdown("\n".join(sources))


st.session_state.setdefault("thread_id", uuid.uuid4().hex)
st.session_state.setdefault("chat_messages", [])
st.session_state.setdefault("active_pdf_paths", (str(Path(__file__).resolve().parent / "Documents" / "dltd.pdf"),))

with st.sidebar:
    st.header("Conversation")
    st.caption("Use the same thread ID to resume a saved conversation.")
    st.caption(f"Memory database: `{MEMORY_DB_PATH}`")
    st.code(st.session_state.thread_id, language=None)
    if st.button("Start new chat", icon=":material/add_comment:", width="stretch"):
        st.session_state.thread_id = uuid.uuid4().hex
        st.session_state.chat_messages = []
        st.rerun()

    st.header("Document ingestion")
    uploaded_files = st.file_uploader(
        "Upload PDF documents",
        type=["pdf"],
        accept_multiple_files=True,
    )
    if st.button("Use uploaded PDFs", icon=":material/upload_file:", width="stretch"):
        if not uploaded_files:
            st.error("Upload at least one PDF.")
        else:
            upload_dir = MEMORY_DIR / "uploaded_pdfs"
            upload_dir.mkdir(parents=True, exist_ok=True)
            saved_paths = []
            for uploaded_file in uploaded_files:
                file_bytes = uploaded_file.getvalue()
                digest = hashlib.sha256(file_bytes).hexdigest()[:12]
                safe_name = "".join(
                    char if char.isalnum() or char in ("-", "_", ".") else "_"
                    for char in uploaded_file.name
                )
                saved_path = upload_dir / f"{digest}_{safe_name}"
                saved_path.write_bytes(file_bytes)
                saved_paths.append(str(saved_path))

            st.session_state.active_pdf_paths = tuple(saved_paths)
            st.session_state.thread_id = uuid.uuid4().hex
            st.session_state.chat_messages = []
            st.success(f"Prepared {len(saved_paths)} PDF document(s).")
            st.rerun()

    if st.button("Use default dltd.pdf", width="stretch"):
        default_pdf = str(
            Path(__file__).resolve().parent / "Documents" / "dltd.pdf"
        )
        st.session_state.active_pdf_paths = (default_pdf,)
        st.session_state.thread_id = uuid.uuid4().hex
        st.session_state.chat_messages = []
        st.rerun()

    active_names = [Path(path).name for path in st.session_state.active_pdf_paths]
    st.caption("Active documents:")
    st.caption(", ".join(active_names))

    with st.form("resume_thread"):
        resume_thread_id = st.text_input("Resume thread ID")
        resume_submitted = st.form_submit_button(
            "Load conversation", icon=":material/history:"
        )
    if resume_submitted:
        if not resume_thread_id.strip():
            st.error("Enter a thread ID to load its conversation.")
        else:
            try:
                st.session_state.thread_id = resume_thread_id.strip()
                st.session_state.chat_messages = load_thread_messages(
                    st.session_state.thread_id
                )
                st.rerun()
            except Exception as error:
                st.exception(error)

for message in st.session_state.chat_messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant" and message.get("sources"):
            with st.expander("Sources used"):
                st.markdown("\n".join(message["sources"]))

prompt = st.chat_input("Ask about the indexed PDFs", submit_mode="disable")
if prompt:
    st.session_state.chat_messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        status = st.status("Running corrective RAG", expanded=True, type="compact")
        config = {
            "recursion_limit": MAX_GRAPH_STEPS,
            "configurable": {"thread_id": st.session_state.thread_id},
        }
        final_state = make_initial_state(prompt)
        try:
            graph = get_graph(st.session_state.active_pdf_paths)
            for update in graph.stream(
                final_state,
                config=config,
                stream_mode="updates",
            ):
                for node_name, node_update in update.items():
                    final_state.update(node_update)
                    status.write(describe_update(node_name, node_update))

            answer = final_state.get("answer")
            if not answer:
                raise RuntimeError("The workflow ended without producing an answer.")

            status.update(label="Workflow complete", state="complete")
            st.markdown(answer)
            if not final_state.get("reflection_ok"):
                st.warning(
                    "The answer did not pass reflection within the configured "
                    "search and generation limits."
                )
            render_sources(final_state)
            assistant_message = {"role": "assistant", "content": answer}
            sources = get_source_links(final_state)
            if sources:
                assistant_message["sources"] = sources
            st.session_state.chat_messages.append(assistant_message)
        except Exception as error:
            status.update(label="Workflow failed", state="error")
            st.exception(error)
