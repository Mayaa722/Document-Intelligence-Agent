"""Streamlit app: upload a PDF and ask questions about it.

Run with: streamlit run app.py
"""

from __future__ import annotations

import streamlit as st

import pipeline
from agent import AgentResult, Turn
from config import AppConfig, index_settings, load_config

DEMO, QWEN = "Demo (no AI)", "Qwen (Ollama)"
AVATARS = {"user": ":material/person:", "assistant": ":material/auto_stories:"}


@st.cache_resource(show_spinner="Loading the search model...")
def get_retriever(chroma_dir: str):
    # Imported here because it loads torch and chromadb, which is slow.
    from retrieval import Retriever

    return Retriever(chroma_dir)


def load_document(config: AppConfig) -> None:
    """Upload box. Ingests each new file once and starts a fresh chat for it."""
    upload = st.file_uploader("Upload a PDF", type="pdf")
    file_id = upload.file_id if upload else None
    if file_id != st.session_state.get("file_id"):
        st.session_state.update(file_id=file_id, document=None, upload_error=None, chat=[])
        if upload:
            try:
                retriever = get_retriever(str(config.chroma_dir))
                with st.spinner("Reading the PDF..."):
                    st.session_state.document = pipeline.ingest(upload.getvalue(), retriever, config)
            except pipeline.UploadError as exc:
                st.session_state.upload_error = str(exc)
            except Exception:
                # Allow a retry on the next rerun, and let Streamlit show the real error.
                st.session_state.file_id = None
                raise

    if st.session_state.get("upload_error"):
        st.error(st.session_state.upload_error)
    document = st.session_state.get("document")
    if document:
        st.success(f"{document.page_count} pages ready")
        if document.warnings:
            with st.expander(f"Warnings ({len(document.warnings)})"):
                for warning in document.warnings:
                    st.text(warning)


def show_settings(config: AppConfig) -> None:
    with st.expander("Settings"):
        settings = {
            "top_k": config.agent.top_k,
            "threshold": config.agent.threshold,
            "prompt": config.agent.qa_prompt,
            "model": config.model,
        }
        if st.session_state.get("document"):  # the search modules are already loaded
            settings |= index_settings()
        for name, value in settings.items():
            st.text(f"{name}: {value}")
        st.caption("Change these in config.yaml.")


def show_result(result: AgentResult) -> None:
    error = pipeline.error_message(result)
    if error:
        st.warning(error)
    # If the model failed, "not found" would be misleading: the retry never ran.
    if not (error and result.not_found):
        st.markdown(result.answer)
        if result.not_found:
            if result.closest_pages:
                st.caption("Closest pages: " + ", ".join(map(str, result.closest_pages)))
            st.caption("Try a specific question using words from the document.")
    if result.citation_check_failed:
        st.warning("Some citations are missing or were removed. Check the evidence below.")
    if result.retrieved:
        with st.expander(f"Evidence ({len(result.retrieved)} excerpts)"):
            for chunk in result.retrieved:
                st.markdown(f"**Page {chunk['pdf_page_index']}** (score {chunk['score']:.2f})")
                st.text(chunk["text"])


def main() -> None:
    st.set_page_config(page_title="Document Intelligence Agent", page_icon="📄")
    config = load_config()
    st.session_state.setdefault("chat", [])

    with st.sidebar:
        load_document(config)
        mode = st.radio("Answers from", [DEMO, QWEN])
        show_settings(config)
        if st.button("Clear chat"):
            st.session_state.chat = []

    st.title("📄 Document Intelligence Agent")
    st.caption("Ask questions about your PDF and get answers with page citations.")
    if mode == DEMO:
        st.info("Demo mode: answers quote the closest text. They are not real AI answers.")

    document = st.session_state.get("document")
    if not document:
        st.write("Upload a PDF in the sidebar to start.")
        return

    for question, result, _ in st.session_state.chat:
        st.chat_message("user", avatar=AVATARS["user"]).text(question)
        with st.chat_message("assistant", avatar=AVATARS["assistant"]):
            show_result(result)

    question = st.chat_input("Ask a question about the document")
    if question and question.strip():
        st.chat_message("user", avatar=AVATARS["user"]).text(question)
        # Failed, not-found and other-mode answers would only confuse the follow-up rewrite.
        history = [Turn(q, r.answer) for q, r, m in st.session_state.chat
                   if m == mode and not r.errors and not r.not_found]
        llm = pipeline.demo_llm() if mode == DEMO else pipeline.ollama_llm(config)
        with st.chat_message("assistant", avatar=AVATARS["assistant"]):
            with st.spinner("Searching the document..."):
                result = pipeline.ask(question, document, get_retriever(str(config.chroma_dir)),
                                      llm, config, history)
            show_result(result)
        st.session_state.chat.append((question, result, mode))


if __name__ == "__main__":
    main()
