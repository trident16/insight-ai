"""insight.ai: chat with your documents.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import streamlit as st

from insight import factory
from insight.config import Settings
from insight.llm import LLMError
from insight.loaders import SUPPORTED_EXTENSIONS, UnsupportedFileType
from insight.rag import NoDocumentsError

st.set_page_config(page_title="insight.ai", page_icon="🔎", layout="wide")

settings = Settings.from_env()
state = st.session_state
state.setdefault("messages", [])      # [{"role", "content", "sources"}]
state.setdefault("chunk_counts", {})  # filename -> number of chunks

# ---------------------------------------------------------------- sidebar ---
with st.sidebar:
    st.title("🔎 insight.ai")
    st.caption("Ask questions about your own documents.")

    if not settings.hf_token:
        settings.hf_token = st.text_input(
            "Hugging Face token",
            type="password",
            help="Create a free 'Read' token at huggingface.co/settings/tokens. "
                 "It's only kept in this browser session.",
        ) or None

    with st.expander("Advanced settings"):
        settings.chat_model = st.text_input("Chat model", settings.chat_model)
        settings.top_k = st.slider("Passages per answer (top-k)", 1, 10, settings.top_k)
        settings.min_score = st.slider(
            "Minimum similarity", 0.0, 1.0, settings.min_score, 0.05,
            help="Passages less similar than this are ignored. Raise it if answers use "
                 "irrelevant text; lower it if the app refuses questions it should answer.",
        )

if not settings.hf_token and "pipeline" not in state:
    st.info("👈 Add your Hugging Face token in the sidebar to get started.")
    st.stop()

if "pipeline" not in state:
    state.pipeline = factory.build_pipeline(settings)

pipeline = state.pipeline
# Sidebar settings apply immediately, without re-indexing documents.
pipeline.top_k = settings.top_k
pipeline.min_score = settings.min_score
if hasattr(pipeline.llm, "model"):
    pipeline.llm.model = settings.chat_model

with st.sidebar:
    uploads = st.file_uploader(
        "Upload documents",
        type=[ext.lstrip(".") for ext in sorted(SUPPORTED_EXTENSIONS)],
        accept_multiple_files=True,
    )
    for upload in uploads or []:
        if upload.name in pipeline.documents:
            continue
        with st.spinner(f"Reading {upload.name}…"):
            try:
                count = pipeline.add_document(upload.name, upload.getvalue())
            except UnsupportedFileType as error:
                st.error(str(error))
                continue
            except Exception as error:  # embedding API errors, corrupt files...
                st.error(f"Couldn't process {upload.name}: {error}")
                continue
        if count == 0:
            st.warning(f"No text found in {upload.name}. Scanned PDFs aren't supported yet.")
        state.chunk_counts[upload.name] = count

    if pipeline.documents:
        st.subheader("Your documents")
        for name in pipeline.documents:
            st.markdown(f"📄 **{name}**: {state.chunk_counts.get(name, '?')} chunks")

    left, right = st.columns(2)
    if left.button("Clear chat", use_container_width=True):
        state.messages = []
        st.rerun()
    if right.button("Remove documents", use_container_width=True):
        pipeline.clear()
        state.chunk_counts = {}
        state.messages = []
        st.rerun()

# ------------------------------------------------------------------- chat ---
st.header("Chat with your documents")
if not pipeline.documents:
    st.info("Upload a PDF, Word, text or Markdown file in the sidebar, then ask anything about it.")


def show_sources(sources) -> None:
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})"):
        for number, result in sources:
            st.markdown(f"**[{number}] {result.chunk.citation}** · similarity {result.score:.2f}")
            st.caption(result.chunk.text[:500] + ("…" if len(result.chunk.text) > 500 else ""))


for message in state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        show_sources(message.get("sources"))

question = st.chat_input("Ask a question about your documents", disabled=not pipeline.documents)
if question:
    history = [{"role": m["role"], "content": m["content"]} for m in state.messages]
    state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching your documents…"):
            try:
                answer = pipeline.ask(question, history=history)
                text = answer.text
                cited = {id(s) for s in answer.cited_sources}
                sources = [(n, s) for n, s in enumerate(answer.sources, start=1) if id(s) in cited]
            except NoDocumentsError as error:
                text, sources = str(error), []
            except LLMError as error:
                text, sources = f"⚠️ {error}", []
        st.markdown(text)
        show_sources(sources)

    state.messages.append({"role": "assistant", "content": text, "sources": sources})
